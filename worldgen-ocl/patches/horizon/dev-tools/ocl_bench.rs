//! Phase 7/11.7 bench: ABBA end-to-end proto-chunk throughput, CPU vs
//! segmented OpenCL provider (sync, async look-ahead, hybrid split), at
//! several worker counts. Usage:
//! ocl_bench <client-resources-dir> <seed> [--size N] [--rounds R]
//!   [--threads 1,4,6,12] [--lookahead N] [--fraction F]
//!   [--arms cpu,gpu-sync,gpu-async,hybrid]

use horizon_core::position::ChunkPos;
use horizon_world::{
    DATA_VERSION,
    nbt::Tag,
    registry::BlockRegistry,
    worldgen::generator::{GeneratorData, OverworldGenerator, ProtoChunk},
};
use serde_json::Value;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

type Error = Box<dyn std::error::Error + Send + Sync>;

fn tag(v: &Value) -> Tag {
    match v {
        Value::String(s) => Tag::String(s.as_str().into()),
        Value::Number(n) => Tag::Int(n.as_i64().unwrap() as i32),
        Value::Array(a) => Tag::List(a.iter().map(tag).collect()),
        Value::Object(o) => {
            Tag::Compound(o.iter().map(|(k, v)| (k.as_str().into(), tag(v))).collect())
        }
        _ => panic!("invalid registry metadata"),
    }
}

fn registry(resources: &std::path::Path) -> Result<&'static BlockRegistry, Error> {
    let facts: Value = serde_json::from_str(&fs::read_to_string(resources.join("facts.json"))?)?;
    let registry = BlockRegistry::from_nbt(&Tag::compound([
        ("DataVersion", Tag::Int(DATA_VERSION)),
        (
            "states",
            Tag::List(
                facts["states"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| tag(&v[4]))
                    .collect(),
            ),
        ),
        ("defaults", tag(&facts["defaults"])),
    ]))?;
    Ok(Box::leak(Box::new(registry)))
}

fn chunk_hash(chunk: &ProtoChunk) -> u64 {
    // FNV-1a over section block ids (cheap identity check vs shadow_check).
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let terrain = &chunk.terrain;
    for section in 0..terrain.height() as usize / 16 {
        let data = terrain.section(section).unwrap();
        for y in 0..16 {
            for z in 0..16 {
                for x in 0..16 {
                    let id = u64::from(data.get((y << 8) | (z << 4) | x).unwrap().0);
                    hash ^= id;
                    hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
                }
            }
        }
    }
    hash
}

#[derive(Clone, Copy, PartialEq)]
enum Arm {
    Cpu,
    GpuSync,
    GpuAsync,
    Hybrid,
}

impl Arm {
    fn label(self) -> &'static str {
        match self {
            Arm::Cpu => "cpu",
            Arm::GpuSync => "gpu-sync",
            Arm::GpuAsync => "gpu-async",
            Arm::Hybrid => "hybrid",
        }
    }
}

fn pos_of(index: usize, size: i32) -> ChunkPos {
    ChunkPos::new(
        index as i32 % size - size / 2,
        index as i32 / size - size / 2,
    )
}

fn routes_gpu(arm: Arm, index: usize, fraction: f64) -> bool {
    match arm {
        Arm::Cpu => false,
        Arm::GpuSync | Arm::GpuAsync => true,
        // Strided routing interleaves GPU/CPU chunks instead of
        // sequential blocks (37 is coprime with 1000).
        Arm::Hybrid => ((index * 37) % 1000) < (fraction * 1000.0) as usize,
    }
}

fn cpu_seconds() -> f64 {
    // utime+stime (clock ticks) from /proc/self/stat.
    let Ok(text) = fs::read_to_string("/proc/self/stat") else {
        return 0.0;
    };
    let fields: Vec<&str> = text.split_whitespace().collect();
    let ticks = 100.0f64; // USER_HZ on Linux x86_64
    let utime: f64 = fields.get(13).and_then(|v| v.parse().ok()).unwrap_or(0.0);
    let stime: f64 = fields.get(14).and_then(|v| v.parse().ok()).unwrap_or(0.0);
    (utime + stime) / ticks
}

fn percentile(sorted_ms: &[f64], pct: f64) -> f64 {
    if sorted_ms.is_empty() {
        return 0.0;
    }
    let idx = ((sorted_ms.len() as f64 * pct) as usize).min(sorted_ms.len() - 1);
    sorted_ms[idx]
}

/// One round: `size*size` chunks across `threads` workers.
/// Returns (chunks_s, per-chunk latency ms sorted, cpu_pct_of_one_core).
fn run_round(
    cpu_generator: &OverworldGenerator,
    gpu_generator: &OverworldGenerator,
    size: i32,
    threads: usize,
    arm: Arm,
    lookahead: usize,
    fraction: f64,
) -> Result<(f64, Vec<f64>, f64), Error> {
    let count = (size * size) as usize;
    let next = AtomicUsize::new(0);
    let slots: Vec<Mutex<Option<ProtoChunk>>> = (0..count).map(|_| Mutex::new(None)).collect();
    let latencies: Arc<Mutex<Vec<f64>>> = Arc::new(Mutex::new(Vec::with_capacity(count)));
    let cpu0 = cpu_seconds();
    let start = Instant::now();
    let next_ref = &next;
    let slots_ref = &slots;
    std::thread::scope(|scope| -> Result<(), Error> {
        let handles = (0..threads)
            .map(|_| {
                let latencies = Arc::clone(&latencies);
                let next = next_ref;
                let slots = slots_ref;
                scope.spawn(move || -> Result<(), Error> {
                    let mut cpu_worker = cpu_generator.worker();
                    let mut gpu_worker = gpu_generator.worker();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= count {
                            return Ok(());
                        }
                        if lookahead > 0 {
                            for ahead in 1..=lookahead {
                                let j = i + ahead;
                                if j < count && routes_gpu(arm, j, fraction) {
                                    gpu_worker.prefetch_proto(pos_of(j, size));
                                }
                            }
                        }
                        let t0 = Instant::now();
                        let chunk = if routes_gpu(arm, i, fraction) {
                            gpu_worker.generate_proto(pos_of(i, size))?
                        } else {
                            cpu_worker.generate_proto(pos_of(i, size))?
                        };
                        latencies
                            .lock()
                            .unwrap()
                            .push(t0.elapsed().as_secs_f64() * 1000.0);
                        *slots[i].lock().unwrap() = Some(chunk);
                    }
                })
            })
            .collect::<Vec<_>>();
        handles.into_iter().try_for_each(|h| h.join().unwrap())
    })?;
    let elapsed = start.elapsed().as_secs_f64();
    let cpu_pct = if elapsed > 0.0 {
        (cpu_seconds() - cpu0) / elapsed * 100.0
    } else {
        0.0
    };
    let mut sorted = latencies.lock().unwrap().clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    std::hint::black_box(&slots);
    Ok((count as f64 / elapsed, sorted, cpu_pct))
}

fn median_iqr(values: &[f64]) -> (f64, f64) {
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let median = sorted.get(sorted.len() / 2).copied().unwrap_or(0.0);
    let q1 = sorted.get(sorted.len() / 4).copied().unwrap_or(median);
    let q3 = sorted.get(sorted.len() * 3 / 4).copied().unwrap_or(median);
    (median, q3 - q1)
}

fn main() -> Result<(), Error> {
    let mut args = std::env::args().skip(1);
    let resources = PathBuf::from(args.next().expect("client resource directory"));
    let seed: i64 = args.next().and_then(|s| s.parse().ok()).unwrap_or(0);
    let mut size: i32 = 8;
    let mut rounds: usize = 15;
    let mut thread_counts: Vec<usize> = vec![1, 4, 6, 12];
    let mut lookahead: usize = 2;
    let mut fraction: f64 = 0.0;
    let mut arm_names: Vec<String> = vec![
        "cpu".to_string(),
        "gpu-sync".to_string(),
        "gpu-async".to_string(),
    ];
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--size" => size = args.next().and_then(|s| s.parse().ok()).unwrap_or(size),
            "--rounds" => rounds = args.next().and_then(|s| s.parse().ok()).unwrap_or(rounds),
            "--threads" => {
                if let Some(v) = args.next() {
                    thread_counts = v.split(',').filter_map(|s| s.trim().parse().ok()).collect();
                }
            }
            "--lookahead" => {
                lookahead = args
                    .next()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(lookahead);
            }
            "--fraction" => {
                fraction = args.next().and_then(|s| s.parse().ok()).unwrap_or(fraction);
            }
            "--arms" => {
                if let Some(v) = args.next() {
                    arm_names = v.split(',').map(|s| s.trim().to_string()).collect();
                }
            }
            _ => {}
        }
    }
    let mut arms: Vec<Arm> = arm_names
        .iter()
        .filter_map(|name| match name.as_str() {
            "cpu" => Some(Arm::Cpu),
            "gpu-sync" => Some(Arm::GpuSync),
            "gpu-async" => Some(Arm::GpuAsync),
            "hybrid" => Some(Arm::Hybrid),
            _ => None,
        })
        .collect();
    if fraction > 0.0 && !arms.contains(&Arm::Hybrid) {
        arms.push(Arm::Hybrid);
    }
    if arms.is_empty() {
        arms.push(Arm::Cpu);
    }
    let registry = registry(&resources)?;
    let data = GeneratorData::load(&resources.join("worldgen"), registry)?;
    let data: Arc<GeneratorData> = data;
    // Arm A: CPU generator (created before provider registration).
    let cpu_generator = OverworldGenerator::for_dimension(
        data.clone(),
        seed,
        "minecraft:normal",
        "minecraft:overworld",
    )?;
    // Register provider, then Arm B generator (wraps samplers).
    // WGOCL_BENCH_NO_REGISTER=1 skips registration (host CPU-off A/B:
    // provider code compiled in and linked, never started).
    if std::env::var_os("WGOCL_BENCH_NO_REGISTER").is_none() {
        horizon_world::worldgen::gpu_adapter::init_from_bundle(
            &resources.join("worldgen"),
            "minecraft:overworld",
            seed,
        )?;
    } else {
        println!("W4 mode: provider registration skipped (CPU-off)");
    }
    let gpu_generator = OverworldGenerator::for_dimension(
        data.clone(),
        seed,
        "minecraft:normal",
        "minecraft:overworld",
    )?;
    // Identity check on the first 9 chunks (async path included:
    // prefetch each chunk on the GPU worker before generating it).
    {
        let mut a = cpu_generator.worker();
        let mut b = gpu_generator.worker();
        for z in -1..=1 {
            for x in -1..=1 {
                let pos = ChunkPos::new(x, z);
                let ha = chunk_hash(&a.generate_proto(pos)?);
                b.prefetch_proto(pos);
                let hb = chunk_hash(&b.generate_proto(pos)?);
                if ha != hb {
                    println!("IDENTITY FAIL at ({x},{z}): cpu={ha:#x} gpu={hb:#x}");
                    std::process::exit(1);
                }
            }
        }
        println!("identity check: 9 chunks identical (incl. prefetch path)");
    }
    for threads in &thread_counts {
        let threads = *threads;
        // Warmup round (not recorded).
        let _ = run_round(
            &cpu_generator,
            &gpu_generator,
            size,
            threads,
            Arm::GpuAsync,
            lookahead,
            fraction,
        )?;
        let mut cpu_med = 0.0f64;
        for arm in &arms {
            // ABBA-interleaved rounds against the CPU arm when the arm
            // is not CPU itself: rounds alternate CPU, arm, arm, CPU..
            // (pattern by round index mod 4) to cancel drift.
            let mut rates: Vec<f64> = Vec::new();
            let mut lat_all: Vec<f64> = Vec::new();
            let mut cpu_pcts: Vec<f64> = Vec::new();
            let mut cpu_rates: Vec<f64> = Vec::new();
            let rounds_to_run = rounds;
            for round in 0..rounds_to_run {
                let order: Vec<Arm> = if *arm == Arm::Cpu {
                    vec![Arm::Cpu]
                } else if round % 4 < 2 {
                    vec![Arm::Cpu, *arm]
                } else {
                    vec![*arm, Arm::Cpu]
                };
                for step_arm in order {
                    let arm_la = if step_arm == Arm::GpuSync {
                        0
                    } else {
                        lookahead
                    };
                    let (rate, lat, cpu_pct) = run_round(
                        &cpu_generator,
                        &gpu_generator,
                        size,
                        threads,
                        step_arm,
                        arm_la,
                        fraction,
                    )?;
                    if step_arm == *arm {
                        println!(
                            "{} threads={threads} round={round} chunks_s={rate:.1} p50_ms={:.2} p99_ms={:.2} cpu_pct={cpu_pct:.0}",
                            arm.label(),
                            percentile(&lat, 0.50),
                            percentile(&lat, 0.99),
                        );
                        rates.push(rate);
                        lat_all.extend(lat);
                        cpu_pcts.push(cpu_pct);
                    } else {
                        cpu_rates.push(rate);
                    }
                    if step_arm == Arm::Cpu && *arm == Arm::Cpu {
                        cpu_rates.push(rate);
                    }
                }
            }
            let _ = &mut lat_all;
            lat_all.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let (med, iqr) = median_iqr(&rates);
            if *arm == Arm::Cpu {
                cpu_med = med;
            }
            let cpu_ref_med = if *arm == Arm::Cpu {
                med
            } else {
                median_iqr(&cpu_rates).0
            };
            if *arm == Arm::Cpu {
                cpu_med = cpu_ref_med;
            }
            let speedup = if cpu_ref_med > 0.0 {
                med / cpu_ref_med
            } else {
                0.0
            };
            println!(
                "BENCH threads={threads} arm={} chunks_s={med:.1} (iqr {iqr:.1}) cpu_chunks_s={cpu_ref_med:.1} speedup={speedup:.3} p50_ms={:.2} p99_ms={:.2} lookahead={} fraction={fraction}",
                arm.label(),
                percentile(&lat_all, 0.50),
                percentile(&lat_all, 0.99),
                if *arm == Arm::GpuSync { 0 } else { lookahead },
            );
        }
        let _ = cpu_med;
    }
    let counters = horizon_core::density::batch_counters();
    let (prefetched, cache_hits, evicted, collect_ms_x1000, _ewma_ms_x1000, _fault) =
        horizon_core::density::density_batch_provider()
            .map(|p| p.provider_stats())
            .unwrap_or((0, 0, 0, 0, 0, 0));
    println!("collect_avg_ms={:.3}", collect_ms_x1000 as f64 / 1000.0);
    println!(
        "counters: final_calls={} final_served={} final_declined_dynamic={} final_declined_fill_false={} served={} volume_calls={} declined_dynamic={} declined_no_provider={} declined_fill_false={} shadow_compared={} shadow_mismatched={} prefetch_calls={} prefetch_accepted={} adapter_prefetched={prefetched} adapter_cache_hits={cache_hits} adapter_evicted={evicted}",
        counters.final_calls,
        counters.final_served,
        counters.final_declined_dynamic,
        counters.final_declined_fill_false,
        counters.served,
        counters.volume_calls,
        counters.declined_dynamic,
        counters.declined_no_provider,
        counters.declined_fill_false,
        counters.shadow_compared,
        counters.shadow_mismatched,
        counters.prefetch_calls,
        counters.prefetch_accepted,
    );
    println!(
        "waits: fill_wait_ms_per_call={:.3} (calls={}) prefetch_ms_per_call={:.3}",
        if counters.fill_calls_timed > 0 {
            counters.fill_wait_ns as f64 / counters.fill_calls_timed as f64 / 1_000_000.0
        } else {
            0.0
        },
        counters.fill_calls_timed,
        if counters.prefetch_calls > 0 {
            counters.prefetch_ns as f64 / counters.prefetch_calls as f64 / 1_000_000.0
        } else {
            0.0
        },
    );
    Ok(())
}
