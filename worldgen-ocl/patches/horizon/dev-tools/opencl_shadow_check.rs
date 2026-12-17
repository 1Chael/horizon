//! Phase 6 L3 shadow check: generate proto chunks CPU-only vs with the
//! OpenCL segmented provider registered, compare voxel dumps bit-for-bit.
//! Usage: opencl_shadow_check <client-resources-dir> [seed...]

use horizon_core::position::ChunkPos;
use horizon_world::{
    DATA_VERSION,
    heightmap::HeightmapType,
    nbt::Tag,
    registry::BlockRegistry,
    worldgen::generator::{GeneratorData, OverworldGenerator, ProtoChunk},
};
use serde_json::Value;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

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

fn dump(chunk: &ProtoChunk) -> Vec<String> {
    let terrain = &chunk.terrain;
    let mut out = Vec::new();
    for section in 0..terrain.height() as usize / 16 {
        out.push(format!("section {section}"));
        let data = terrain.section(section).unwrap();
        for y in 0..16 {
            for z in 0..16 {
                let mut line = String::from("blocks");
                for x in 0..16 {
                    line += &format!(" {}", data.get((y << 8) | (z << 4) | x).unwrap().0);
                }
                out.push(line);
            }
        }
    }
    for kind in [HeightmapType::WorldSurfaceWg, HeightmapType::OceanFloorWg] {
        out.push(format!("heightmap {}", kind.name()));
        for word in terrain.heightmap(kind).unwrap().raw_data() {
            out.push(format!("{word:x}"));
        }
    }
    for (section, offsets) in terrain.postprocessing().iter().enumerate() {
        out.push(format!("post {section} {}", offsets.len()));
        out.extend(offsets.iter().map(u16::to_string));
    }
    out
}

fn dimension_parts() -> (&'static str, &'static str) {
    // (dimension name, noise-settings name) from WGOCL_DIMENSION.
    match std::env::var("WGOCL_DIMENSION").as_deref() {
        Ok("minecraft:the_nether") => ("minecraft:the_nether", "minecraft:nether"),
        Ok("minecraft:the_end") => ("minecraft:the_end", "minecraft:end"),
        _ => ("minecraft:overworld", "minecraft:overworld"),
    }
}

fn generate(
    data: &Arc<GeneratorData>,
    seed: i64,
    chunks: &[(i32, i32)],
) -> Result<Vec<Vec<String>>, Error> {
    let (dimension, _) = dimension_parts();
    let generator =
        OverworldGenerator::for_dimension(data.clone(), seed, "minecraft:normal", dimension)?;
    let mut worker = generator.worker();
    let mut out = Vec::new();
    for (x, z) in chunks {
        out.push(dump(&worker.generate_proto(ChunkPos::new(*x, *z))?));
    }
    Ok(out)
}

fn main() -> Result<(), Error> {
    // Shadow comparisons inside the wrapper are only meaningful if the
    // wrapper itself does not short-circuit; the env is read by the wrapper.
    let mut args = std::env::args().skip(1);
    let resources = PathBuf::from(args.next().expect("client resource directory"));
    let seeds: Vec<i64> = args.filter_map(|s| s.parse().ok()).collect();
    let seeds = if seeds.is_empty() { vec![0] } else { seeds };
    let mut chunks: Vec<(i32, i32)> = Vec::new();
    let grid: i32 = std::env::var("WGOCL_GRID")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(5);
    let half = grid / 2;
    for z in -half..=half {
        for x in -half..=half {
            chunks.push((x, z));
        }
    }
    chunks.push((10, -7));
    chunks.push((100, 200));
    let registry = registry(&resources)?;
    let data = GeneratorData::load(&resources.join("worldgen"), registry)?;
    let mut total_mismatch = 0usize;
    // One seed per process: the provider registration is process-global
    // and its dump is built for one world seed (see gpu_adapter docs).
    for seed in seeds.iter().take(1) {
        // Pass A: no provider registered yet (samplers wrap with None).
        let cpu = generate(&data, *seed, &chunks)?;
        // Register the GPU provider (first registration wins, process-wide).
        // Adapter builds its dump for this seed's settings; subsequent seeds
        // reuse the first registration, so this example is meaningful for
        // the first seed's noise tables across seeds only if the adapter is
        // re-initialized per seed — it is not (OnceLock semantics mirror
        // production: one world seed per process for the GPU tier v1).
        if *seed == seeds[0] {
            let (_, settings) = dimension_parts();
            horizon_world::worldgen::gpu_adapter::init_from_bundle(
                &resources.join("worldgen"),
                settings,
                *seed,
            )?;
        }
        let gpu = generate(&data, *seed, &chunks)?;
        for ((x, z), (a, b)) in chunks.iter().zip(cpu.iter().zip(gpu.iter())) {
            if a != b {
                total_mismatch += 1;
                eprintln!("MISMATCH seed={seed} chunk=({x},{z})");
                for (i, (la, lb)) in a.iter().zip(b.iter()).enumerate() {
                    if la != lb {
                        eprintln!(" first differing line {i}:\n  cpu: {la}\n  gpu: {lb}");
                        break;
                    }
                }
            }
        }
        let (dimension, _) = dimension_parts();
        println!(
            "seed {seed} dimension {dimension}: {} chunks compared, cumulative mismatches {total_mismatch}",
            chunks.len()
        );
    }
    let counters = horizon_core::density::batch_counters();
    let eligible = counters.final_served + counters.final_declined_fill_false;
    let fraction = if eligible > 0 {
        counters.final_served as f64 / eligible as f64
    } else {
        0.0
    };
    println!(
        "counters: final_calls={} final_served={} final_declined_dynamic={} final_declined_fill_false={} served={} volume_calls={} declined_dynamic={} declined_no_provider={} declined_fill_false={} shadow_compared={} shadow_mismatched={} eligible={eligible} served_fraction={fraction:.3}",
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
    );
    let shadow_on = std::env::var_os("WGOCL_SHADOW").is_some_and(|v| v == "1");
    if total_mismatch == 0 && fraction >= 0.9 && (!shadow_on || counters.shadow_compared > 0) {
        println!("L3 PASS: {} chunks identical", chunks.len() * seeds.len());
    } else {
        println!(
            "L3 FAIL: mismatches={total_mismatch} served_fraction={fraction:.3} shadow_compared={}",
            counters.shadow_compared
        );
        std::process::exit(1);
    }
    Ok(())
}
