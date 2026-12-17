//! Horizon: native Rust client for Minecraft Java Edition 26.3 gameplay.
#![forbid(unsafe_code)]

#[cfg(not(any(feature = "system-allocator", feature = "alloc-census")))]
#[global_allocator]
static ALLOCATOR: horizon_threads::Allocator = horizon_threads::ALLOCATOR;
#[cfg(all(feature = "alloc-census", not(feature = "system-allocator")))]
#[global_allocator]
static ALLOCATOR: horizon_threads::CensusAllocator = horizon_threads::CensusAllocator;

/// The mod API level this game serves, kept in the program for the launcher
/// to read without running it (`horizon_mods::api_level::MARK`). `main`
/// reads it, so the linker keeps it.
static MOD_API_LEVEL: [u8; 27] = horizon_mods::api_level::MARK;

fn fmt_ms_x1000(ns: u128) -> String {
    format!("{}.{:03}", ns / 1_000_000, (ns % 1_000_000) / 1000)
}

fn cpu_seconds() -> f64 {
    let Ok(text) = std::fs::read_to_string("/proc/self/stat") else {
        return 0.0;
    };
    let fields: Vec<&str> = text.split_whitespace().collect();
    let utime: f64 = fields.get(13).and_then(|v| v.parse().ok()).unwrap_or(0.0);
    let stime: f64 = fields.get(14).and_then(|v| v.parse().ok()).unwrap_or(0.0);
    (utime + stime) / 100.0
}

/// Playtest counters table (Phase 12b): per-root rows, per-kernel
/// rows, queue/transfer/EWMA, shadow, and CPU context — so a
/// session shows whether the GPU path really served volumes and
/// where time went.
fn print_playtest_counters(tag: &str) {
    static STARTED: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    let started = *STARTED.get_or_init(std::time::Instant::now);
    let c = horizon_core::density::batch_counters();
    let (_prefetched, _hits, _evicted, collect_ms_x1000, ewma_ms_x1000, fault) =
        horizon_world::worldgen::gpu_adapter::playtest_stats();
    eprintln!(
        "[wgoCL] {tag} final={}/{} served={} shadow={}/{} mismatched={} collect_avg_ms={:.3} ewma_batch_ms={:.3} fault_disabled={}",
        c.final_served,
        c.final_calls,
        c.served,
        c.shadow_compared,
        c.shadow_mismatched,
        c.shadow_mismatched,
        collect_ms_x1000 as f64 / 1000.0,
        ewma_ms_x1000 as f64 / 1000.0,
        fault != 0,
    );
    eprintln!(
        "[wgoCL] roots: name req served | not_ready timeout dynamic unsupported point shed fault other | point-samples"
    );
    for r in horizon_core::density::root_counters() {
        if r.requests == 0 && r.point_samples == 0 && r.served == 0 {
            continue;
        }
        eprintln!(
            "[wgoCL]   {:<24} req={} served={} | {} {} {} {} {} {} {} {} | point={}",
            r.name,
            r.requests,
            r.served,
            r.declined_not_ready,
            r.declined_timeout,
            r.declined_dynamic,
            r.declined_unsupported,
            r.declined_point_sample,
            r.declined_shed,
            r.declined_fault,
            r.declined_other,
            r.point_samples,
        );
    }
    eprintln!("[wgoCL] kernels: name launches points enqueue_ms device_ms");
    for (label, launches, points, enqueue_ns, device_ns) in
        horizon_world::worldgen::gpu_adapter::playtest_kernel_stats()
    {
        eprintln!(
            "[wgoCL]   {:<18} launches={launches} points={points} enqueue_ms={} device_ms={}",
            label,
            fmt_ms_x1000(enqueue_ns),
            fmt_ms_x1000(device_ns),
        );
    }
    let (pending, transfer_ns, transfer_bytes) =
        horizon_world::worldgen::gpu_adapter::playtest_pending();
    let elapsed = started.elapsed().as_secs_f64().max(0.001);
    eprintln!(
        "[wgoCL] queue: pending_async={pending} batch_ewma_ms={:.3} transfer_mb={:.1} transfer_ms={} | cpu: workers={} process_cpu_pct={:.0} (ref density CPU 3.39ms/chunk)",
        ewma_ms_x1000 as f64 / 1000.0,
        transfer_bytes as f64 / 1_000_000.0,
        fmt_ms_x1000(u128::from(transfer_ns)),
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(0),
        cpu_seconds() / elapsed * 100.0,
    );
    let (cache_misses, cache_bytes) = horizon_world::worldgen::gpu_adapter::playtest_cache_stats();
    let (batches, exec_ns, service_ewma_ns, shed_sync, not_ready_total, timeout_total) =
        horizon_world::worldgen::gpu_adapter::playtest_runtime_stats();
    let elapsed_ns = started.elapsed().as_nanos();
    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    eprintln!(
        "[wgoCL] runtime: batches={batches} dispatcher_busy={:.1}% service_ewma_ms={:.3} shed_sync={shed_sync} not_ready={not_ready_total} timeout={timeout_total} | cache: misses={cache_misses} bytes={cache_bytes} (cap {}) | blocked_worker~{:.1}%",
        if elapsed_ns > 0 {
            exec_ns as f64 / elapsed_ns as f64 * 100.0
        } else {
            0.0
        },
        service_ewma_ns as f64 / 1_000_000.0,
        horizon_world::worldgen::gpu_adapter::cache_cap_bytes_for_table(),
        if elapsed_ns > 0 {
            c.fill_wait_ns as f64 / (elapsed_ns as f64 * workers as f64) * 100.0
        } else {
            0.0
        },
    );
    eprintln!(
        "[wgoCL] threads: {}",
        horizon_world::worldgen::gpu_adapter::thread_cpu_table()
    );
    eprintln!(
        "[wgoCL] stages: biome/climate CPU | noise-density GPU(final_density)+CPU | interpolation-fill GPU | surface CPU | carvers CPU | features CPU | structures CPU | light CPU"
    );
}

/// Startup OpenCL setting (Phase 17 B5): CLI `--wgocl-mode=` wins,
/// then options.txt `gpuWorldgenMode`, then adapter defaults.
/// `force` is honoured only with `WGOCL_DEV=1` (dev-only knob).
fn apply_wgocl_startup_settings() {
    let mut mode: Option<String> = None;
    for arg in std::env::args() {
        if let Some(value) = arg.strip_prefix("--wgocl-mode=") {
            mode = Some(value.to_string());
        }
    }
    if mode.is_none() {
        let options = horizon_client::logging::player_dir().join("options.txt");
        if let Ok(text) = std::fs::read_to_string(&options) {
            for line in text.lines() {
                if let Some(value) = line.strip_prefix("gpuWorldgenMode:") {
                    mode = Some(value.trim().to_string());
                }
            }
        }
    }
    let Some(mode) = mode else {
        return;
    };
    let dev = std::env::var_os("WGOCL_DEV").is_some();
    let (enabled, effective) = match mode.as_str() {
        "off" => (false, "off"),
        "force" if dev => (true, "force"),
        _ => (true, "auto"),
    };
    horizon_world::worldgen::gpu_adapter::apply_startup_settings(enabled, effective);
}

fn main() {
    std::hint::black_box(&MOD_API_LEVEL);
    apply_wgocl_startup_settings();
    // OpenCL worldgen tier entry hook (Phase 11.5): enables
    // per-pipeline GPU providers when WGOCL_ENABLED=1 (no-op otherwise).
    let wgo_enabled = horizon_world::worldgen::gpu_adapter::init_from_env();
    if wgo_enabled {
        eprintln!(
            "OpenCL worldgen playtest: EXPERIMENTAL — exact-or-off (declines fall back to CPU, results bit-identical); \
             measured slower than CPU on the test machine (about 0.5-0.9x). Use a throwaway world. \
             Disable with WGOCL_ENABLED=0. Counters print every 30s to stderr."
        );
        std::thread::spawn(|| {
            loop {
                std::thread::sleep(std::time::Duration::from_secs(30));
                print_playtest_counters("tick");
            }
        });
    }
    horizon_client::entry::main();
    if wgo_enabled {
        horizon_world::worldgen::gpu_adapter::shutdown_all_providers();
    }
    if wgo_enabled {
        print_playtest_counters("exit");
    }
}
