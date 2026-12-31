//! First-contact probe child (Phase 17 B2).
//!
//! Runs platform enumeration, the ladder probe build, a known-answer
//! leaves eval, and a program-cache load exercise in a disposable
//! process. The parent reads only the verdict file this writes; a
//! crash/hang here can never take the game down, and the parent
//! marks the device key unsafe instead of retrying.
//!
//! Usage: `wgocl-probe --out <verdict-file> --cache-dir <dir>`

use std::process::ExitCode;

fn arg_value(args: &[String], flag: &str) -> Option<String> {
    let pos = args.iter().position(|a| a == flag)?;
    args.get(pos.saturating_add(1)).cloned()
}

fn clock_milli() -> u64 {
    let mut total: u64 = 0;
    let mut count: u64 = 0;
    if let Ok(entries) = std::fs::read_dir("/sys/devices/system/cpu/cpufreq") {
        for entry in entries.flatten() {
            if !entry.file_name().to_string_lossy().starts_with("policy") {
                continue;
            }
            if let Ok(text) = std::fs::read_to_string(entry.path().join("scaling_max_freq")) {
                if let Ok(khz) = text.trim().parse::<u64>() {
                    total = total.saturating_add(khz);
                    count = count.saturating_add(1);
                }
            }
        }
    }
    if count == 0 {
        return 0;
    }
    total
        .checked_div(count)
        .and_then(|v| v.checked_div(1000))
        .unwrap_or(0)
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    let Some(out) = arg_value(&args, "--out") else {
        eprintln!("wgocl-probe: --out <file> required");
        return ExitCode::FAILURE;
    };
    if let Some(dir) = arg_value(&args, "--cache-dir") {
        // Session cache dir for the child must match the parent's so
        // the load exercise covers the real entries.
        std::env::set_var("WGOCL_PROGRAM_CACHE", dir);
    }
    // A stale sentinel from a killed run must not poison validation
    // (the parent game applies its own stale check on session open).
    if let Ok(dir) = std::env::var("WGOCL_PROGRAM_CACHE") {
        if !dir.is_empty() {
            worldgen_ocl::clear_stale_sentinels(std::path::Path::new(&dir));
        }
    }
    // Exercise the binary-cache LOAD path inside the child.
    std::env::set_var("WGOCL_PROGRAM_CACHE_LOAD", "1");
    match run(&out) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("wgocl-probe: {e}");
            // Best-effort unsafe verdict so the parent never retries.
            drop(std::fs::write(&out, "mode=unsafe-child\ncopy_mode=pageable\nclock_ghz_milli=0\nworkers=0\ndriver=\ncrate_version=\n"));
            ExitCode::FAILURE
        }
    }
}

fn run(out: &str) -> Result<(), String> {
    let loaded = worldgen_ocl::OclRuntime::try_load().map_err(|e| e.to_string())?;
    let Some(runtime) = loaded else {
        return Err("no OpenCL runtime".into());
    };
    let certificates = runtime.certificates().map_err(|e| e.to_string())?;
    let cert = certificates
        .iter()
        .find(|c| c.capability.eligible)
        .ok_or_else(|| "no eligible device".to_string())?;
    let label = format!("{} / {}", cert.platform_name, cert.device_name);
    let modes = worldgen_ocl::probe::ladder_modes(cert.single_fp_config);
    let mode = modes
        .first()
        .ok_or_else(|| "empty mode ladder".to_string())?
        .clone();
    // Exercise build + cache load through a real provider eval.
    let config = worldgen_ocl::ProviderConfig {
        device_label: label.clone(),
        options: mode.options.clone(),
        timeout: std::time::Duration::from_secs(60),
        max_wait: std::time::Duration::from_secs(60),
        mode: worldgen_ocl::ProviderMode::Force,
        program_cache_load_authorized: true,
        ..worldgen_ocl::ProviderConfig::default()
    };
    let provider = runtime.into_provider(config).map_err(|e| e.to_string())?;
    let mut perm = [0u8; 256];
    for (i, slot) in perm.iter_mut().enumerate() {
        *slot = u8::try_from(i).unwrap_or(0);
    }
    let octaves = vec![worldgen_ocl::leaves::OctaveParams {
        offsets: [1.5, -2.25, 3.75],
        perm,
        freq: 1.0,
        amp: 1.0,
        smear: None,
    }];
    let points: Vec<[f64; 3]> = vec![[0.5, 1.5, 2.5], [10.25, -3.5, 7.75]];
    let _values = provider
        .try_eval_leaves(&points, 1.0, 1.0, &octaves)
        .map_err(|e| e.to_string())?;
    let stats = provider.stats_extended();
    provider.shutdown();
    let workers =
        std::thread::available_parallelism().map_or(0, |n| u64::try_from(n.get()).unwrap_or(0));
    let verdict = worldgen_ocl::DeviceVerdict {
        mode: mode.name.clone(),
        copy_mode: "pageable".into(),
        clock_ghz_milli: clock_milli(),
        workers,
        driver: cert.driver_version.clone(),
        crate_version: env!("CARGO_PKG_VERSION").into(),
    };
    eprintln!(
        "wgocl-probe: ok mode={} cache_hits={} cache_builds={}",
        mode.name, stats.cache_load_hits, stats.cache_builds
    );
    std::fs::write(out, worldgen_ocl::render_verdict(&verdict)).map_err(|e| e.to_string())?;
    Ok(())
}
