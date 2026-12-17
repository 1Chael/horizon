//! `ocl-cert`: enumerate devices and print certificates as JSON.
//!
//! Output contains no serial numbers, hostnames, UUIDs or MAC addresses.
//! With no `OpenCL` runtime installed it prints one log line to stderr and
//! exits 0 (plan W4: absent runtime = one log line, no error).

use std::process::ExitCode;

fn main() -> ExitCode {
    match run() {
        Ok(code) => code,
        Err(message) => {
            eprintln!("ocl-cert: {message}");
            ExitCode::from(2)
        }
    }
}

fn run() -> Result<ExitCode, String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let Some(pos) = args.iter().position(|a| a == "--soak") {
        let secs: u64 = args
            .get(
                pos.checked_add(1)
                    .ok_or_else(|| "bad --soak position".to_string())?,
            )
            .and_then(|s| s.parse().ok())
            .unwrap_or(60);
        return run_soak(secs);
    }
    if args.iter().any(|a| a == "--bench-cpuoff") {
        return run_bench_cpuoff();
    }
    if args.iter().any(|a| a == "--hybridbench") {
        return run_hybridbench();
    }
    if args.iter().any(|a| a == "--bundle") {
        return run_bundle();
    }
    if args.iter().any(|a| a == "--copybench") {
        let runtime = match worldgen_ocl::OclRuntime::try_load() {
            Ok(Some(runtime)) => runtime,
            Ok(None) => {
                eprintln!("worldgen-ocl: OpenCL runtime not found; GPU worldgen disabled");
                return Ok(ExitCode::SUCCESS);
            }
            Err(e) => return Err(e.to_string()),
        };
        let report = runtime.copy_bench().map_err(|e| e.to_string())?;
        println!("{report}");
        return Ok(ExitCode::SUCCESS);
    }
    if let Some(pos) = args.iter().position(|a| a == "--replay-batch") {
        let path = args
            .get(pos.saturating_add(1))
            .ok_or_else(|| "missing graph dump path after --replay-batch".to_string())?
            .clone();
        return run_replay_batch(&path);
    }
    if args.iter().any(|a| a == "--classbench") {
        return run_classbench();
    }
    if args.iter().any(|a| a == "--segbench-batch-seg") {
        return run_segbench_batch_seg();
    }
    if args.iter().any(|a| a == "--segbench-batch") {
        return run_segbench_batch();
    }
    if args.iter().any(|a| a == "--segbench") {
        return run_segbench();
    }
    if let Some(pos) = args.iter().position(|a| a == "--graph") {
        let path = args
            .get(
                pos.checked_add(1)
                    .ok_or_else(|| "bad --graph position".to_string())?,
            )
            .ok_or_else(|| "--graph needs a dump file path".to_string())?;
        return run_graph(path);
    }
    if let Some(pos) = args.iter().position(|a| a == "--graph1b") {
        let path = args
            .get(
                pos.checked_add(1)
                    .ok_or_else(|| "bad --graph1b position".to_string())?,
            )
            .ok_or_else(|| "--graph1b needs a dump file path".to_string())?;
        return run_graph1b(path);
    }
    if let Some(pos) = args.iter().position(|a| a == "--leaves") {
        let path = args
            .get(
                pos.checked_add(1)
                    .ok_or_else(|| "bad --leaves position".to_string())?,
            )
            .ok_or_else(|| "--leaves needs a dump file path".to_string())?;
        return run_leaves(path);
    }
    if args.iter().any(|a| a == "--probe" || a == "--probe-fresh") {
        return run_probe(args.iter().any(|a| a == "--probe-fresh"));
    }
    let runtime = match worldgen_ocl::OclRuntime::try_load() {
        Ok(Some(runtime)) => runtime,
        Ok(None) => {
            eprintln!("worldgen-ocl: OpenCL runtime not found; GPU worldgen disabled");
            return Ok(ExitCode::SUCCESS);
        }
        Err(e) => return Err(e.to_string()),
    };
    let certificates = runtime.certificates().map_err(|e| e.to_string())?;
    let json = serde_json::to_string_pretty(&certificates).map_err(|e| e.to_string())?;
    println!("{json}");
    Ok(ExitCode::SUCCESS)
}

/// `ocl-cert --probe [--probe-fresh]`: L0 probe reports for eligible devices
/// under the Phase 2b mode ladder, with a per-device per-mode file cache
/// keyed by device label + options + source hash.
fn run_bundle() -> Result<ExitCode, String> {
    // Compatibility bundle (Phase 16.2): certificates only, with
    // env override values scrubbed (keys only) — no identifiers,
    // paths, UUIDs or hostnames. Volunteers paste this JSON.
    let runtime = match worldgen_ocl::OclRuntime::try_load() {
        Ok(Some(runtime)) => runtime,
        Ok(None) => {
            println!("{{}}");
            return Ok(ExitCode::SUCCESS);
        }
        Err(e) => return Err(e.to_string()),
    };
    let certificates = runtime.certificates().map_err(|e| e.to_string())?;
    let devices: Vec<serde_json::Value> = certificates
        .iter()
        .map(|c| {
            serde_json::json!({
                "platform_name": c.platform_name,
                "platform_version": c.platform_version,
                "platform_vendor": c.platform_vendor,
                "device_name": c.device_name,
                "device_vendor": c.device_vendor,
                "device_version": c.device_version,
                "driver_version": c.driver_version,
                "device_kind": c.device_kind,
                "compute_units": c.compute_units,
                "max_clock_mhz": c.max_clock_mhz,
                "global_mem_bytes": c.global_mem_bytes,
                "max_mem_alloc_bytes": c.max_mem_alloc_bytes,
                "single_fp_config": c.single_fp_config,
                "correctly_rounded_single": c.correctly_rounded_single,
                "host_unified_memory": c.host_unified_memory,
                "fp64_native": c.fp64_native,
                "eligible": c.capability.eligible,
                "rejection_reasons": c.capability.rejection_reasons,
                "env_override_keys": c.env_overrides.iter()
                    .map(|e| e.split('=').next().unwrap_or("").to_string())
                    .collect::<Vec<_>>(),
            })
        })
        .collect();
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({ "devices": devices }))
            .map_err(|e| e.to_string())?
    );
    Ok(ExitCode::SUCCESS)
}

fn run_probe(fresh: bool) -> Result<ExitCode, String> {
    use worldgen_ocl::probe::{cache_key, ladder_modes, source_hash, MAD_OPTIONS};
    let runtime = match worldgen_ocl::OclRuntime::try_load() {
        Ok(Some(runtime)) => runtime,
        Ok(None) => {
            eprintln!("worldgen-ocl: OpenCL runtime not found; GPU worldgen disabled");
            return Ok(ExitCode::SUCCESS);
        }
        Err(e) => return Err(e.to_string()),
    };
    let certificates = runtime.certificates().map_err(|e| e.to_string())?;
    let cache_dir = cache_directory()?;
    let want_hash = source_hash();
    let mut devices_json = Vec::new();
    for cert in certificates.iter().filter(|c| c.capability.eligible) {
        let label = format!("{} / {}", cert.platform_name, cert.device_name);
        let modes = ladder_modes(cert.single_fp_config);
        let mut reports: Vec<worldgen_ocl::ProbeReport> = Vec::new();
        for mode in &modes {
            let path = cache_dir.join(cache_key(&label, &mode.options));
            let cached = if fresh {
                None
            } else {
                read_cached(&path, &want_hash)
            };
            if let Some(mut report) = cached {
                report.mode.clone_from(&mode.name);
                reports.push(report);
            } else {
                let ran = runtime
                    .probe_eligible(&mode.options)
                    .map_err(|e| e.to_string())?;
                for mut report in ran {
                    if report.device_label == label {
                        report.mode.clone_from(&mode.name);
                        write_cached(&cache_dir, &report);
                        reports.push(report);
                    }
                }
            }
        }
        // Reports arrive in ladder order per mode loop; sort by mode order.
        reports.sort_by_key(|r| {
            modes
                .iter()
                .position(|m| m.options == r.options)
                .unwrap_or(usize::MAX)
        });
        let chosen = reports.iter().find(|r| r.pass).map(|r| r.mode.clone());
        verdict_cache_report(
            cache_dir.as_path(),
            &label,
            &cert.driver_version,
            chosen.as_deref(),
        );
        devices_json.push(serde_json::json!({
            "device_label": label,
            "single_fp_config": cert.single_fp_config,
            "correctly_rounded_single": cert.correctly_rounded_single,
            "fp64_native": cert.fp64_native,
            "env_overrides": cert.env_overrides,
            "chosen_mode": chosen,
            "reports": reports,
        }));
    }
    // Contraction-detection build (diagnostic only; never trusted).
    let mad = runtime
        .probe_eligible(MAD_OPTIONS)
        .map_err(|e| e.to_string())?;
    let payload = serde_json::json!({
        "devices": devices_json,
        "mad_build_contraction_detected": mad.iter().map(|r| r.contraction_detected).sum::<usize>(),
    });
    println!(
        "{}",
        serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())?
    );
    Ok(ExitCode::SUCCESS)
}

/// Mean CPU frequency cap in milli-GHz from cpufreq sysfs (0 if
/// unavailable). Read at probe time; used for verdict invalidation.
fn cpu_clock_ghz_milli() -> u64 {
    let mut total: u64 = 0;
    let mut count: u64 = 0;
    if let Ok(entries) = std::fs::read_dir("/sys/devices/system/cpu/cpufreq") {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().to_string();
            if !name.starts_with("policy") {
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
    // kHz -> milli-GHz: khz / 1e6 GHz * 1000 = khz / 1000.
    total
        .checked_div(count)
        .and_then(|v| v.checked_div(1000))
        .unwrap_or(0)
}

fn verdict_cache_report(
    cache_dir: &std::path::Path,
    label: &str,
    driver: &str,
    chosen: Option<&str>,
) {
    // Per-device verdict cache (Phase 16.2): keyed by label+driver,
    // invalidated by driver/worker/clock changes (see exec helpers).
    {
        let workers = match std::thread::available_parallelism() {
            Ok(n) => u64::try_from(n.get()).unwrap_or(0),
            Err(_) => 0,
        };
        let clock_milli = cpu_clock_ghz_milli();
        let vkey = format!("{label}|{driver}");
        let vpath = worldgen_ocl::verdict_cache_path(cache_dir, &vkey);
        let hit = std::fs::read_to_string(&vpath)
            .ok()
            .and_then(|text| worldgen_ocl::parse_verdict(&text))
            .is_some_and(|v| worldgen_ocl::verdict_valid(&v, driver, workers, clock_milli));
        if hit {
            eprintln!("verdict cache: hit ({})", vpath.display());
        } else if let Some(mode_name) = chosen {
            let verdict = worldgen_ocl::DeviceVerdict {
                mode: mode_name.to_string(),
                copy_mode: "pageable".into(),
                clock_ghz_milli: clock_milli,
                workers,
                driver: driver.to_string(),
                crate_version: env!("CARGO_PKG_VERSION").into(),
            };
            let wrote = std::fs::create_dir_all(cache_dir).is_ok()
                && std::fs::write(&vpath, worldgen_ocl::render_verdict(&verdict)).is_ok();
            if wrote {
                eprintln!("verdict cache: miss/rebuilt ({})", vpath.display());
            }
        }
    }
}

fn cache_directory() -> Result<std::path::PathBuf, String> {
    if let Some(dir) = std::env::var_os("WGOCL_CACHE_DIR") {
        if !dir.is_empty() {
            return Ok(std::path::PathBuf::from(dir));
        }
    }
    let base = std::env::var_os("XDG_CACHE_HOME")
        .filter(|v| !v.is_empty())
        .map(std::path::PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| std::path::PathBuf::from(h).join(".cache")))
        .ok_or_else(|| "no cache directory (set WGOCL_CACHE_DIR)".to_string())?;
    Ok(base.join("worldgen-ocl"))
}

fn read_cached(path: &std::path::Path, want_hash: &str) -> Option<worldgen_ocl::ProbeReport> {
    let text = std::fs::read_to_string(path).ok()?;
    let report: worldgen_ocl::ProbeReport = serde_json::from_str(&text).ok()?;
    if report.source_hash == want_hash {
        Some(report)
    } else {
        None
    }
}

fn write_cached(dir: &std::path::Path, report: &worldgen_ocl::ProbeReport) {
    if std::fs::create_dir_all(dir).is_err() {
        return;
    }
    let path = dir.join(worldgen_ocl::probe::cache_key(
        &report.device_label,
        &report.options,
    ));
    if let Ok(text) = serde_json::to_string_pretty(report) {
        // Best-effort cache: a failed write only loses the cache entry.
        if std::fs::write(path, text).is_err() {
            // ignored by design (see above)
        }
    }
}

struct DumpSection {
    name: String,
    octaves: Vec<worldgen_ocl::leaves::OctaveParams>,
    /// (raw point, expected unscaled bits, expected scaled bits)
    rows: Vec<([f64; 3], u32, u32)>,
    /// `old_blended` integer-lattice rows: (position, expected bits)
    blended_rows: Vec<([i32; 3], u32)>,
    /// `old_blended` stack octaves in [min, max, main] order.
    blended_octaves: Vec<Vec<worldgen_ocl::leaves::OctaveParams>>,
    /// `old_blended` scale factors in min/max/main order.
    blended_scales: Option<[f64; 4]>,
}

fn hex_u64(token: &str) -> Result<u64, String> {
    u64::from_str_radix(token, 16).map_err(|e| format!("bad hex {token}: {e}"))
}

fn hex_u32(token: &str) -> Result<u32, String> {
    u32::from_str_radix(token, 16).map_err(|e| format!("bad hex {token}: {e}"))
}

fn tok<'a>(parts: &[&'a str], index: usize) -> Result<&'a str, String> {
    parts
        .get(index)
        .copied()
        .ok_or_else(|| format!("missing token {index}"))
}

fn parse_row(parts: &[&str]) -> Result<Option<([f64; 3], u32, u32)>, String> {
    let first = tok(parts, 0)?;
    if parts.len() < 5 || first.len() != 16 || !first.chars().all(|c| c.is_ascii_hexdigit()) {
        return Ok(None);
    }
    Ok(Some((
        [
            f64::from_bits(hex_u64(first)?),
            f64::from_bits(hex_u64(tok(parts, 1)?)?),
            f64::from_bits(hex_u64(tok(parts, 2)?)?),
        ],
        hex_u32(tok(parts, 3)?)?,
        hex_u32(tok(parts, 4)?)?,
    )))
}

fn attach_octaves(
    sections: &mut [DumpSection],
    tables: &std::collections::BTreeMap<String, ([f64; 3], [u8; 256])>,
    stack_meta: &[(f64, f32, f64)],
    blended_meta: &std::collections::BTreeMap<String, (f64, f32, f64)>,
    blended_scales: Option<[f64; 4]>,
) -> Result<(), String> {
    use worldgen_ocl::leaves::OctaveParams;
    for section in sections.iter_mut() {
        match section.name.as_str() {
            "perlin_single" => {
                let (offsets, perm) = tables
                    .get("perlin_single")
                    .ok_or_else(|| "missing perlin_single table".to_string())?;
                section.octaves.push(OctaveParams {
                    offsets: *offsets,
                    perm: *perm,
                    freq: 1.0,
                    amp: 1.0,
                    smear: None,
                });
            }
            "perlin_stack4" => {
                for (i, (freq, amp, _smear)) in stack_meta.iter().enumerate() {
                    let key = format!("stack_layer{i}");
                    let (offsets, perm) = tables
                        .get(&key)
                        .ok_or_else(|| format!("missing {key} table"))?;
                    section.octaves.push(OctaveParams {
                        offsets: *offsets,
                        perm: *perm,
                        freq: *freq,
                        amp: *amp,
                        smear: None,
                    });
                }
            }
            "smeared_single" => {
                let (offsets, perm) = tables
                    .get("smeared_single")
                    .ok_or_else(|| "missing smeared_single table".to_string())?;
                section.octaves.push(OctaveParams {
                    offsets: *offsets,
                    perm: *perm,
                    freq: 1.0,
                    amp: 1.0,
                    smear: Some(3.0),
                });
            }
            "old_blended" => {
                section.blended_scales = blended_scales;
                for stack_name in ["blended_min", "blended_max", "blended_main"] {
                    let mut octaves = Vec::new();
                    for i in 0..16 {
                        let key = format!("{stack_name}_{i}");
                        let (Some((offsets, perm)), Some((freq, amp, smear))) =
                            (tables.get(&key), blended_meta.get(&key))
                        else {
                            break;
                        };
                        octaves.push(OctaveParams {
                            offsets: *offsets,
                            perm: *perm,
                            freq: *freq,
                            amp: *amp,
                            smear: Some(*smear),
                        });
                    }
                    section.blended_octaves.push(octaves);
                }
                if section.blended_octaves.len() != 3
                    || section.blended_octaves.iter().any(Vec::is_empty)
                {
                    return Err("old_blended stacks incomplete".to_string());
                }
            }
            other => return Err(format!("unknown section {other}")),
        }
    }
    Ok(())
}

#[expect(
    clippy::too_many_lines,
    reason = "single-pass dump parser; splitting would scatter section state"
)]
fn parse_dump(path: &str) -> Result<Vec<DumpSection>, String> {
    use std::collections::BTreeMap;
    let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    let mut tables: BTreeMap<String, ([f64; 3], [u8; 256])> = BTreeMap::new();
    let mut stack_meta: Vec<(f64, f32, f64)> = Vec::new();
    let mut blended_meta: std::collections::BTreeMap<String, (f64, f32, f64)> =
        std::collections::BTreeMap::new();
    let mut blended_scales_local: Option<[f64; 4]> = None;
    let mut sections: Vec<DumpSection> = Vec::new();
    let mut current: Option<DumpSection> = None;
    for line in text.lines() {
        let parts: Vec<&str> = line.split_whitespace().collect();
        let in_blended = current.as_ref().is_some_and(|s| s.name == "old_blended");
        if in_blended && parts.len() == 4 {
            let parse_i32 = |token: &str| -> Result<i32, String> {
                // Dump encodes i64 coords as their u64 bit patterns in hex.
                let bits = u64::from_str_radix(token, 16).map_err(|e| e.to_string())?;
                let wide = i64::from_le_bytes(bits.to_le_bytes());
                i32::try_from(wide).map_err(|_| "blended coord out of i32 range".to_string())
            };
            let pos = [
                parse_i32(tok(&parts, 0)?)?,
                parse_i32(tok(&parts, 1)?)?,
                parse_i32(tok(&parts, 2)?)?,
            ];
            if let Some(section) = current.as_mut() {
                section.blended_rows.push((pos, hex_u32(tok(&parts, 3)?)?));
            }
            continue;
        }
        if let Some(row) = parse_row(&parts)? {
            let section = current
                .as_mut()
                .ok_or_else(|| "data row before section".to_string())?;
            section.rows.push(row);
            continue;
        }
        match parts.first().copied() {
            Some("section") => {
                if let Some(done) = current.take() {
                    sections.push(done);
                }
                current = Some(DumpSection {
                    name: tok(&parts, 1).unwrap_or("").to_string(),
                    octaves: Vec::new(),
                    rows: Vec::new(),
                    blended_rows: Vec::new(),
                    blended_octaves: Vec::new(),
                    blended_scales: None,
                });
            }
            Some(key) if line.contains(" offsets ") => {
                let offsets = [
                    f64::from_bits(hex_u64(tok(&parts, 2)?)?),
                    f64::from_bits(hex_u64(tok(&parts, 3)?)?),
                    f64::from_bits(hex_u64(tok(&parts, 4)?)?),
                ];
                tables.insert(key.to_string(), (offsets, [0u8; 256]));
            }
            Some(key) if line.contains(" permutations ") => {
                let hex = tok(&parts, 2)?;
                let mut perm = [0u8; 256];
                for (i, pair) in hex.as_bytes().chunks(2).enumerate() {
                    let byte = u8::from_str_radix(
                        std::str::from_utf8(pair).map_err(|e| e.to_string())?,
                        16,
                    )
                    .map_err(|e| e.to_string())?;
                    if let Some(slot) = perm.get_mut(i) {
                        *slot = byte;
                    }
                }
                if let Some(entry) = tables.get_mut(key) {
                    entry.1 = perm;
                }
            }
            Some(_) if line.contains(" freq ") => {
                let freq = f64::from_bits(hex_u64(tok(&parts, 2)?)?);
                let amp = f32::from_bits(hex_u32(tok(&parts, 4)?)?);
                let smear = if parts.len() > 6 {
                    f64::from_bits(hex_u64(tok(&parts, 6)?)?)
                } else {
                    0.0
                };
                stack_meta.push((freq, amp, smear));
                let key = tok(&parts, 0)?;
                if key.starts_with("blended_") {
                    blended_meta.insert(key.to_string(), (freq, amp, smear));
                }
            }
            Some("blended_scales") => {
                blended_scales_local = Some([
                    f64::from_bits(hex_u64(tok(&parts, 1)?)?),
                    f64::from_bits(hex_u64(tok(&parts, 2)?)?),
                    f64::from_bits(hex_u64(tok(&parts, 3)?)?),
                    f64::from_bits(hex_u64(tok(&parts, 4)?)?),
                ]);
            }
            _ => {}
        }
    }
    if let Some(done) = current.take() {
        sections.push(done);
    }
    attach_octaves(
        &mut sections,
        &tables,
        &stack_meta,
        &blended_meta,
        blended_scales_local,
    )?;
    Ok(sections)
}

/// `ocl-cert --leaves <dump>`: L1 leaf differential vs the production oracle
/// dump, per eligible device per ladder mode, plus a Rust-reference check.
fn run_leaves(path: &str) -> Result<ExitCode, String> {
    use worldgen_ocl::leaves::{eval_reference, reduce_point};
    use worldgen_ocl::probe::ladder_modes;
    let mut sections = parse_dump(path)?;
    let blended_path = format!("{path}.blended");
    if std::path::Path::new(&blended_path).exists() {
        sections.extend(parse_dump(&blended_path)?);
    }
    let runtime = match worldgen_ocl::OclRuntime::try_load() {
        Ok(Some(runtime)) => runtime,
        Ok(None) => {
            eprintln!("worldgen-ocl: OpenCL runtime not found; GPU worldgen disabled");
            return Ok(ExitCode::SUCCESS);
        }
        Err(e) => return Err(e.to_string()),
    };
    let certificates = runtime.certificates().map_err(|e| e.to_string())?;
    let mut out_sections = Vec::new();
    for section in &sections {
        if section.name == "old_blended" {
            out_sections.push(run_blended_section(section, &runtime, &certificates)?);
            continue;
        }
        let points: Vec<[f64; 3]> = section.rows.iter().map(|r| r.0).collect();
        // Rust reference (device-independent) on the unscaled expectations.
        let reduced: Vec<worldgen_ocl::leaves::Reduced> = points
            .iter()
            .flat_map(|raw| {
                section
                    .octaves
                    .iter()
                    .map(move |oct| reduce_point(*raw, 1.0, 1.0, oct))
            })
            .collect();
        let reference = eval_reference(&reduced, &section.octaves).map_err(|e| e.to_string())?;
        let ref_mismatches = reference
            .iter()
            .zip(section.rows.iter())
            .filter(|(got, row)| got.to_bits() != row.1)
            .count();
        let mut device_results = Vec::new();
        for cert in certificates.iter().filter(|c| c.capability.eligible) {
            let label = format!("{} / {}", cert.platform_name, cert.device_name);
            for mode in ladder_modes(cert.single_fp_config) {
                let started = std::time::Instant::now();
                let got = runtime
                    .eval_leaves_device(&label, &mode.options, &points, 1.0, 1.0, &section.octaves)
                    .map_err(|e| e.to_string())?;
                let mut mismatches = 0usize;
                let mut first: Option<String> = None;
                for (i, (value, row)) in got.iter().zip(section.rows.iter()).enumerate() {
                    if value.to_bits() != row.1 {
                        mismatches = mismatches.saturating_add(1);
                        if first.is_none() {
                            first = Some(format!(
                                "index {i}: got {:08x} want {:08x}",
                                value.to_bits(),
                                row.1
                            ));
                        }
                    }
                }
                device_results.push(serde_json::json!({
                    "device_label": label,
                    "mode": mode.name,
                    "options": mode.options,
                    "mismatches": mismatches,
                    "total": section.rows.len(),
                    "first_mismatch": first,
                    "elapsed_ms": started.elapsed().as_millis(),
                }));
            }
        }
        out_sections.push(serde_json::json!({
            "section": section.name,
            "total": section.rows.len(),
            "reference_mismatches": ref_mismatches,
            "devices": device_results,
        }));
        if section.name == "perlin_single" {
            out_sections.push(run_scaled_section(section, &runtime, &certificates)?);
        }
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({ "sections": out_sections }))
            .map_err(|e| e.to_string())?
    );
    Ok(ExitCode::SUCCESS)
}

fn java_min_f32(a: f32, b: f32) -> f32 {
    if a.is_nan() {
        return a;
    }
    if a == 0.0 && b == 0.0 {
        return f32::from_bits(a.to_bits() | b.to_bits());
    }
    if a <= b {
        a
    } else {
        b
    }
}

#[expect(
    clippy::float_cmp,
    reason = "production interpolate compares alpha to 0.0/1.0 exactly"
)]
fn compose_blended(lo_v: f32, mid_v: f32, hi_v: f32) -> f32 {
    let shifted = mid_v + 0.5;
    let alpha = if shifted < 0.0 {
        0.0
    } else {
        java_min_f32(shifted, 1.0)
    };
    if alpha == 0.0 {
        lo_v
    } else if alpha == 1.0 {
        hi_v
    } else {
        lo_v + alpha * (hi_v - lo_v)
    }
}

fn run_scaled_section(
    section: &DumpSection,
    runtime: &worldgen_ocl::OclRuntime,
    certificates: &[worldgen_ocl::DeviceCertificate],
) -> Result<serde_json::Value, String> {
    use worldgen_ocl::leaves::{eval_reference, reduce_point};
    use worldgen_ocl::probe::ladder_modes;
    let points: Vec<[f64; 3]> = section.rows.iter().map(|r| r.0).collect();
    let reduced: Vec<worldgen_ocl::leaves::Reduced> = points
        .iter()
        .flat_map(|raw| {
            section
                .octaves
                .iter()
                .map(move |oct| reduce_point(*raw, 0.25, 0.25, oct))
        })
        .collect();
    let reference = eval_reference(&reduced, &section.octaves).map_err(|e| e.to_string())?;
    let ref_mismatches = reference
        .iter()
        .zip(section.rows.iter())
        .filter(|(got, row)| got.to_bits() != row.2)
        .count();
    let mut device_results = Vec::new();
    for cert in certificates.iter().filter(|c| c.capability.eligible) {
        let label = format!("{} / {}", cert.platform_name, cert.device_name);
        for mode in ladder_modes(cert.single_fp_config) {
            let started = std::time::Instant::now();
            let got = runtime
                .eval_leaves_device(&label, &mode.options, &points, 0.25, 0.25, &section.octaves)
                .map_err(|e| e.to_string())?;
            let mut mismatches = 0usize;
            let mut first: Option<String> = None;
            for (i, (value, row)) in got.iter().zip(section.rows.iter()).enumerate() {
                if value.to_bits() != row.2 {
                    mismatches = mismatches.saturating_add(1);
                    if first.is_none() {
                        first = Some(format!(
                            "index {i}: got {:08x} want {:08x}",
                            value.to_bits(),
                            row.2
                        ));
                    }
                }
            }
            device_results.push(serde_json::json!({
                "device_label": label,
                "mode": mode.name,
                "options": mode.options,
                "mismatches": mismatches,
                "total": section.rows.len(),
                "first_mismatch": first,
                "elapsed_ms": started.elapsed().as_millis(),
            }));
        }
    }
    Ok(serde_json::json!({
        "section": "perlin_single_scaled",
        "total": section.rows.len(),
        "reference_mismatches": ref_mismatches,
        "devices": device_results,
    }))
}

fn run_blended_section(
    section: &DumpSection,
    runtime: &worldgen_ocl::OclRuntime,
    certificates: &[worldgen_ocl::DeviceCertificate],
) -> Result<serde_json::Value, String> {
    use worldgen_ocl::leaves::{eval_reference, reduce_point};
    use worldgen_ocl::probe::ladder_modes;
    let scales = section
        .blended_scales
        .ok_or_else(|| "old_blended scales missing".to_string())?;
    let points: Vec<[f64; 3]> = section
        .blended_rows
        .iter()
        .map(|(pos, _)| [f64::from(pos[0]), f64::from(pos[1]), f64::from(pos[2])])
        .collect();
    // Reference composition.
    let stack_scales = [
        (scales[0], scales[1]),
        (scales[0], scales[1]),
        (scales[2], scales[3]),
    ];
    let mut ref_stacks: Vec<Vec<f32>> = Vec::new();
    for (stack, (xz, ys)) in section.blended_octaves.iter().zip(stack_scales.iter()) {
        let reduced: Vec<worldgen_ocl::leaves::Reduced> = points
            .iter()
            .flat_map(|raw| {
                stack
                    .iter()
                    .map(move |oct| reduce_point(*raw, *xz, *ys, oct))
            })
            .collect();
        ref_stacks.push(eval_reference(&reduced, stack).map_err(|e| e.to_string())?);
    }
    let [ref_lo, ref_hi, ref_mid] = ref_stacks.as_slice() else {
        return Err("blended reference stacks != 3".to_string());
    };
    let ref_mismatches = section
        .blended_rows
        .iter()
        .zip(ref_lo.iter().zip(ref_hi.iter()).zip(ref_mid.iter()))
        .filter(|(row, ((lo, hi), mid))| compose_blended(**lo, **mid, **hi).to_bits() != row.1)
        .count();
    let mut device_results = Vec::new();
    for cert in certificates.iter().filter(|c| c.capability.eligible) {
        let label = format!("{} / {}", cert.platform_name, cert.device_name);
        for mode in ladder_modes(cert.single_fp_config) {
            let started = std::time::Instant::now();
            let mut stacks: Vec<Vec<f32>> = Vec::new();
            for (stack, (xz, ys)) in section.blended_octaves.iter().zip(stack_scales.iter()) {
                let got = runtime
                    .eval_leaves_device(&label, &mode.options, &points, *xz, *ys, stack)
                    .map_err(|e| e.to_string())?;
                stacks.push(got);
            }
            let [dev_lo, dev_hi, dev_mid] = stacks.as_slice() else {
                return Err("blended device stacks != 3".to_string());
            };
            let mut mismatches = 0usize;
            let mut first: Option<String> = None;
            for (i, (row, ((lo, hi), mid))) in section
                .blended_rows
                .iter()
                .zip(dev_lo.iter().zip(dev_hi.iter()).zip(dev_mid.iter()))
                .enumerate()
            {
                let value = compose_blended(*lo, *mid, *hi);
                if value.to_bits() != row.1 {
                    mismatches = mismatches.saturating_add(1);
                    if first.is_none() {
                        first = Some(format!(
                            "index {i}: got {:08x} want {:08x}",
                            value.to_bits(),
                            row.1
                        ));
                    }
                }
            }
            device_results.push(serde_json::json!({
                "device_label": label,
                "mode": mode.name,
                "options": mode.options,
                "mismatches": mismatches,
                "total": section.blended_rows.len(),
                "first_mismatch": first,
                "elapsed_ms": started.elapsed().as_millis(),
            }));
        }
    }
    Ok(serde_json::json!({
        "section": "old_blended",
        "total": section.blended_rows.len(),
        "reference_mismatches": ref_mismatches,
        "devices": device_results,
    }))
}

/// `ocl-cert --graph <dump>`: Tier 1a graph differential vs dump samples,
/// per root per eligible device per ladder mode. Unsupported roots are
/// reported with classification reasons and never evaluated.
fn run_graph(path: &str) -> Result<ExitCode, String> {
    let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    let dumps = worldgen_ocl::graph::parse_dump(&text)?;
    let runtime = match worldgen_ocl::OclRuntime::try_load() {
        Ok(Some(runtime)) => runtime,
        Ok(None) => {
            eprintln!("worldgen-ocl: OpenCL runtime not found; GPU worldgen disabled");
            return Ok(ExitCode::SUCCESS);
        }
        Err(e) => return Err(e.to_string()),
    };
    let certificates = runtime.certificates().map_err(|e| e.to_string())?;
    let mut out_dumps = Vec::new();
    for dump in &dumps {
        out_dumps.push(run_graph_dump(dump, &runtime, &certificates)?);
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({ "dumps": out_dumps }))
            .map_err(|e| e.to_string())?
    );
    Ok(ExitCode::SUCCESS)
}

fn run_graph_dump(
    dump: &worldgen_ocl::graph::GraphDump,
    runtime: &worldgen_ocl::OclRuntime,
    certificates: &[worldgen_ocl::DeviceCertificate],
) -> Result<serde_json::Value, String> {
    use worldgen_ocl::probe::ladder_modes;
    let mut roots_out = Vec::new();
    for (root_name, root_fid) in &dump.roots {
        let reasons = dump.unsupported_reasons(*root_fid);
        if !reasons.is_empty() {
            roots_out.push(serde_json::json!({
                "root": root_name,
                "supported": false,
                "reasons": reasons,
            }));
            continue;
        }
        let samples = dump
            .samples
            .get(root_name)
            .ok_or_else(|| format!("no samples for root {root_name}"))?;
        let points: Vec<[i32; 3]> = samples.iter().map(|(pos, _)| *pos).collect();
        let mut device_results = Vec::new();
        for cert in certificates.iter().filter(|c| c.capability.eligible) {
            let label = format!("{} / {}", cert.platform_name, cert.device_name);
            for mode in ladder_modes(cert.single_fp_config) {
                let started = std::time::Instant::now();
                let got = runtime
                    .eval_graph_device(&label, &mode.options, dump, root_name, &points)
                    .map_err(|e| e.to_string())?;
                let mut mismatches = 0usize;
                let mut first: Option<String> = None;
                for (i, (value, row)) in got.iter().zip(samples.iter()).enumerate() {
                    if value.to_bits() != row.1 {
                        mismatches = mismatches.saturating_add(1);
                        if first.is_none() {
                            first = Some(format!(
                                "index {i}: got {:08x} want {:08x}",
                                value.to_bits(),
                                row.1
                            ));
                        }
                    }
                }
                device_results.push(serde_json::json!({
                    "device_label": label,
                    "mode": mode.name,
                    "options": mode.options,
                    "mismatches": mismatches,
                    "total": samples.len(),
                    "first_mismatch": first,
                    "elapsed_ms": started.elapsed().as_millis(),
                }));
            }
        }
        roots_out.push(serde_json::json!({
            "root": root_name,
            "supported": true,
            "reasons": [],
            "devices": device_results,
        }));
    }
    Ok(serde_json::json!({
        "seed": dump.seed,
        "settings": dump.settings,
        "legacy": dump.legacy,
        "roots": roots_out,
    }))
}

/// `ocl-cert --graph1b <dump>`: Tier 1b segmented evaluation of the
/// overworld `final_density` block volume (chunk 0,0 from the dump) vs the
/// production bulk oracle, with production-fallback world fields.
#[expect(
    clippy::too_many_lines,
    reason = "single diagnostic pass: load, evaluate, compare, report"
)]
fn run_graph1b(path: &str) -> Result<ExitCode, String> {
    use worldgen_ocl::graph::VolumeSpec;
    use worldgen_ocl::probe::ladder_modes;
    let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    let dumps = worldgen_ocl::graph::parse_dump(&text)?;
    let dump = dumps
        .iter()
        .find(|d| d.settings == "minecraft:overworld")
        .ok_or_else(|| "no overworld dump section".to_string())?;
    if let Ok(spec) = std::env::var("WGOCL_POINT") {
        let fid: usize = std::env::var("WGOCL_FID")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(268);
        let coords: Vec<i32> = spec.split(',').filter_map(|s| s.parse().ok()).collect();
        let [cx, cy, cz]: [i32; 3] = coords
            .as_slice()
            .try_into()
            .map_err(|_| "WGOCL_POINT needs x,y,z".to_string())?;
        let volume = VolumeSpec {
            sizes: [1, 1, 1],
            minimum: [cx, cy, cz],
            steps: [1, 1, 1],
        };
        let runtime = worldgen_ocl::OclRuntime::try_load()
            .map_err(|e| e.to_string())?
            .ok_or_else(|| "no OpenCL runtime".to_string())?;
        let certificates = runtime.certificates().map_err(|e| e.to_string())?;
        let cert = certificates
            .iter()
            .find(|c| c.capability.eligible)
            .ok_or_else(|| "no eligible device".to_string())?;
        let label = format!("{} / {}", cert.platform_name, cert.device_name);
        let mode = worldgen_ocl::probe::ladder_modes(cert.single_fp_config)
            .into_iter()
            .next()
            .ok_or_else(|| "no ladder modes".to_string())?;
        let world_field = |kind: &str, vol: &VolumeSpec| -> Vec<f32> {
            vec![if kind == "BlendAlpha" { 1.0 } else { 0.0 }; vol.size()]
        };
        let got = runtime.eval_graph_segmented_device(
            &label,
            &mode.options,
            dump,
            &format!("fid:{fid}"),
            &volume,
            &world_field,
        );
        match got {
            Ok(values) => {
                println!(
                    "fid {fid} point {spec}: {:08x}",
                    values.first().map_or(0, |v| v.to_bits())
                );
                return Ok(ExitCode::SUCCESS);
            }
            Err(e) => return Err(e.to_string()),
        }
    }
    let use_lat = std::env::var_os("WGOCL_LAT").is_some_and(|v| v == "1");
    // Collect (label, volume spec, expected) targets: every dumped chunk volume.
    let mut targets: Vec<(String, VolumeSpec, Vec<u32>)> = Vec::new();
    if use_lat {
        let expected = dump
            .volumes
            .get("minecraft:overworld:final_density_lat")
            .ok_or_else(|| "no final_density_lat volume in dump".to_string())?;
        targets.push((
            "lat".to_string(),
            VolumeSpec {
                sizes: [5, 49, 5],
                minimum: [0, -64, 0],
                steps: [4, 8, 4],
            },
            expected.clone(),
        ));
    } else {
        for (key, expected) in &dump.volumes {
            let coord_part = if key.as_str() == "minecraft:overworld:final_density" {
                "0,0"
            } else if let Some(rest) = key.strip_prefix("minecraft:overworld:final_density:") {
                rest
            } else {
                continue;
            };
            let mut coords = coord_part.split(',');
            let cx: i32 = coords.next().and_then(|s| s.parse().ok()).unwrap_or(0);
            let cz: i32 = coords.next().and_then(|s| s.parse().ok()).unwrap_or(0);
            targets.push((
                key.clone(),
                VolumeSpec {
                    sizes: [16, 384, 16],
                    minimum: [cx.wrapping_mul(16), -64, cz.wrapping_mul(16)],
                    steps: [1, 1, 1],
                },
                expected.clone(),
            ));
        }
        targets.sort_by(|a, b| a.0.cmp(&b.0));
    }
    let runtime = match worldgen_ocl::OclRuntime::try_load() {
        Ok(Some(runtime)) => runtime,
        Ok(None) => {
            eprintln!("worldgen-ocl: OpenCL runtime not found; GPU worldgen disabled");
            return Ok(ExitCode::SUCCESS);
        }
        Err(e) => return Err(e.to_string()),
    };
    let certificates = runtime.certificates().map_err(|e| e.to_string())?;
    let world_field = |kind: &str, vol: &VolumeSpec| -> Vec<f32> {
        // Production ContextBoundSampler fallbacks (dump context is default).
        let value = match kind {
            "BlendAlpha" => 1.0f32,
            _ => 0.0f32,
        };
        vec![value; vol.size()]
    };
    let mut results = Vec::new();
    for (target_key, volume, expected) in &targets {
        if expected.len() != volume.size() {
            return Err(format!(
                "volume size mismatch for {target_key}: dump {} vs spec {}",
                expected.len(),
                volume.size()
            ));
        }
        for cert in certificates.iter().filter(|c| c.capability.eligible) {
            let label = format!("{} / {}", cert.platform_name, cert.device_name);
            for mode in ladder_modes(cert.single_fp_config) {
                let started = std::time::Instant::now();
                let got = runtime
                    .eval_graph_segmented_device(
                        &label,
                        &mode.options,
                        dump,
                        "router.final_density",
                        volume,
                        &world_field,
                    )
                    .map_err(|e| e.to_string())?;
                let positions = volume.positions();
                let mut mismatches = 0usize;
                let mut lattice_mismatches = 0usize;
                let mut lattice_total = 0usize;
                let mut lattice_first: Option<String> = None;
                let mut first: Option<String> = None;
                for (i, (value, want)) in got.iter().zip(expected.iter()).enumerate() {
                    let pos = positions.get(i).copied().unwrap_or([0, 0, 0]);
                    let on_lattice = pos[0].rem_euclid(4) == 0
                        && pos[1].rem_euclid(8) == 0
                        && pos[2].rem_euclid(4) == 0;
                    if on_lattice {
                        lattice_total = lattice_total.saturating_add(1);
                    }
                    if value.to_bits() != *want {
                        mismatches = mismatches.saturating_add(1);
                        if on_lattice {
                            lattice_mismatches = lattice_mismatches.saturating_add(1);
                            if lattice_first.is_none() {
                                lattice_first = Some(format!(
                                    "lattice index {i} ({pos:?}): got {:08x} want {want:08x}",
                                    value.to_bits()
                                ));
                            }
                        }
                        if first.is_none() {
                            first = Some(format!(
                                "index {i}: got {:08x} want {want:08x}",
                                value.to_bits()
                            ));
                        }
                    }
                }
                results.push(serde_json::json!({
                    "target": target_key,
                    "device_label": label,
                    "mode": mode.name,
                    "options": mode.options,
                    "mismatches": mismatches,
                    "total": expected.len(),
                    "lattice_mismatches": lattice_mismatches,
                    "lattice_total": lattice_total,
                    "lattice_first_mismatch": lattice_first,
                    "first_mismatch": first,
                    "elapsed_ms": started.elapsed().as_millis(),
                }));
            }
        }
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({ "results": results }))
            .map_err(|e| e.to_string())?
    );
    Ok(ExitCode::SUCCESS)
}

#[expect(
    clippy::as_conversions,
    clippy::cast_precision_loss,
    reason = "domain generation only; indices are small by construction"
)]
fn idx_f64(index: usize) -> f64 {
    index as f64
}

#[expect(
    clippy::as_conversions,
    clippy::cast_precision_loss,
    reason = "diagnostic timing print only"
)]
fn ns_per_chunk(ns: u128, rounds: usize) -> f64 {
    ns as f64 / 1_000_000.0 / idx_f64(rounds)
}

fn rss_kb() -> u64 {
    let Ok(text) = std::fs::read_to_string("/proc/self/status") else {
        return 0;
    };
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            return rest
                .split_whitespace()
                .next()
                .and_then(|n| n.parse().ok())
                .unwrap_or(0);
        }
    }
    0
}

/// `ocl-cert --soak <seconds>`: continuous leaf-eval stream on the first
/// eligible device; spot-checks against the CPU reference every batch and
/// prints RSS growth (G3 soak evidence).
fn run_soak(seconds: u64) -> Result<ExitCode, String> {
    use worldgen_ocl::leaves::{eval_reference, reduce_point, OctaveParams};
    use worldgen_ocl::probe::ladder_modes;
    let runtime = match worldgen_ocl::OclRuntime::try_load() {
        Ok(Some(runtime)) => runtime,
        Ok(None) => {
            eprintln!("worldgen-ocl: OpenCL runtime not found; GPU worldgen disabled");
            return Ok(ExitCode::SUCCESS);
        }
        Err(e) => return Err(e.to_string()),
    };
    let certificates = runtime.certificates().map_err(|e| e.to_string())?;
    let wanted = std::env::var("WGOCL_DEVICE_SUBSTR").unwrap_or_default();
    let cert = certificates
        .iter()
        .find(|c| {
            c.capability.eligible
                && (wanted.is_empty()
                    || format!("{} / {}", c.platform_name, c.device_name).contains(&wanted))
        })
        .ok_or_else(|| "no eligible device".to_string())?;
    let label = format!("{} / {}", cert.platform_name, cert.device_name);
    let options = ladder_modes(cert.single_fp_config)
        .first()
        .map(|m| m.options.clone())
        .unwrap_or_default();
    let config = worldgen_ocl::ProviderConfig {
        device_label: label.clone(),
        options,
        timeout: std::time::Duration::from_secs(30),
        ..worldgen_ocl::ProviderConfig::default()
    };
    let provider = runtime.into_provider(config).map_err(|e| e.to_string())?;
    let mut perm = [0u8; 256];
    for (i, slot) in perm.iter_mut().enumerate() {
        *slot = u8::try_from(i).unwrap_or(0);
    }
    let octaves = vec![OctaveParams {
        offsets: [10.5, -3.25, 100.125],
        perm,
        freq: 1.0,
        amp: 1.0,
        smear: None,
    }];
    let points: Vec<[f64; 3]> = (0..4096usize)
        .map(|i| {
            let f = idx_f64(i);
            [f * 1.7 - 300.0, idx_f64(i % 384) - 64.0, -f * 0.3]
        })
        .collect();
    let reduced: Vec<_> = points
        .iter()
        .flat_map(|raw| {
            octaves
                .iter()
                .map(move |oct| reduce_point(*raw, 1.0, 1.0, oct))
        })
        .collect();
    let reference = eval_reference(&reduced, &octaves).map_err(|e| e.to_string())?;
    let started = std::time::Instant::now();
    let deadline = started
        .checked_add(std::time::Duration::from_secs(seconds))
        .unwrap_or(started);
    let rss0 = rss_kb();
    let mut batches = 0u64;
    let mut mismatches = 0usize;
    let mut rss_max = rss0;
    let mut last_print = std::time::Instant::now();
    while std::time::Instant::now() < deadline {
        let got = provider
            .try_eval_leaves(&points, 1.0, 1.0, &octaves)
            .map_err(|e| e.to_string())?;
        for (g, w) in got.iter().zip(reference.iter()) {
            if g.to_bits() != w.to_bits() {
                mismatches = mismatches.saturating_add(1);
            }
        }
        batches = batches.saturating_add(1);
        let rss = rss_kb();
        rss_max = rss_max.max(rss);
        if last_print.elapsed() >= std::time::Duration::from_secs(10) {
            println!(
                "soak t={}s batches={batches} rss_kb={rss} mismatches={mismatches}",
                started.elapsed().as_secs()
            );
            last_print = std::time::Instant::now();
        }
    }
    drop(provider);
    println!(
        "soak done: batches={batches} mismatches={mismatches} rss0_kb={rss0} rss_max_kb={rss_max}"
    );
    Ok(ExitCode::SUCCESS)
}

/// `ocl-cert --bench-cpuoff`: provider-present-but-disabled vs absent
/// CPU-only timing proxy (host measurement is Phase 6's; this bounds the
/// in-process overhead of holding a provider).
fn run_bench_cpuoff() -> Result<ExitCode, String> {
    use worldgen_ocl::leaves::{eval_reference, reduce_point, OctaveParams};
    let points: Vec<[f64; 3]> = (0..65_536usize)
        .map(|i| {
            let f = idx_f64(i);
            [f * 1.7 - 300.0, idx_f64(i % 384) - 64.0, -f * 0.3]
        })
        .collect();
    let mut perm = [0u8; 256];
    for (i, slot) in perm.iter_mut().enumerate() {
        *slot = u8::try_from(i).unwrap_or(0);
    }
    let octaves = vec![OctaveParams {
        offsets: [10.5, -3.25, 100.125],
        perm,
        freq: 1.0,
        amp: 1.0,
        smear: None,
    }];
    let reduced: Vec<_> = points
        .iter()
        .flat_map(|raw| {
            octaves
                .iter()
                .map(move |oct| reduce_point(*raw, 1.0, 1.0, oct))
        })
        .collect();
    let runtime = match worldgen_ocl::OclRuntime::try_load() {
        Ok(Some(runtime)) => Some(runtime),
        Ok(None) => None,
        Err(e) => return Err(e.to_string()),
    };
    let provider = match runtime {
        Some(runtime) => {
            let certs = runtime.certificates().map_err(|e| e.to_string())?;
            match certs.iter().find(|c| c.capability.eligible) {
                Some(cert) => {
                    let label = format!("{} / {}", cert.platform_name, cert.device_name);
                    let options = worldgen_ocl::probe::ladder_modes(cert.single_fp_config)
                        .first()
                        .map(|m| m.options.clone())
                        .unwrap_or_default();
                    let config = worldgen_ocl::ProviderConfig {
                        device_label: label,
                        options,
                        ..worldgen_ocl::ProviderConfig::default()
                    };
                    let provider = runtime.into_provider(config).map_err(|e| e.to_string())?;
                    assert!(!provider.set_enabled(false));
                    Some(provider)
                }
                None => None,
            }
        }
        None => None,
    };
    let mut with_provider: Vec<u128> = Vec::new();
    let mut without: Vec<u128> = Vec::new();
    for _ in 0..15 {
        let t = std::time::Instant::now();
        let _ = eval_reference(&reduced, &octaves).map_err(|e| e.to_string())?;
        without.push(t.elapsed().as_micros());
        let _ = &provider;
        let t = std::time::Instant::now();
        let _ = eval_reference(&reduced, &octaves).map_err(|e| e.to_string())?;
        with_provider.push(t.elapsed().as_micros());
    }
    if let Some(provider) = provider {
        drop(provider);
    }
    let median = |values: &[u128]| -> u128 {
        let mut sorted = values.to_vec();
        sorted.sort_unstable();
        sorted.get(sorted.len() / 2).copied().unwrap_or(0)
    };
    println!(
        "cpuoff proxy: without_provider_median_us={} with_disabled_provider_median_us={}",
        median(&without),
        median(&with_provider)
    );
    Ok(ExitCode::SUCCESS)
}

/// `ocl-cert --segbench`: steady-state segmented `final_density` timing:
/// total vs host fill-mirror vs kernel enqueue+finish (dispatcher counters).
fn run_segbench() -> Result<ExitCode, String> {
    use worldgen_ocl::graph::VolumeSpec;
    use worldgen_ocl::probe::ladder_modes;
    let dump_path = "../docs/opencl-worldgen/data/graph-dump-seed0.txt";
    let text = std::fs::read_to_string(dump_path).map_err(|e| e.to_string())?;
    let dumps = worldgen_ocl::graph::parse_dump(&text)?;
    let dump = dumps
        .iter()
        .find(|d| d.settings == "minecraft:overworld")
        .ok_or_else(|| "no overworld dump".to_string())?;
    let runtime = match worldgen_ocl::OclRuntime::try_load() {
        Ok(Some(runtime)) => runtime,
        Ok(None) => {
            eprintln!("worldgen-ocl: OpenCL runtime not found; GPU worldgen disabled");
            return Ok(ExitCode::SUCCESS);
        }
        Err(e) => return Err(e.to_string()),
    };
    let certificates = runtime.certificates().map_err(|e| e.to_string())?;
    let cert = certificates
        .iter()
        .find(|c| c.capability.eligible)
        .ok_or_else(|| "no eligible device".to_string())?;
    let label = format!("{} / {}", cert.platform_name, cert.device_name);
    let options = ladder_modes(cert.single_fp_config)
        .first()
        .map(|m| m.options.clone())
        .unwrap_or_default();
    let window_ms: u64 = std::env::var("WGOCL_WINDOW_MS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2);
    let config = worldgen_ocl::ProviderConfig {
        device_label: label.clone(),
        options,
        timeout: std::time::Duration::from_secs(60),
        max_wait: std::time::Duration::from_secs(60),
        mode: worldgen_ocl::ProviderMode::Force,
        window: std::time::Duration::from_millis(window_ms),
        ..worldgen_ocl::ProviderConfig::default()
    };
    let provider = runtime.into_provider(config).map_err(|e| e.to_string())?;
    let root = dump
        .roots
        .iter()
        .find(|(name, _)| name == "router.final_density")
        .map(|(_, id)| *id)
        .ok_or_else(|| "final_density root missing".to_string())?;
    let volume = VolumeSpec {
        sizes: [16, 384, 16],
        minimum: [0, -64, 0],
        steps: [1, 1, 1],
    };
    let world_field: worldgen_ocl::graph::WorldFieldFn = std::sync::Arc::new(|kind, vol| {
        vec![if kind == "BlendAlpha" { 1.0 } else { 0.0 }; vol.size()]
    });
    let dump_arc = std::sync::Arc::new(dump.clone());
    for _ in 0..3 {
        let _ = provider
            .try_eval_segmented(
                std::sync::Arc::clone(&dump_arc),
                root,
                &volume,
                std::sync::Arc::clone(&world_field),
            )
            .map_err(|e| e.to_string())?;
    }
    let (fill0, kernel0) = provider.timing_stats();
    let started = std::time::Instant::now();
    let rounds = 20usize;
    for _ in 0..rounds {
        let _ = provider
            .try_eval_segmented(
                std::sync::Arc::clone(&dump_arc),
                root,
                &volume,
                std::sync::Arc::clone(&world_field),
            )
            .map_err(|e| e.to_string())?;
    }
    let total_ns = started.elapsed().as_nanos();
    let (fill1, kernel1) = provider.timing_stats();
    drop(provider);
    let fill_ns = u128::from(fill1.saturating_sub(fill0));
    let kernel_ns = u128::from(kernel1.saturating_sub(kernel0));
    let other_ns = total_ns.saturating_sub(fill_ns).saturating_sub(kernel_ns);
    println!(
        "segbench {label}: total_ms_per_chunk={:.3} fill_ms_per_chunk={:.3} kernel_ms_per_chunk={:.3} other_ms_per_chunk={:.3}",
        ns_per_chunk(total_ns, rounds),
        ns_per_chunk(fill_ns, rounds),
        ns_per_chunk(kernel_ns, rounds),
        ns_per_chunk(other_ns, rounds),
    );
    Ok(ExitCode::SUCCESS)
}

/// `ocl-cert --segbench-batch`: kernel batching curve. Measures provider
/// leaves eval for one request of N*1225 points (single launch path) vs
/// N sequential requests of 1225 points, steady-state (programs cached).
fn run_segbench_batch() -> Result<ExitCode, String> {
    use worldgen_ocl::leaves::OctaveParams;
    use worldgen_ocl::probe::ladder_modes;
    let runtime = match worldgen_ocl::OclRuntime::try_load() {
        Ok(Some(runtime)) => runtime,
        Ok(None) => {
            eprintln!("worldgen-ocl: OpenCL runtime not found; GPU worldgen disabled");
            return Ok(ExitCode::SUCCESS);
        }
        Err(e) => return Err(e.to_string()),
    };
    let certificates = runtime.certificates().map_err(|e| e.to_string())?;
    let cert = certificates
        .iter()
        .find(|c| c.capability.eligible)
        .ok_or_else(|| "no eligible device".to_string())?;
    let label = format!("{} / {}", cert.platform_name, cert.device_name);
    let options = ladder_modes(cert.single_fp_config)
        .first()
        .map(|m| m.options.clone())
        .unwrap_or_default();
    let config = worldgen_ocl::ProviderConfig {
        device_label: label.clone(),
        options,
        timeout: std::time::Duration::from_secs(60),
        max_wait: std::time::Duration::from_secs(60),
        mode: worldgen_ocl::ProviderMode::Force,
        ..worldgen_ocl::ProviderConfig::default()
    };
    let provider = runtime.into_provider(config).map_err(|e| e.to_string())?;
    let mut perm = [0u8; 256];
    for (i, slot) in perm.iter_mut().enumerate() {
        *slot = u8::try_from(i).unwrap_or(0);
    }
    let octaves = vec![OctaveParams {
        offsets: [10.5, -3.25, 100.125],
        perm,
        freq: 1.0,
        amp: 1.0,
        smear: None,
    }];
    let make_points = |count: usize| -> Vec<[f64; 3]> {
        (0..count)
            .map(|i| {
                let f = idx_f64(i);
                [f * 1.7 - 300.0, idx_f64(i % 384) - 64.0, -f * 0.3]
            })
            .collect()
    };
    let _ = provider
        .try_eval_leaves(&make_points(1225), 1.0, 1.0, &octaves)
        .map_err(|e| e.to_string())?;
    for n_chunks in [1usize, 4, 16, 64, 256] {
        let per_chunk = 1225usize;
        let big = make_points(
            n_chunks
                .checked_mul(per_chunk)
                .ok_or_else(|| "batch size overflow".to_string())?,
        );
        let started = std::time::Instant::now();
        let reps = 5usize;
        for _ in 0..reps {
            let _ = provider
                .try_eval_leaves(&big, 1.0, 1.0, &octaves)
                .map_err(|e| e.to_string())?;
        }
        let batched_ms = started.elapsed().as_secs_f64() * 1000.0
            / idx_f64(reps.checked_mul(n_chunks).unwrap_or(0));
        let small = make_points(per_chunk);
        let started = std::time::Instant::now();
        for _ in 0..reps {
            for _ in 0..n_chunks {
                let _ = provider
                    .try_eval_leaves(&small, 1.0, 1.0, &octaves)
                    .map_err(|e| e.to_string())?;
            }
        }
        let sequential_ms = started.elapsed().as_secs_f64() * 1000.0
            / idx_f64(reps.checked_mul(n_chunks).unwrap_or(0));
        println!(
            "segbench-batch {label} N={n_chunks} batched_ms_per_chunk={batched_ms:.3} sequential_ms_per_chunk={sequential_ms:.3}"
        );
    }
    drop(provider);
    Ok(ExitCode::SUCCESS)
}

/// `ocl-cert --segbench-batch-seg`: concurrent segmented submissions vs
/// sequential, measuring dispatcher batching effect (Phase 11.3 check).
#[expect(
    clippy::too_many_lines,
    reason = "single diagnostic pass: setup, warmup, timed loops, report"
)]
fn run_segbench_batch_seg() -> Result<ExitCode, String> {
    use worldgen_ocl::graph::VolumeSpec;
    use worldgen_ocl::probe::ladder_modes;
    let text = std::fs::read_to_string("../docs/opencl-worldgen/data/graph-dump-seed0.txt")
        .map_err(|e| e.to_string())?;
    let dumps = worldgen_ocl::graph::parse_dump(&text)?;
    let dump = dumps
        .iter()
        .find(|d| d.settings == "minecraft:overworld")
        .ok_or_else(|| "no overworld dump".to_string())?
        .clone();
    let runtime = match worldgen_ocl::OclRuntime::try_load() {
        Ok(Some(runtime)) => runtime,
        Ok(None) => {
            eprintln!("worldgen-ocl: OpenCL runtime not found; GPU worldgen disabled");
            return Ok(ExitCode::SUCCESS);
        }
        Err(e) => return Err(e.to_string()),
    };
    let certificates = runtime.certificates().map_err(|e| e.to_string())?;
    let cert = certificates
        .iter()
        .find(|c| c.capability.eligible)
        .ok_or_else(|| "no eligible device".to_string())?;
    let label = format!("{} / {}", cert.platform_name, cert.device_name);
    let options = ladder_modes(cert.single_fp_config)
        .first()
        .map(|m| m.options.clone())
        .unwrap_or_default();
    let config = worldgen_ocl::ProviderConfig {
        device_label: label.clone(),
        options,
        timeout: std::time::Duration::from_secs(60),
        max_wait: std::time::Duration::from_secs(60),
        mode: worldgen_ocl::ProviderMode::Force,
        ..worldgen_ocl::ProviderConfig::default()
    };
    let provider = std::sync::Arc::new(runtime.into_provider(config).map_err(|e| e.to_string())?);
    let root = dump
        .roots
        .iter()
        .find(|(name, _)| name == "router.final_density")
        .map(|(_, id)| *id)
        .ok_or_else(|| "final_density root missing".to_string())?;
    let volume = VolumeSpec {
        sizes: [16, 384, 16],
        minimum: [0, -64, 0],
        steps: [1, 1, 1],
    };
    let world_field: worldgen_ocl::graph::WorldFieldFn = std::sync::Arc::new(|kind, vol| {
        vec![if kind == "BlendAlpha" { 1.0 } else { 0.0 }; vol.size()]
    });
    let dump_arc = std::sync::Arc::new(dump);
    // Warmup.
    let _ = provider
        .try_eval_segmented(
            std::sync::Arc::clone(&dump_arc),
            root,
            &volume,
            std::sync::Arc::clone(&world_field),
        )
        .map_err(|e| e.to_string())?;
    for workers in [1usize, 4, 12] {
        for mode in ["sequential", "concurrent"] {
            let started = std::time::Instant::now();
            let rounds = 120usize;
            if mode == "sequential" {
                for _ in 0..rounds {
                    let _ = provider
                        .try_eval_segmented(
                            std::sync::Arc::clone(&dump_arc),
                            root,
                            &volume,
                            std::sync::Arc::clone(&world_field),
                        )
                        .map_err(|e| e.to_string())?;
                }
            } else {
                std::thread::scope(|scope| {
                    for _ in 0..workers {
                        let provider = std::sync::Arc::clone(&provider);
                        let dump_arc = std::sync::Arc::clone(&dump_arc);
                        let world_field = std::sync::Arc::clone(&world_field);
                        scope.spawn(move || {
                            let per_worker = rounds.checked_div(workers).unwrap_or(0).max(1);
                            for _ in 0..per_worker {
                                drop(provider.try_eval_segmented(
                                    std::sync::Arc::clone(&dump_arc),
                                    root,
                                    &volume,
                                    std::sync::Arc::clone(&world_field),
                                ));
                            }
                        });
                    }
                });
            }
            let elapsed = started.elapsed().as_secs_f64() * 1000.0;
            let chunks = if mode == "sequential" {
                rounds
            } else {
                workers
                    .checked_mul(rounds.checked_div(workers).unwrap_or(0).max(1))
                    .unwrap_or(0)
            };
            let (fill, kernel) = provider.timing_stats();
            println!(
                "segbench-batch-seg {label} workers={workers} mode={mode} chunks={chunks} ms_per_chunk={:.3} fill_total_ms={:.1} kernel_total_ms={:.1}",
                elapsed / idx_f64(chunks),
                ns_per_chunk(u128::from(fill), 1),
                ns_per_chunk(u128::from(kernel), 1),
            );
        }
    }
    let stats = provider.stats_extended();
    println!("provider stats: {stats:?}");
    drop(provider);
    Ok(ExitCode::SUCCESS)
}

/// `ocl-cert --classbench`: time `segmented_unsupported_reasons` (adapter pre-check cost).
fn run_classbench() -> Result<ExitCode, String> {
    let text = std::fs::read_to_string("../docs/opencl-worldgen/data/graph-dump-seed0.txt")
        .map_err(|e| e.to_string())?;
    let dumps = worldgen_ocl::graph::parse_dump(&text)?;
    let dump = dumps
        .iter()
        .find(|d| d.settings == "minecraft:overworld")
        .ok_or_else(|| "no overworld dump".to_string())?;
    let root = dump
        .roots
        .iter()
        .find(|(name, _)| name == "router.final_density")
        .map(|(_, id)| *id)
        .ok_or_else(|| "final_density root missing".to_string())?;
    let reps = 2000usize;
    let started = std::time::Instant::now();
    let mut total_reasons = 0usize;
    for _ in 0..reps {
        total_reasons = total_reasons
            .saturating_add(worldgen_ocl::graph::segmented_unsupported_reasons(dump, root).len());
    }
    let ms = started.elapsed().as_secs_f64() * 1000.0;
    println!(
        "classbench: {reps} calls in {ms:.1}ms = {:.3}ms/call reasons={total_reasons}",
        ms / idx_f64(reps)
    );
    Ok(ExitCode::SUCCESS)
}

/// `ocl-cert --hybridbench`: replicate the bench worker pattern directly
/// against the Provider (async prefetch + collect, CPU spin between
/// chunks) to isolate dispatcher-pattern costs from adapter overheads.
/// Env: `HB_THREADS`, `HB_CPUMS_GPU`, `HB_CPUMS_CPU`, `HB_FRACTION`, `HB_LOOKAHEAD`, `HB_CHUNKS`.
#[expect(
    clippy::too_many_lines,
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "diagnostic bench: index arithmetic bounded by HB_CHUNKS, fraction clamped by construction"
)]
fn run_hybridbench() -> Result<ExitCode, String> {
    use worldgen_ocl::graph::VolumeSpec;
    use worldgen_ocl::probe::ladder_modes;
    let env_usize = |name: &str, default: usize| -> usize {
        std::env::var(name)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(default)
    };
    let env_f64 = |name: &str, default: f64| -> f64 {
        std::env::var(name)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(default)
    };
    let threads = env_usize("HB_THREADS", 12);
    let gpu_spin_ms = env_f64("HB_CPUMS_GPU", 4.23);
    let plain_spin_ms = env_f64("HB_CPUMS_CPU", 7.62);
    let fraction = env_f64("HB_FRACTION", 0.5);
    let lookahead = env_usize("HB_LOOKAHEAD", 4);
    let chunks = env_usize("HB_CHUNKS", 480);
    let text = std::fs::read_to_string("../docs/opencl-worldgen/data/graph-dump-seed0.txt")
        .map_err(|e| e.to_string())?;
    let dumps = worldgen_ocl::graph::parse_dump(&text)?;
    let dump = dumps
        .iter()
        .find(|d| d.settings == "minecraft:overworld")
        .ok_or_else(|| "no overworld dump".to_string())?
        .clone();
    let runtime = match worldgen_ocl::OclRuntime::try_load() {
        Ok(Some(runtime)) => runtime,
        Ok(None) => return Ok(ExitCode::SUCCESS),
        Err(e) => return Err(e.to_string()),
    };
    let certificates = runtime.certificates().map_err(|e| e.to_string())?;
    let cert = certificates
        .iter()
        .find(|c| c.capability.eligible)
        .ok_or_else(|| "no eligible device".to_string())?;
    let label = format!("{} / {}", cert.platform_name, cert.device_name);
    let options = ladder_modes(cert.single_fp_config)
        .first()
        .map(|m| m.options.clone())
        .unwrap_or_default();
    let config = worldgen_ocl::ProviderConfig {
        device_label: label.clone(),
        options,
        timeout: std::time::Duration::from_secs(60),
        max_wait: std::time::Duration::from_secs(60),
        mode: worldgen_ocl::ProviderMode::Force,
        ..worldgen_ocl::ProviderConfig::default()
    };
    let provider = std::sync::Arc::new(runtime.into_provider(config).map_err(|e| e.to_string())?);
    let root = dump
        .roots
        .iter()
        .find(|(name, _)| name == "router.final_density")
        .map(|(_, id)| *id)
        .ok_or_else(|| "final_density root missing".to_string())?;
    let dump_arc = std::sync::Arc::new(dump);
    let world_field: worldgen_ocl::graph::WorldFieldFn = std::sync::Arc::new(|kind, vol| {
        vec![if kind == "BlendAlpha" { 1.0 } else { 0.0 }; vol.size()]
    });
    let volume_of = |index: usize| -> VolumeSpec {
        let x = i32::try_from(index % 64).unwrap_or(0).saturating_sub(32);
        let z = i32::try_from(index / 64).unwrap_or(0).saturating_sub(8);
        VolumeSpec {
            sizes: [16, 384, 16],
            minimum: [x.saturating_mul(16), -64, z.saturating_mul(16)],
            steps: [1, 1, 1],
        }
    };
    let gpu_threshold = (fraction.clamp(0.0, 1.0) * 1000.0) as usize;
    let routes_gpu = |index: usize| -> bool { (index.wrapping_mul(37) % 1000) < gpu_threshold };
    let spin = |ms: f64| {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs_f64(ms / 1000.0);
        while std::time::Instant::now() < deadline {
            std::hint::spin_loop();
        }
    };
    // Warmup one submit+collect.
    {
        let ticket = provider
            .try_submit_segmented_async(
                std::sync::Arc::clone(&dump_arc),
                root,
                &volume_of(0),
                std::sync::Arc::clone(&world_field),
            )
            .map_err(|e| e.to_string())?;
        drop(
            provider
                .collect_segmented_async(ticket)
                .map_err(|e| e.to_string())?,
        );
    }
    let next = std::sync::atomic::AtomicUsize::new(0);
    let collect_ns = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
    let collect_calls = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
    let tickets: std::sync::Arc<
        std::sync::Mutex<std::collections::HashMap<usize, worldgen_ocl::SegmentedTicket>>,
    > = std::sync::Arc::new(std::sync::Mutex::new(std::collections::HashMap::new()));
    let started = std::time::Instant::now();
    std::thread::scope(|scope| {
        for _ in 0..threads {
            let provider = std::sync::Arc::clone(&provider);
            let dump_arc = std::sync::Arc::clone(&dump_arc);
            let world_field = std::sync::Arc::clone(&world_field);
            let tickets = std::sync::Arc::clone(&tickets);
            let collect_ns = std::sync::Arc::clone(&collect_ns);
            let collect_calls = std::sync::Arc::clone(&collect_calls);
            let next = &next;
            scope.spawn(move || loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if i >= chunks {
                    return;
                }
                for ahead in 1..=lookahead {
                    let j = i + ahead;
                    if j < chunks && routes_gpu(j) {
                        let mut map = match tickets.lock() {
                            Ok(guard) => guard,
                            Err(poisoned) => poisoned.into_inner(),
                        };
                        if let std::collections::hash_map::Entry::Vacant(slot) = map.entry(j) {
                            if let Ok(ticket) = provider.try_submit_segmented_async(
                                std::sync::Arc::clone(&dump_arc),
                                root,
                                &volume_of(j),
                                std::sync::Arc::clone(&world_field),
                            ) {
                                slot.insert(ticket);
                            }
                        }
                    }
                }
                if routes_gpu(i) {
                    let ticket = match tickets.lock() {
                        Ok(mut guard) => guard.remove(&i),
                        Err(poisoned) => poisoned.into_inner().remove(&i),
                    };
                    match ticket {
                        Some(ticket) => {
                            let t0 = std::time::Instant::now();
                            drop(provider.collect_segmented_async(ticket));
                            collect_ns.fetch_add(
                                u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
                                std::sync::atomic::Ordering::Relaxed,
                            );
                            collect_calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                        None => {
                            drop(provider.try_eval_segmented(
                                std::sync::Arc::clone(&dump_arc),
                                root,
                                &volume_of(i),
                                std::sync::Arc::clone(&world_field),
                            ));
                        }
                    }
                    spin(gpu_spin_ms);
                } else {
                    spin(plain_spin_ms);
                }
            });
        }
    });
    let elapsed = started.elapsed().as_secs_f64();
    let stats = provider.stats_extended();
    let calls = collect_calls.load(std::sync::atomic::Ordering::Relaxed);
    let collect_avg_ms = if calls > 0 {
        idx_f64(usize::try_from(collect_ns.load(std::sync::atomic::Ordering::Relaxed)).unwrap_or(0))
            / idx_f64(usize::try_from(calls).unwrap_or(0))
            / 1_000_000.0
    } else {
        0.0
    };
    println!(
        "hybridbench {label} threads={threads} chunks={chunks} elapsed_s={elapsed:.3} chunks_s={:.1} served={} batches={} launches={} collect_avg_ms={collect_avg_ms:.3} exec_util={:.2} ewma_batch_ms={:.2} shed={}",
        idx_f64(chunks) / elapsed,
        stats.served,
        stats.batches,
        stats.launches,
        idx_f64(usize::try_from(stats.exec_ns_total).unwrap_or(0)) / (elapsed * 1_000_000_000.0),
        idx_f64(usize::try_from(stats.ewma_batch_ns).unwrap_or(0)) / 1_000_000.0,
        stats.shed_async,
    );
    drop(provider);
    Ok(ExitCode::SUCCESS)
}

/// `ocl-cert --replay-batch <graph-dump>`: Phase 14.1 batched replay
/// microbenchmark. Evaluates `final_density` for batches of N chunks
/// through the batched segmented path (one launch per kernel per
/// batch) and compares bit-exactly against per-chunk segmented
/// reference results. Reports host/wall ms per chunk, launches per
/// chunk, and transfer bytes per chunk for each N.
#[expect(
    clippy::too_many_lines,
    reason = "single diagnostic pass: setup, reference capture, timed batches, report"
)]
fn run_replay_batch(path: &str) -> Result<ExitCode, String> {
    use worldgen_ocl::graph::VolumeSpec;
    use worldgen_ocl::probe::ladder_modes;
    let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    let dumps = worldgen_ocl::graph::parse_dump(&text)?;
    let dump = dumps
        .iter()
        .find(|d| d.settings == "minecraft:overworld")
        .ok_or_else(|| "no overworld dump".to_string())?
        .clone();
    let runtime = match worldgen_ocl::OclRuntime::try_load() {
        Ok(Some(runtime)) => runtime,
        Ok(None) => {
            eprintln!("worldgen-ocl: OpenCL runtime not found; GPU worldgen disabled");
            return Ok(ExitCode::SUCCESS);
        }
        Err(e) => return Err(e.to_string()),
    };
    let certificates = runtime.certificates().map_err(|e| e.to_string())?;
    let cert = certificates
        .iter()
        .find(|c| c.capability.eligible)
        .ok_or_else(|| "no eligible device".to_string())?;
    let label = format!("{} / {}", cert.platform_name, cert.device_name);
    let options = ladder_modes(cert.single_fp_config)
        .first()
        .map(|m| m.options.clone())
        .unwrap_or_default();
    let config = worldgen_ocl::ProviderConfig {
        device_label: label.clone(),
        options,
        timeout: std::time::Duration::from_secs(300),
        max_wait: std::time::Duration::from_secs(300),
        mode: worldgen_ocl::ProviderMode::Force,
        ..worldgen_ocl::ProviderConfig::default()
    };
    let provider = runtime.into_provider(config).map_err(|e| e.to_string())?;
    let root = dump
        .roots
        .iter()
        .find(|(name, _)| name == "router.final_density")
        .map(|(_, id)| *id)
        .ok_or_else(|| "final_density root missing".to_string())?;
    let dump_arc = std::sync::Arc::new(dump);
    let world_field: worldgen_ocl::graph::WorldFieldFn = std::sync::Arc::new(|kind, vol| {
        vec![if kind == "BlendAlpha" { 1.0 } else { 0.0 }; vol.size()]
    });
    let volumes: Vec<VolumeSpec> = (0i32..256)
        .map(|i| {
            let x = (i % 16i32).saturating_mul(16);
            let z = (i / 16i32).saturating_mul(16);
            VolumeSpec {
                sizes: [16, 384, 16],
                minimum: [x, -64, z],
                steps: [1, 1, 1],
            }
        })
        .collect();
    // Reference: per-chunk segmented results for all 256 chunks.
    let reference_started = std::time::Instant::now();
    let mut reference: Vec<Vec<f32>> = Vec::with_capacity(volumes.len());
    for volume in &volumes {
        let values = provider
            .try_eval_segmented(
                std::sync::Arc::clone(&dump_arc),
                root,
                volume,
                std::sync::Arc::clone(&world_field),
            )
            .map_err(|e| e.to_string())?;
        reference.push(values);
    }
    // Zero-served guard (Phase 17 B8): a benchmark whose GPU lane
    // served nothing is vacuous and must fail loudly.
    if provider.stats_extended().served == 0 {
        return Err("zero served volumes in reference capture — measurement invalid".to_string());
    }
    let reference_ms = reference_started.elapsed().as_secs_f64() * 1000.0;
    println!(
        "replay-batch {label} reference_per_chunk_ms={:.3}",
        reference_ms / idx_f64(volumes.len())
    );
    for n in [1usize, 4, 16, 64, 128, 256] {
        let Some(batch) = volumes.get(..n) else {
            continue;
        };
        // Warmup (program builds), then timed reps.
        let _ = provider
            .try_eval_segmented_batched(
                std::sync::Arc::clone(&dump_arc),
                root,
                batch,
                std::sync::Arc::clone(&world_field),
            )
            .map_err(|e| e.to_string())?;
        let before = provider.stats_extended();
        let started = std::time::Instant::now();
        let mut mismatches = 0usize;
        let mut total_vs_ref = 0usize;
        let reps = 3usize;
        for _ in 0..reps {
            let values = provider
                .try_eval_segmented_batched(
                    std::sync::Arc::clone(&dump_arc),
                    root,
                    batch,
                    std::sync::Arc::clone(&world_field),
                )
                .map_err(|e| e.to_string())?;
            for (chunk_index, chunk_values) in values.iter().enumerate() {
                let Some(want) = reference.get(chunk_index) else {
                    continue;
                };
                total_vs_ref = total_vs_ref.saturating_add(want.len());
                if chunk_values.len() != want.len() {
                    mismatches = mismatches.saturating_add(1);
                    continue;
                }
                mismatches = mismatches.saturating_add(
                    chunk_values
                        .iter()
                        .zip(want.iter())
                        .filter(|(got, want)| got.to_bits() != want.to_bits())
                        .count(),
                );
            }
        }
        let wall_ms = started.elapsed().as_secs_f64() * 1000.0;
        let after = provider.stats_extended();
        let chunks_done = idx_f64(n.checked_mul(reps).unwrap_or(0));
        let launches = after.launches.saturating_sub(before.launches);
        let enqueue_ns = after.kernel_ns.saturating_sub(before.kernel_ns);
        let transfer_bytes = after.transfer_bytes.saturating_sub(before.transfer_bytes);
        let mut kernel_point_parts: Vec<String> = Vec::new();
        {
            let before_map: std::collections::HashMap<String, u64> = before
                .kernel_stats
                .iter()
                .map(|(name, stat)| (name.clone(), stat.points))
                .collect();
            for (name, stat) in &after.kernel_stats {
                let delta = stat
                    .points
                    .saturating_sub(before_map.get(name).copied().unwrap_or(0));
                kernel_point_parts.push(format!(
                    " {name}PtsPerChunk={:.0}",
                    idx_f64(usize::try_from(delta).unwrap_or(usize::MAX)) / chunks_done
                ));
            }
        }
        let kernel_points = kernel_point_parts.join("");
        println!(
            "replay-batch {label} N={n} wall_ms_per_chunk={:.3} host_enqueue_ms_per_chunk={:.3} launches_per_chunk={:.2} transfer_kb_per_chunk={:.1}{kernel_points} mismatches={mismatches}/{total_vs_ref}",
            wall_ms / chunks_done,
            (idx_f64(usize::try_from(enqueue_ns).unwrap_or(usize::MAX)) / 1_000_000.0) / chunks_done,
            idx_f64(usize::try_from(launches).unwrap_or(usize::MAX)) / chunks_done,
            idx_f64(usize::try_from(transfer_bytes).unwrap_or(usize::MAX)) / chunks_done / 1000.0,
        );
    }
    provider.shutdown();
    Ok(ExitCode::SUCCESS)
}
