import pathlib

BASE = pathlib.Path("$REPO/worldgen-ocl/crates/worldgen-ocl/src")

def edit(path, pairs):
    t = path.read_text()
    for old, new in pairs:
        assert old in t, f"{path.name} NOT FOUND:\n{old[:200]}"
        t = t.replace(old, new, 1)
    path.write_text(t)
    print(path.name, "ok")

# ---------- runtime.rs ----------
p = BASE / "runtime.rs"
edit(p, [
    # GuardMode enum after ProviderMode enum (before impl Default for ProviderConfig)
    ("""impl Default for ProviderConfig {""",
     """/// Governor guard behaviour (Phase 15.0.1): what happens when
/// sustained service time exceeds the CPU-cost latch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GuardMode {
    /// Never shed, never warn.
    Off,
    /// Log one line with the numbers, keep running.
    Warn,
    /// Shed the lane (existing latch; Auto re-tests periodically).
    #[default]
    Shed,
}

fn resolve_guard(mode: ProviderMode, configured: Option<GuardMode>) -> GuardMode {
    if let Ok(v) = std::env::var("WGOCL_GUARD") {
        match v.as_str() {
            "off" => return GuardMode::Off,
            "warn" => return GuardMode::Warn,
            "shed" => return GuardMode::Shed,
            _ => {}
        }
    }
    if let Some(g) = configured {
        return g;
    }
    // Defaults (Phase 15): force means force — warn only; auto sheds.
    if mode == ProviderMode::Force {
        GuardMode::Warn
    } else {
        GuardMode::Shed
    }
}

impl Default for ProviderConfig {"""),
    # config field
    ("""    /// Host production costs: effective parallel cores.
    pub host_eff_cores: f64,
}""",
     """    /// Host production costs: effective parallel cores.
    pub host_eff_cores: f64,
    /// Guard behaviour override (`None` = default by mode, env wins).
    pub guard: Option<GuardMode>,
}"""),
    ("""            host_eff_cores: 6.14,
        }""",
     """            host_eff_cores: 6.14,
            guard: None,
        }"""),
    # destructure
    ("""        host_eff_cores,
    } = config;""",
     """        host_eff_cores,
        guard,
    } = config;"""),
    # thread-start derived knobs (insert before user_enabled creation)
    ("""    let (tx, rx) = mpsc::channel::<Request>();""",
     """    // Env experiment knobs (Phase 15.0.2): one binary, whole matrices.
    let batch_max_points = std::env::var("WGOCL_BATCH_MAX_POINTS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(batch_max_points);
    let window = std::env::var("WGOCL_BATCH_WINDOW_MS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .map_or(window, Duration::from_millis);
    let dispatch_spin: u32 = std::env::var("WGOCL_DISPATCH_SPIN")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let guard_retest_secs: u64 = std::env::var("WGOCL_GUARD_RETEST_SECS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(180);
    let guard_mode = resolve_guard(mode, guard);
    let (tx, rx) = mpsc::channel::<Request>();"""),
    # state vars in dispatcher
    ("""            let mut guard_tripped = false;
            let mut guard_over_checks = 0u32;""",
     """            let mut guard_tripped = false;
            let mut guard_over_checks = 0u32;
            let mut guard_warned = false;
            let mut auto_disabled_at: Option<Instant> = None;"""),
    # spin removal
    ("""                    // Brief spin before blocking (bounded, once per loop).
                    let mut spun = rx.try_recv();
                    let mut spins = 0u32;
                    while spun.is_err() && spins < 2000 {
                        std::hint::spin_loop();
                        spins = spins.saturating_add(1);
                        spun = rx.try_recv();
                    }""",
     """                    // Brief spin before blocking, only when an
                    // experiment asks for it (WGOCL_DISPATCH_SPIN,
                    // default 0 = block immediately; Phase 15 H1).
                    let mut spun = rx.try_recv();
                    let mut spins = 0u32;
                    while spun.is_err() && spins < dispatch_spin {
                        std::hint::spin_loop();
                        spins = spins.saturating_add(1);
                        spun = rx.try_recv();
                    }"""),
    # auto retest at loop top: insert after poll_awaiting_reads block at loop top
    ("""                if !awaiting_reads.is_empty() {
                    fault_off = poll_awaiting_reads(""",
     """                // Auto guard re-test (Phase 15.0.1): periodically
                // re-enable a shed Auto lane for a fresh window
                // instead of requiring a restart. The latch trips
                // again within a few hundred batches if still bad.
                if mode == ProviderMode::Auto
                    && guard_mode == GuardMode::Shed
                    && auto_disabled
                    && !fault_off
                    && !user_off
                    && auto_disabled_at.is_some_and(|at| {
                        at.elapsed() >= Duration::from_secs(guard_retest_secs.max(1))
                    })
                {
                    auto_disabled = false;
                    auto_disabled_at = None;
                    guard_tripped = false;
                    guard_warned = false;
                    guard_over_checks = 0;
                    thread_enabled.store(true, Ordering::SeqCst);
                    eprintln!(
                        "[wgoCL] governor guard re-test: Auto lane re-enabled for a fresh window (WGOCL_GUARD_RETEST_SECS={guard_retest_secs})"
                    );
                }
                if !awaiting_reads.is_empty() {
                    fault_off = poll_awaiting_reads("""),
    # calibrator disable timestamp
    ("""                            if gain < 1.08 {
                                auto_disabled = true;""",
     """                            if gain < 1.08 {
                                auto_disabled = true;
                                auto_disabled_at = Some(Instant::now());"""),
    # latch block rewrite
    ("""                if mode != ProviderMode::Off
                    && !guard_tripped
                    && thread_stats.batches.load(Ordering::SeqCst) >= 1000
                    && thread_stats.batches.load(Ordering::SeqCst) % 200 == 0
                {
                    let service_ms = f64::from(
                        u32::try_from(thread_stats.service_ewma_ns.load(Ordering::SeqCst))
                            .unwrap_or(u32::MAX),
                    ) / 1_000_000.0;
                    let latch_factor = if mode == ProviderMode::Auto { 1.0 } else { 1.5 };
                if service_ms > cpu_cost_ms * latch_factor {
                        guard_over_checks = guard_over_checks.saturating_add(1);
                        if guard_over_checks >= 3 {
                            guard_tripped = true;
                            auto_disabled = true;
                            thread_enabled.store(false, Ordering::SeqCst);
                            eprintln!(
                            "[wgoCL] governor guard tripped: service EWMA {service_ms:.2}ms > {latch_factor}x CPU cost {cpu_cost_ms}ms sustained — GPU lane shed to CPU (restart to revisit)"
                        );
                        }
                    } else {
                        guard_over_checks = 0;
                    }
                }""",
     """                if mode != ProviderMode::Off
                    && guard_mode != GuardMode::Off
                    && !guard_tripped
                    && thread_stats.batches.load(Ordering::SeqCst) >= 1000
                    && thread_stats.batches.load(Ordering::SeqCst) % 200 == 0
                {
                    let service_ms = f64::from(
                        u32::try_from(thread_stats.service_ewma_ns.load(Ordering::SeqCst))
                            .unwrap_or(u32::MAX),
                    ) / 1_000_000.0;
                    let latch_factor = if mode == ProviderMode::Auto { 1.0 } else { 1.5 };
                    if service_ms > cpu_cost_ms * latch_factor {
                        guard_over_checks = guard_over_checks.saturating_add(1);
                        if guard_over_checks >= 3 {
                            match guard_mode {
                                GuardMode::Warn => {
                                    if !guard_warned {
                                        guard_warned = true;
                                        eprintln!(
                                            "[wgoCL] governor guard (warn): service EWMA {service_ms:.2}ms > {latch_factor}x CPU cost {cpu_cost_ms}ms sustained — lane kept ON (force means force; WGOCL_GUARD=shed to shed)"
                                        );
                                    }
                                }
                                GuardMode::Shed => {
                                    guard_tripped = true;
                                    auto_disabled = true;
                                    auto_disabled_at = Some(Instant::now());
                                    thread_enabled.store(false, Ordering::SeqCst);
                                    eprintln!(
                                        "[wgoCL] governor guard tripped: service EWMA {service_ms:.2}ms > {latch_factor}x CPU cost {cpu_cost_ms}ms sustained — GPU lane shed to CPU (auto re-tests periodically; restart to revisit now)"
                                    );
                                }
                                GuardMode::Off => {}
                            }
                        }
                    } else {
                        guard_over_checks = 0;
                        guard_warned = false;
                    }
                }"""),
])

# ---------- exec.rs ----------
p = BASE / "exec.rs"
edit(p, [
    ("""    /// Fault-injection: panic on next segmented/leaves entry.
    pub fault_panic: bool,""",
     """    /// Fault-injection: panic on next segmented/leaves entry.
    pub fault_panic: bool,
    /// Host fill instead of device fill (`WGOCL_FILL_MODE=host`).
    pub fill_host: bool,"""),
])
t = p.read_text()
n = t.count("fault_panic: false,")
assert n == 2, n
t = t.replace("fault_panic: false,", "fault_panic: false,\n            fill_host: std::env::var(\"WGOCL_FILL_MODE\").is_ok_and(|v| v == \"host\"),")
# fix second site indentation handled by fmt
p.write_text(t)
print("exec fill_host ok")
# kernel-dir helper near program_cache_dir
edit(p, [
    ("""/// Loading cached binaries enabled (`WGOCL_PROGRAM_CACHE_LOAD=1`).""",
     """/// Kernel source from `$WGOCL_KERNEL_DIR/<name>` when set (dev-mode
/// iteration without a cargo rebuild, Phase 15.0.2); falls back to
/// the embedded source.
#[must_use]
pub(crate) fn kernel_file_source(name: &str, embedded: &str) -> String {
    if let Ok(dir) = std::env::var("WGOCL_KERNEL_DIR") {
        let path = std::path::Path::new(&dir).join(name);
        if let Ok(text) = std::fs::read_to_string(&path) {
            return text;
        }
    }
    embedded.to_string()
}

/// Loading cached binaries enabled (`WGOCL_PROGRAM_CACHE_LOAD=1`)."""),
])

# ---------- graph.rs ----------
p = BASE / "graph.rs"
edit(p, [
    ("""    let source = format!("#pragma OPENCL FP_CONTRACT OFF\\n{FILL_SOURCE}");""",
     """    let fill_src = exec::kernel_file_source("fill.cl", FILL_SOURCE);
    let source = format!("#pragma OPENCL FP_CONTRACT OFF\\n{fill_src}");"""),
    ("""    let source = format!("#pragma OPENCL FP_CONTRACT OFF\\n{FILL_BATCHED_SOURCE}");""",
     """    let fill_src = exec::kernel_file_source("fill_batched.cl", FILL_BATCHED_SOURCE);
    let source = format!("#pragma OPENCL FP_CONTRACT OFF\\n{fill_src}");"""),
    # host fill branch in eval_seg_mono
    ("""        if volume.steps == [1; 3] {
            let coarse = coarse_volume(volume, cell_size);
            let inner = eval_seg_mono(session, dump, input, &coarse, options, world_field)?;
            let filled = fill_device(session, &inner, &coarse, volume, cell_size, options)
                .map_err(|e| e.to_string())?;
            session.release_buffer(crate::ffi::CL_MEM_READ_WRITE, inner);
            return Ok(filled);
        }""",
     """        if volume.steps == [1; 3] {
            let coarse = coarse_volume(volume, cell_size);
            let inner = eval_seg_mono(session, dump, input, &coarse, options, world_field)?;
            if session.fill_host {
                // Host fill experiment (WGOCL_FILL_MODE=host, Phase 15
                // H4): read the coarse lattice back and interpolate on
                // host with bit-identical arithmetic to fill.cl.
                let lattice = readback_mono_buffer(session, inner, &coarse)?;
                let values = host_fill(&lattice, &coarse, volume, cell_size);
                let bytes = values_to_le_bytes(&values);
                let mut buf = session
                    .acquire_buffer(crate::ffi::CL_MEM_READ_WRITE, bytes.len(), None)
                    .map_err(|e| e.to_string())?;
                session
                    .enqueue_write_pooled(&mut buf, &bytes)
                    .map_err(|e| e.to_string())?;
                return Ok(buf);
            }
            let filled = fill_device(session, &inner, &coarse, volume, cell_size, options)
                .map_err(|e| e.to_string())?;
            session.release_buffer(crate::ffi::CL_MEM_READ_WRITE, inner);
            return Ok(filled);
        }"""),
    # batched: respect fill_host by falling through to per-chunk fallback
    ("""            if uniform_coarse {
                let (inner, _coarse_total) =
                    eval_batch_mono(session, dump, input, &coarses, options, world_field)?;""",
     """            if uniform_coarse && !session.fill_host {
                let (inner, _coarse_total) =
                    eval_batch_mono(session, dump, input, &coarses, options, world_field)?;"""),
])

# host_fill helper: insert before fill_device
t = p.read_text()
anchor = "pub(crate) fn fill_device(\n"
assert anchor in t
helper = '''/// Host interpolation fill mirroring `kernels/fill.cl` arithmetic
/// exactly (Phase 15 `WGOCL_FILL_MODE=host` experiment).
#[expect(
    clippy::too_many_arguments,
    reason = "fill geometry bundle mirrors the device kernel signature"
)]
fn host_fill(
    lattice: &[f32],
    coarse: &VolumeSpec,
    volume: &VolumeSpec,
    cell_size: [i32; 3],
) -> Vec<f32> {
    #[expect(
        clippy::as_conversions,
        clippy::cast_precision_loss,
        reason = "production inverse computation"
    )]
    let inv: [f32; 3] = core::array::from_fn(|i| 1.0 / cell_size.get(i).copied().unwrap_or(1) as f32);
    let lerp = |alpha: f32, first: f32, second: f32| first + alpha * (second - first);
    let coarse_sx = i64::from(coarse.sizes[0].min(i32::MAX as usize) as i32);
    let coarse_sy = i64::from(coarse.sizes[1].min(i32::MAX as usize) as i32);
    let mut out = vec![0.0f32; volume.size()];
    for idx in 0..volume.size() {
        let sy = i64::try_from(volume.sizes[1].max(1)).unwrap_or(1);
        let sx = i64::try_from(volume.sizes[0].max(1)).unwrap_or(1);
        let idx_i = i64::try_from(idx).unwrap_or(0);
        let y = idx_i % sy;
        let x = (idx_i / sy) % sx;
        let z = idx_i / (sy * sx);
        let coord: [i32; 3] = [
            volume.minimum[0].saturating_add(i32::try_from(x).unwrap_or(0)),
            volume.minimum[1].saturating_add(i32::try_from(y).unwrap_or(0)),
            volume.minimum[2].saturating_add(i32::try_from(z).unwrap_or(0)),
        ];
        let mut corners = [0.0f32; 8];
        let mut loc = [0i32; 3];
        let mut cell = [0i32; 3];
        for a in 0..3 {
            let min_a = coarse.minimum.get(a).copied().unwrap_or(0);
            let cell_a = cell_size.get(a).copied().unwrap_or(1);
            let cell_idx = coord
                .get(a)
                .copied()
                .unwrap_or(0)
                .saturating_sub(min_a)
                .div_euclid(cell_a.max(1));
            cell[a] = cell_idx;
            loc[a] = coord
                .get(a)
                .copied()
                .unwrap_or(0)
                .saturating_sub(min_a.saturating_add(cell_idx.saturating_mul(cell_a)));
        }
        for c in 0..8usize {
            let mut pos = [0i64; 3];
            for a in 0..3 {
                let max_i = i64::try_from(coarse.sizes.get(a).copied().unwrap_or(1)).unwrap_or(1) - 1;
                let p = i64::from(cell.get(a).copied().unwrap_or(0)) + i64::from((c >> a) & 1);
                pos[a] = p.min(max_i);
            }
            let li = (pos[1] + (pos[0] + pos[2] * coarse_sx) * coarse_sy)
                .max(0);
            let li_usize = usize::try_from(li).unwrap_or(usize::MAX);
            corners[c] = lattice.get(li_usize).copied().unwrap_or(0.0);
        }
        #[expect(
            clippy::as_conversions,
            clippy::cast_precision_loss,
            reason = "bit-position to float matches production alpha computation"
        )]
        let f = |v: i32| v as f32;
        let alpha_z = f(loc[2]) * inv[2];
        let z00 = lerp(alpha_z, corners[0], corners[4]);
        let z01 = lerp(alpha_z, corners[2], corners[6]);
        let z10 = lerp(alpha_z, corners[1], corners[5]);
        let z11 = lerp(alpha_z, corners[3], corners[7]);
        let alpha_x = f(loc[0]) * inv[0];
        let low = lerp(alpha_x, z00, z10);
        let high = lerp(alpha_x, z01, z11);
        let increment = (high - low) * inv[1];
        let mut start_y = volume.minimum[1]
            - (coarse.minimum[1].saturating_add(cell[1].saturating_mul(cell_size[1])));
        if start_y < 0 {
            start_y = 0;
        }
        let mut value = low + increment * f(start_y);
        let mut k = start_y;
        while k < loc[1] {
            value += increment;
            k = k.saturating_add(1);
        }
        if let Some(slot) = out.get_mut(idx) {
            *slot = value;
        }
    }
    out
}

'''
t = t.replace(anchor, helper + anchor, 1)
p.write_text(t)
print("graph host_fill ok")

print("ALL OK")
