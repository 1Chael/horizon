//! Optional batch-density provider hook (OpenCL worldgen acceleration).
//!
//! A registered [`DensityBatchProvider`] may fill a whole volume for a
//! router root; the wrapper sampler declines (CPU computes) whenever the
//! provider is absent, disabled, or the chunk carries dynamic world
//! fields/blending. Production CPU samplers remain the reference path.

use super::{DensitySampler, SampleError, SamplerContext};
use crate::noise::DensityVolume;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

/// Why a volume fill declined to CPU (Phase 12b observability).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeclineReason {
    /// Programs not built yet (background compile pending).
    NotReady,
    /// Bounded wait expired (`max_wait`); computed on CPU.
    Timeout,
    /// Dynamic world fields (blender/beardifier bound sampler).
    DynamicFields,
    /// Root/graph unsupported by the provider tier.
    UnsupportedRoot,
    /// Point-sampled root; volumes are not filled by design.
    PointSampleNotVolume,
    /// Governor shed (service slower than CPU) or auto-calibrator off.
    ShedByGovernor,
    /// Provider faulted (sticky disable).
    Fault,
    /// Any other decline.
    Other,
}

impl DeclineReason {
    fn index(self) -> usize {
        match self {
            DeclineReason::NotReady => 0,
            DeclineReason::Timeout => 1,
            DeclineReason::DynamicFields => 2,
            DeclineReason::UnsupportedRoot => 3,
            DeclineReason::PointSampleNotVolume => 4,
            DeclineReason::ShedByGovernor => 5,
            DeclineReason::Fault => 6,
            DeclineReason::Other => 7,
        }
    }

    /// Short label for logs/tables.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            DeclineReason::NotReady => "not_ready",
            DeclineReason::Timeout => "timeout",
            DeclineReason::DynamicFields => "dynamic_fields",
            DeclineReason::UnsupportedRoot => "unsupported_root",
            DeclineReason::PointSampleNotVolume => "point_sample_not_volume",
            DeclineReason::ShedByGovernor => "shed_by_governor",
            DeclineReason::Fault => "fault",
            DeclineReason::Other => "other",
        }
    }
}

/// Outcome of a provider volume fill: bit-identical values, or a
/// soft decline (CPU computes; never an error for the caller).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FillOutcome {
    /// `out` was filled by the provider.
    Filled,
    /// Declined; CPU computes this volume.
    Declined(DeclineReason),
}

/// Fills whole density volumes for named router roots, bit-identical to
/// the CPU samplers. `FillOutcome::Declined` means CPU computes.
pub trait DensityBatchProvider: Send + Sync + std::fmt::Debug {
    /// Fill `out` (flat volume layout) for `root` (e.g. `"final_density"`).
    fn fill_volume(&self, root: &str, volume: DensityVolume, out: &mut [f32]) -> FillOutcome;

    /// Start computing `volume` for `root` ahead of need (Phase 11.5
    /// async look-ahead). Returns true when the volume was accepted
    /// into the provider's prefetch cache; a later `fill_volume` for
    /// the identical `volume` collects it. Default: unsupported.
    fn prefetch_volume(&self, root: &str, volume: DensityVolume) -> bool {
        let _ = (root, volume);
        false
    }

    /// `(prefetched, cache_hits, evicted, collect_wait_ms_x1000,
    /// ewma_batch_ms_x1000, fault_disabled)` counters for
    /// benchmarks/playtest logs. Default: all zero.
    fn provider_stats(&self) -> (u64, u64, u64, u64, u64, u64) {
        (0, 0, 0, 0, 0, 0)
    }

    /// Per-kernel stats snapshot for playtest tables (Phase 12b):
    /// `(label, launches, points, enqueue_ns, device_ns)` rows.
    /// Default: empty.
    fn kernel_stats_snapshot(&self) -> Vec<(String, u64, u64, u128, u128)> {
        Vec::new()
    }

    /// `(pending_async, transfer_ns, transfer_bytes)` snapshot.
    /// Default: zeros.
    fn pending_snapshot(&self) -> (u64, u64, u64) {
        (0, 0, 0)
    }

    /// Sync fills taken without a prefetched entry (Phase 13
    /// instrumentation). Default: 0.
    fn cache_misses_snapshot(&self) -> u64 {
        0
    }

    /// `(program_cache_load_hits, program_cache_builds,
    /// program_cache_corrupt_rebuilt)` snapshot (Phase 16.2).
    /// Default: zeros.
    fn cache_counters_snapshot(&self) -> (u64, u64, u64) {
        (0, 0, 0)
    }

    /// Stop the lane's background work without blocking (clean
    /// exit hook, Phase 17 B2). Default: nothing.
    fn shutdown_lane(&self) {}

    /// Sampled self-check active in Auto mode (Phase 17 B4):
    /// 1 in N served volumes is recomputed on CPU and compared.
    /// Default: false.
    fn self_check_enabled(&self) -> bool {
        false
    }

    /// Prefetch completions discarded because the entry was already
    /// gone (evicted / timed out / consumed) (Phase 15 cache hygiene).
    /// Default: 0.
    fn wasted_snapshot(&self) -> u64 {
        0
    }

    /// `(batches, exec_ns_total, service_ewma_ns, shed_sync,
    /// declined_not_ready, declined_timeout)` runtime aggregates.
    /// Default: zeros.
    fn runtime_stats_snapshot(&self) -> (u64, u64, u64, u64, u64, u64) {
        (0, 0, 0, 0, 0, 0)
    }

    /// Current prefetch-cache occupancy in bytes. Default: 0.
    fn cache_bytes_snapshot(&self) -> u64 {
        0
    }

    /// Enable/disable this provider for the session (`/ocl off`,
    /// Phase 12b). Returns whether the requested state applied
    /// (sticky fault-disable wins). Default: no-op, returns false.
    fn set_enabled(&self, _enabled: bool) -> bool {
        false
    }
}

/// Live wrapper counters (Phase 11 audit; atomic, relaxed ordering fine).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BatchCounters {
    /// `sample_volume` calls through the wrapper (all roots).
    pub volume_calls: u64,
    /// Calls for the `final_density` root specifically.
    pub final_calls: u64,
    /// Calls filled by the provider without shadow comparison.
    pub served: u64,
    /// `final_density` calls filled by the provider.
    pub final_served: u64,
    /// Calls declined for dynamic fields (blender/bound samplers).
    pub declined_dynamic: u64,
    /// `final_density` calls declined for dynamic fields.
    pub final_declined_dynamic: u64,
    /// Calls declined because no provider was registered at wrap time.
    pub declined_no_provider: u64,
    /// Calls where fill_volume returned false (unsupported/other).
    pub declined_fill_false: u64,
    /// `final_density` calls where fill_volume returned false.
    pub final_declined_fill_false: u64,
    /// Shadow-mode comparisons performed.
    pub shadow_compared: u64,
    /// Shadow-mode comparisons that mismatched.
    pub shadow_mismatched: u64,
    /// `prefetch_volume` calls through the wrapper.
    pub prefetch_calls: u64,
    /// `prefetch_volume` calls accepted by the provider.
    pub prefetch_accepted: u64,
    /// Nanoseconds spent inside `fill_volume` calls (provider wait).
    pub fill_wait_ns: u64,
    /// `fill_volume` calls timed.
    pub fill_calls_timed: u64,
    /// Nanoseconds spent inside `prefetch_volume` calls.
    pub prefetch_ns: u64,
    /// Sampled self-check comparisons performed (Phase 17 B4).
    pub selfcheck_compared: u64,
    /// Sampled self-check mismatches (lane disabled on first).
    pub selfcheck_mismatched: u64,
    /// Nanoseconds spent in self-check CPU recomputes.
    pub selfcheck_cpu_ns: u64,
    /// CPU fills timed for the measured CPU-cost EWMA (Phase 17 B1).
    pub cpu_fill_calls: u64,
}

static VOLUME_CALLS: AtomicU64 = AtomicU64::new(0);
static FINAL_CALLS: AtomicU64 = AtomicU64::new(0);
static SERVED: AtomicU64 = AtomicU64::new(0);
static FINAL_SERVED: AtomicU64 = AtomicU64::new(0);
static DECLINED_DYNAMIC: AtomicU64 = AtomicU64::new(0);
static FINAL_DECLINED_DYNAMIC: AtomicU64 = AtomicU64::new(0);
static DECLINED_NO_PROVIDER: AtomicU64 = AtomicU64::new(0);
static DECLINED_FILL_FALSE: AtomicU64 = AtomicU64::new(0);
static FINAL_DECLINED_FILL_FALSE: AtomicU64 = AtomicU64::new(0);
static SHADOW_COMPARED: AtomicU64 = AtomicU64::new(0);
static SHADOW_MISMATCHED: AtomicU64 = AtomicU64::new(0);
static PREFETCH_CALLS: AtomicU64 = AtomicU64::new(0);
static PREFETCH_ACCEPTED: AtomicU64 = AtomicU64::new(0);
static FILL_WAIT_NS: AtomicU64 = AtomicU64::new(0);
static FILL_CALLS_TIMED: AtomicU64 = AtomicU64::new(0);
static PREFETCH_NS: AtomicU64 = AtomicU64::new(0);
static SELFCHECK_COMPARED: AtomicU64 = AtomicU64::new(0);
static SELFCHECK_MISMATCHED: AtomicU64 = AtomicU64::new(0);
static SELFCHECK_CPU_NS: AtomicU64 = AtomicU64::new(0);
static CPU_FILL_CALLS: AtomicU64 = AtomicU64::new(0);
static CPU_FILL_EWMA_NS: AtomicU64 = AtomicU64::new(0);

/// Record one CPU density fill duration into the EWMA (Phase 17 B1).
fn record_cpu_fill(ns: u64) {
    CPU_FILL_CALLS.fetch_add(1, Ordering::Relaxed);
    loop {
        let cur = CPU_FILL_EWMA_NS.load(Ordering::Relaxed);
        let next = if cur == 0 {
            ns
        } else {
            {
                let delta = i128::from(ns) - i128::from(cur);
                let adjusted = i128::from(cur) + delta / 16;
                u64::try_from(adjusted).unwrap_or(0)
            }
        };
        if CPU_FILL_EWMA_NS
            .compare_exchange_weak(cur, next, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
        {
            break;
        }
    }
}

/// Measured CPU density cost per volume (ms), EWMA over CPU fills.
/// `None` until the first CPU fill is timed (Phase 17 B1).
#[must_use]
pub fn cpu_cost_ms_snapshot() -> Option<f64> {
    if CPU_FILL_CALLS.load(Ordering::Relaxed) == 0 {
        return None;
    }
    let ns = CPU_FILL_EWMA_NS.load(Ordering::Relaxed);
    if ns == 0 {
        return None;
    }
    Some(ns as f64 / 1_000_000.0)
}

/// Sampled self-check period (1 in N served volumes); env
/// `WGOCL_SELFCHECK_N`, default 128, 0 disables (Phase 17 B4).
fn selfcheck_n() -> u64 {
    static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("WGOCL_SELFCHECK_N")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(128)
    })
}

/// Root names tracked per-root (Phase 12b): router fields, aquifer
/// fields, then `other` for anything unexpected.
pub const ROOT_NAMES: [&str; 15] = [
    "temperature",
    "vegetation",
    "continents",
    "erosion",
    "depth",
    "ridges",
    "chunk_surface_level",
    "final_density",
    "barrier",
    "fluid_level_floodedness",
    "fluid_level_spread",
    "lava",
    "exclusion",
    "surface_level",
    "other",
];

fn root_index(name: &str) -> usize {
    ROOT_NAMES
        .iter()
        .position(|&known| known == name)
        .unwrap_or(ROOT_NAMES.len() - 1)
}

static ROOT_REQUESTS: [AtomicU64; 15] = [const { AtomicU64::new(0) }; 15];
static ROOT_SERVED: [AtomicU64; 15] = [const { AtomicU64::new(0) }; 15];
static ROOT_POINT_SAMPLES: [AtomicU64; 15] = [const { AtomicU64::new(0) }; 15];
static ROOT_DECLINED: [AtomicU64; 120] = [const { AtomicU64::new(0) }; 120];

/// Per-root counters snapshot (Phase 12b playtest tables).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RootCounters {
    /// Root name (`router.*` and aquifer fields share one namespace).
    pub name: &'static str,
    /// `sample_volume` calls for this root.
    pub requests: u64,
    /// Filled by the provider.
    pub served: u64,
    /// Point-sample (`sample_value`) calls for this root.
    pub point_samples: u64,
    /// Declined: programs not ready.
    pub declined_not_ready: u64,
    /// Declined: bounded wait expired.
    pub declined_timeout: u64,
    /// Declined: dynamic world fields.
    pub declined_dynamic: u64,
    /// Declined: unsupported root/graph.
    pub declined_unsupported: u64,
    /// Declined: point-sample root (not volume-filled by design).
    pub declined_point_sample: u64,
    /// Declined: governor shed / auto-calibrator off.
    pub declined_shed: u64,
    /// Declined: provider faulted.
    pub declined_fault: u64,
    /// Declined: other.
    pub declined_other: u64,
}

/// Snapshot all per-root counters (only roots with any activity are
/// meaningful; zero rows are included for completeness).
#[must_use]
pub fn root_counters() -> Vec<RootCounters> {
    ROOT_NAMES
        .iter()
        .enumerate()
        .map(|(index, name)| {
            let reason =
                |r: DeclineReason| ROOT_DECLINED[index * 8 + r.index()].load(Ordering::Relaxed);
            RootCounters {
                name,
                requests: ROOT_REQUESTS[index].load(Ordering::Relaxed),
                served: ROOT_SERVED[index].load(Ordering::Relaxed),
                point_samples: ROOT_POINT_SAMPLES[index].load(Ordering::Relaxed),
                declined_not_ready: reason(DeclineReason::NotReady),
                declined_timeout: reason(DeclineReason::Timeout),
                declined_dynamic: reason(DeclineReason::DynamicFields),
                declined_unsupported: reason(DeclineReason::UnsupportedRoot),
                declined_point_sample: reason(DeclineReason::PointSampleNotVolume),
                declined_shed: reason(DeclineReason::ShedByGovernor),
                declined_fault: reason(DeclineReason::Fault),
                declined_other: reason(DeclineReason::Other),
            }
        })
        .collect()
}

/// Zero all per-root counters (`/ocl reset`).
pub fn reset_root_counters() {
    for slot in &ROOT_REQUESTS {
        slot.store(0, Ordering::Relaxed);
    }
    for slot in &ROOT_SERVED {
        slot.store(0, Ordering::Relaxed);
    }
    for slot in &ROOT_POINT_SAMPLES {
        slot.store(0, Ordering::Relaxed);
    }
    for slot in &ROOT_DECLINED {
        slot.store(0, Ordering::Relaxed);
    }
}

fn root_declined(root: &str, reason: DeclineReason) {
    ROOT_DECLINED[root_index(root) * 8 + reason.index()].fetch_add(1, Ordering::Relaxed);
}

/// Snapshot of the wrapper counters.
#[must_use]
pub fn batch_counters() -> BatchCounters {
    BatchCounters {
        volume_calls: VOLUME_CALLS.load(Ordering::Relaxed),
        final_calls: FINAL_CALLS.load(Ordering::Relaxed),
        served: SERVED.load(Ordering::Relaxed),
        final_served: FINAL_SERVED.load(Ordering::Relaxed),
        declined_dynamic: DECLINED_DYNAMIC.load(Ordering::Relaxed),
        final_declined_dynamic: FINAL_DECLINED_DYNAMIC.load(Ordering::Relaxed),
        declined_no_provider: DECLINED_NO_PROVIDER.load(Ordering::Relaxed),
        declined_fill_false: DECLINED_FILL_FALSE.load(Ordering::Relaxed),
        final_declined_fill_false: FINAL_DECLINED_FILL_FALSE.load(Ordering::Relaxed),
        shadow_compared: SHADOW_COMPARED.load(Ordering::Relaxed),
        shadow_mismatched: SHADOW_MISMATCHED.load(Ordering::Relaxed),
        prefetch_calls: PREFETCH_CALLS.load(Ordering::Relaxed),
        prefetch_accepted: PREFETCH_ACCEPTED.load(Ordering::Relaxed),
        fill_wait_ns: FILL_WAIT_NS.load(Ordering::Relaxed),
        fill_calls_timed: FILL_CALLS_TIMED.load(Ordering::Relaxed),
        prefetch_ns: PREFETCH_NS.load(Ordering::Relaxed),
        selfcheck_compared: SELFCHECK_COMPARED.load(Ordering::Relaxed),
        selfcheck_mismatched: SELFCHECK_MISMATCHED.load(Ordering::Relaxed),
        selfcheck_cpu_ns: SELFCHECK_CPU_NS.load(Ordering::Relaxed),
        cpu_fill_calls: CPU_FILL_CALLS.load(Ordering::Relaxed),
    }
}

static PROVIDER: OnceLock<Option<Arc<dyn DensityBatchProvider>>> = OnceLock::new();
static SHADOW: OnceLock<bool> = OnceLock::new();

/// Register the process-wide batch provider (first registration wins).
pub fn register_density_batch_provider(provider: Arc<dyn DensityBatchProvider>) {
    let _ = PROVIDER.set(Some(provider));
}

/// The registered provider, if any.
pub fn density_batch_provider() -> Option<Arc<dyn DensityBatchProvider>> {
    PROVIDER.get().cloned().flatten()
}

fn shadow_enabled() -> bool {
    *SHADOW.get_or_init(|| std::env::var_os("WGOCL_SHADOW").is_some_and(|v| v == "1"))
}

/// Sampler wrapper routing volume fills through the registered provider.
#[derive(Debug)]
pub struct ProviderSampler {
    inner: Arc<dyn DensitySampler>,
    root: String,
    provider: Option<Arc<dyn DensityBatchProvider>>,
}

impl ProviderSampler {
    /// Wrap `inner` for `root` (router field name, e.g. `"final_density"`).
    #[must_use]
    pub fn new(inner: Arc<dyn DensitySampler>, root: &str) -> Self {
        Self::new_with_provider(inner, root, density_batch_provider())
    }

    /// Wrap `inner` for `root` with an explicit per-pipeline provider
    /// (Phase 11.5). `provider` replaces the process-global registry
    /// for this sampler; `None` means CPU only.
    #[must_use]
    pub fn new_with_provider(
        inner: Arc<dyn DensitySampler>,
        root: &str,
        provider: Option<Arc<dyn DensityBatchProvider>>,
    ) -> Self {
        Self {
            inner,
            root: root.to_string(),
            provider,
        }
    }
}

impl DensitySampler for ProviderSampler {
    fn sample_value(
        &self,
        context: &mut SamplerContext,
        position: [i32; 3],
    ) -> Result<f32, SampleError> {
        ROOT_POINT_SAMPLES[root_index(&self.root)].fetch_add(1, Ordering::Relaxed);
        self.inner.sample_value(context, position)
    }

    fn prefetch_volume(&self, volume: DensityVolume) -> bool {
        PREFETCH_CALLS.fetch_add(1, Ordering::Relaxed);
        let started = std::time::Instant::now();
        let accepted = self
            .provider
            .as_ref()
            .is_some_and(|provider| provider.prefetch_volume(&self.root, volume));
        PREFETCH_NS.fetch_add(
            u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX),
            Ordering::Relaxed,
        );
        if accepted {
            PREFETCH_ACCEPTED.fetch_add(1, Ordering::Relaxed);
        }
        accepted
    }

    fn sample_volume(
        &self,
        context: &mut SamplerContext,
        buffer: &mut [f32],
        volume: DensityVolume,
    ) -> Result<(), SampleError> {
        super::check_buffer(buffer, volume)?;
        VOLUME_CALLS.fetch_add(1, Ordering::Relaxed);
        ROOT_REQUESTS[root_index(&self.root)].fetch_add(1, Ordering::Relaxed);
        let is_final = self.root == "final_density";
        if is_final {
            FINAL_CALLS.fetch_add(1, Ordering::Relaxed);
        }
        let Some(provider) = &self.provider else {
            DECLINED_NO_PROVIDER.fetch_add(1, Ordering::Relaxed);
            let started = std::time::Instant::now();
            let result = self.inner.sample_volume(context, buffer, volume);
            record_cpu_fill(u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX));
            return result;
        };
        if context.fields.has_dynamic_fields() {
            root_declined(&self.root, DeclineReason::DynamicFields);
            DECLINED_DYNAMIC.fetch_add(1, Ordering::Relaxed);
            if is_final {
                FINAL_DECLINED_DYNAMIC.fetch_add(1, Ordering::Relaxed);
            }
            let started = std::time::Instant::now();
            let result = self.inner.sample_volume(context, buffer, volume);
            record_cpu_fill(u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX));
            return result;
        }
        if !shadow_enabled() {
            let started = std::time::Instant::now();
            let outcome = provider.fill_volume(&self.root, volume, buffer);
            FILL_WAIT_NS.fetch_add(
                u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX),
                Ordering::Relaxed,
            );
            FILL_CALLS_TIMED.fetch_add(1, Ordering::Relaxed);
            if outcome == FillOutcome::Filled {
                ROOT_SERVED[root_index(&self.root)].fetch_add(1, Ordering::Relaxed);
                let ordinal = SERVED.fetch_add(1, Ordering::Relaxed).saturating_add(1);
                if is_final {
                    FINAL_SERVED.fetch_add(1, Ordering::Relaxed);
                }
                // Sampled self-check (Phase 17 B4, Auto only): recompute
                // 1 in N served volumes on CPU and compare bit-exact.
                // A mismatch uses the CPU volume and disables the lane.
                let period = selfcheck_n();
                if period > 0 && provider.self_check_enabled() && ordinal.is_multiple_of(period) {
                    let mut cpu = vec![0.0f32; buffer.len()];
                    let started = std::time::Instant::now();
                    let cpu_result = self.inner.sample_volume(context, &mut cpu, volume);
                    let cpu_ns = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
                    record_cpu_fill(cpu_ns);
                    SELFCHECK_CPU_NS.fetch_add(cpu_ns, Ordering::Relaxed);
                    SELFCHECK_COMPARED.fetch_add(1, Ordering::Relaxed);
                    match cpu_result {
                        Ok(()) => {
                            let mismatches = buffer
                                .iter()
                                .zip(cpu.iter())
                                .filter(|(gpu, cpu_value)| gpu.to_bits() != cpu_value.to_bits())
                                .count();
                            if mismatches > 0 {
                                SELFCHECK_MISMATCHED.fetch_add(1, Ordering::Relaxed);
                                buffer.copy_from_slice(&cpu);
                                provider.set_enabled(false);
                                static REPORTED: std::sync::atomic::AtomicBool =
                                    std::sync::atomic::AtomicBool::new(false);
                                if !REPORTED.swap(true, Ordering::SeqCst) {
                                    eprintln!(
                                        "[wgoCL] sampled self-check mismatch in {} ({} values): CPU volume used, GPU lane disabled for this session. File an /ocl report.",
                                        self.root, mismatches
                                    );
                                }
                                return Ok(());
                            }
                        }
                        Err(e) => return Err(e),
                    }
                }
                return Ok(());
            }
            if let FillOutcome::Declined(reason) = outcome {
                root_declined(&self.root, reason);
            }
            DECLINED_FILL_FALSE.fetch_add(1, Ordering::Relaxed);
            if is_final {
                FINAL_DECLINED_FILL_FALSE.fetch_add(1, Ordering::Relaxed);
            }
            let started = std::time::Instant::now();
            let result = self.inner.sample_volume(context, buffer, volume);
            record_cpu_fill(u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX));
            return result;
        }
        // Shadow mode: compute both paths and compare bit-for-bit. The CPU
        // result is always the one used; a mismatch is a hard failure in
        // debug builds and a decline (CPU result) in release.
        let mut cpu = vec![0.0f32; buffer.len()];
        let shadow_started = std::time::Instant::now();
        self.inner.sample_volume(context, &mut cpu, volume)?;
        record_cpu_fill(u64::try_from(shadow_started.elapsed().as_nanos()).unwrap_or(u64::MAX));
        SHADOW_COMPARED.fetch_add(1, Ordering::Relaxed);
        if provider.fill_volume(&self.root, volume, buffer) == FillOutcome::Filled {
            ROOT_SERVED[root_index(&self.root)].fetch_add(1, Ordering::Relaxed);
            SERVED.fetch_add(1, Ordering::Relaxed);
            if is_final {
                FINAL_SERVED.fetch_add(1, Ordering::Relaxed);
            }
            let mismatches = buffer
                .iter()
                .zip(cpu.iter())
                .filter(|(gpu, cpu_value)| gpu.to_bits() != cpu_value.to_bits())
                .count();
            if mismatches > 0 {
                SHADOW_MISMATCHED.fetch_add(1, Ordering::Relaxed);
            }
            debug_assert_eq!(
                mismatches, 0,
                "shadow GPU/CPU volume mismatch for {}",
                self.root
            );
            if mismatches == 0 {
                return Ok(());
            }
        }
        buffer.copy_from_slice(&cpu);
        Ok(())
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "test assertions on local mocks")]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Debug, Default)]
    struct MockSampler {
        calls: AtomicUsize,
    }

    impl DensitySampler for MockSampler {
        fn sample_value(
            &self,
            _context: &mut SamplerContext,
            _position: [i32; 3],
        ) -> Result<f32, SampleError> {
            Ok(7.0)
        }
        fn sample_volume(
            &self,
            _context: &mut SamplerContext,
            buffer: &mut [f32],
            _volume: DensityVolume,
        ) -> Result<(), SampleError> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            buffer.fill(7.0);
            Ok(())
        }
    }

    #[derive(Debug)]
    struct MockProvider {
        outcome: FillOutcome,
        fill_calls: AtomicUsize,
    }

    impl DensityBatchProvider for MockProvider {
        fn fill_volume(&self, _root: &str, _volume: DensityVolume, out: &mut [f32]) -> FillOutcome {
            self.fill_calls.fetch_add(1, Ordering::Relaxed);
            if self.outcome == FillOutcome::Filled {
                out.fill(42.0);
            }
            self.outcome
        }
    }

    fn volume() -> DensityVolume {
        DensityVolume::new([2, 2, 2], [0; 3], [1; 3]).unwrap()
    }

    #[test]
    fn no_provider_runs_cpu_path() {
        let inner = Arc::new(MockSampler::default());
        let sampler = ProviderSampler::new_with_provider(inner.clone(), "final_density", None);
        let mut buffer = [0.0f32; 8];
        sampler
            .sample_volume(&mut SamplerContext::default(), &mut buffer, volume())
            .unwrap();
        assert!(buffer.iter().all(|v| *v == 7.0));
        assert_eq!(inner.calls.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn filled_provider_replaces_cpu_path() {
        let inner = Arc::new(MockSampler::default());
        let provider = Arc::new(MockProvider {
            outcome: FillOutcome::Filled,
            fill_calls: AtomicUsize::new(0),
        });
        let sampler = ProviderSampler::new_with_provider(
            inner.clone(),
            "final_density",
            Some(provider.clone()),
        );
        let mut buffer = [0.0f32; 8];
        sampler
            .sample_volume(&mut SamplerContext::default(), &mut buffer, volume())
            .unwrap();
        assert!(buffer.iter().all(|v| *v == 42.0));
        assert_eq!(inner.calls.load(Ordering::Relaxed), 0, "CPU path skipped");
        assert_eq!(provider.fill_calls.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn declined_provider_falls_back_to_cpu() {
        let inner = Arc::new(MockSampler::default());
        let provider = Arc::new(MockProvider {
            outcome: FillOutcome::Declined(DeclineReason::Timeout),
            fill_calls: AtomicUsize::new(0),
        });
        let sampler = ProviderSampler::new_with_provider(
            inner.clone(),
            "final_density",
            Some(provider.clone()),
        );
        let mut buffer = [0.0f32; 8];
        sampler
            .sample_volume(&mut SamplerContext::default(), &mut buffer, volume())
            .unwrap();
        assert!(buffer.iter().all(|v| *v == 7.0), "CPU values used");
        assert_eq!(inner.calls.load(Ordering::Relaxed), 1);
        assert_eq!(provider.fill_calls.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn registry_roundtrip() {
        // The process-global registry is what production wrappers use;
        // registering returns the same provider.
        let provider: Arc<dyn DensityBatchProvider> = Arc::new(MockProvider {
            outcome: FillOutcome::Filled,
            fill_calls: AtomicUsize::new(0),
        });
        register_density_batch_provider(provider);
        assert!(density_batch_provider().is_some());
    }
}
