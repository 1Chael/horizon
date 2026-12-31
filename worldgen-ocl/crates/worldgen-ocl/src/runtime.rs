//! Phase 5 dispatcher/provider: one thread owns the `OpenCL` session
//! (context, queue, program cache, buffer pools); host workers submit
//! batch requests and never call `OpenCL` directly (plan §4/§8).
//!
//! Failure policy (D7): any eval failure, timeout, or validation error
//! disables the provider stickily for the rest of the session; callers
//! fall back to CPU for the affected chunks. Partial GPU results are
//! never used.

use crate::exec::Session;
use crate::graph::{self, GraphDump, VolumeSpec};
use crate::leaves::{self, OctaveParams};
use std::ffi::c_void;
use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use std::time::{Duration, Instant};

/// Provider configuration (device + chosen ladder mode + batching).
#[derive(Debug, Clone)]
pub struct ProviderConfig {
    /// Device label as printed in certificates (`platform / device`).
    pub device_label: String,
    /// Build options (chosen ladder mode, e.g. default+fp32crdsq options).
    pub options: String,
    /// Max points per dispatcher batch.
    pub batch_max_points: usize,
    /// Batching window.
    pub window: Duration,
    /// Per-request timeout; exceeding it disables the provider (sticky).
    pub timeout: Duration,
    /// Enable queue profiling events.
    pub profiling: bool,
    /// Authorize cached binary loads only in an isolated probe process.
    /// The game adapter leaves this false: a successful child check did
    /// not prevent a later `clCreateProgramWithBinary` driver crash.
    /// `WGOCL_PROGRAM_CACHE_LOAD=1` cannot override a false value.
    pub program_cache_load_authorized: bool,
    /// Operating mode (Phase 12b): governor/calibrator policy.
    pub mode: ProviderMode,
    /// Bounded wait for sync segmented fills (Phase 12b): a sync
    /// request not answered within this budget declines softly to
    /// CPU (counted `declined_timeout`; never faults the provider).
    pub max_wait: Duration,
    /// Measured CPU cost of the same density volume, ms (governor
    /// shed threshold for sync fills in `Auto` mode).
    pub cpu_cost_ms: f64,
    /// Host production costs for the Auto calibrator:
    /// total CPU ms/chunk.
    pub host_t_ms: f64,
    /// Host production costs: removable density ms/chunk.
    pub host_d_ms: f64,
    /// Host production costs: effective parallel cores.
    pub host_eff_cores: f64,
    /// Guard behaviour override (`None` = default by mode, env wins).
    pub guard: Option<GuardMode>,
    /// Render duty-cycle cap for async (prefetch) work, 0.0–1.0
    /// (Phase 17 B3). 1.0 = uncapped (dedicated/pregen default).
    pub render_duty: f64,
}

/// Provider operating mode (Phase 12b).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ProviderMode {
    /// Provider starts disabled; every request declines.
    Off,
    /// Calibrator-gated: warmup-measured service time must predict
    /// ≥1.08× combined gain, and the governor sheds sync fills whose
    /// recent service time exceeds the CPU cost.
    #[default]
    Auto,
    /// Use the GPU whenever ready and within `max_wait` (never shed
    /// for speed; bounded waits still apply). Playtest default.
    Force,
}

/// Governor guard behaviour (Phase 15.0.1): what happens when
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

impl Default for ProviderConfig {
    fn default() -> Self {
        Self {
            device_label: String::new(),
            options: "-cl-std=CL1.2 -cl-fp32-correctly-rounded-divide-sqrt".to_string(),
            batch_max_points: 65_536,
            window: Duration::from_millis(2),
            timeout: Duration::from_secs(30),
            profiling: false,
            program_cache_load_authorized: false,
            mode: ProviderMode::Auto,
            max_wait: Duration::from_millis(50),
            cpu_cost_ms: 3.39,
            host_t_ms: 7.62,
            host_d_ms: 3.39,
            host_eff_cores: 6.14,
            guard: None,
            render_duty: 1.0,
        }
    }
}

/// Submission outcome for host callers (plan §4 `Submit`).
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum SubmitError {
    /// Provider declined: compute on CPU.
    Declined,
    /// Provider failed (session now disabled): regenerate on CPU.
    Failed(String),
}

impl fmt::Display for SubmitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Declined => write!(f, "GPU provider declined (use CPU)"),
            Self::Failed(msg) => write!(f, "GPU provider failed, CPU fallback required: {msg}"),
        }
    }
}

impl std::error::Error for SubmitError {}

/// Fault-injection hooks for the §9 suite (test/dev only).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fault {
    /// Next program build uses a syntactically broken source.
    BadSource,
    /// Dispatcher sleeps on the next eval (timeout path).
    SleepMs(u64),
    /// Next buffer acquire requests an absurd allocation.
    AllocHuge,
    /// Dispatcher panics on the next segmented/leaves execution
    /// (Phase 14 fault-injection: containment must keep workers
    /// declining, never hanging or crashing the process).
    Panic,
}

type Reply = mpsc::Sender<std::result::Result<Vec<f32>, String>>;

/// Reply for batched segmented evals (Phase 14.1): one result vector
/// per chunk in the batch.
type BatchReply = mpsc::Sender<std::result::Result<Vec<Vec<f32>>, String>>;

/// Ticket for a chain enqueued on the device but not yet read back
/// (Phase 11.5 async look-ahead). Collect with
/// [`Provider::collect_segmented_async`]; each ticket collects once.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SegmentedTicket(u64);

impl SegmentedTicket {
    /// Dispatcher-assigned ticket id.
    #[must_use]
    pub fn id(self) -> u64 {
        self.0
    }
}

enum Request {
    Leaves {
        points: Vec<[f64; 3]>,
        xz_scale: f64,
        y_scale: f64,
        octaves: Vec<OctaveParams>,
        reply: Reply,
    },
    Segmented {
        dump: Arc<GraphDump>,
        root: usize,
        volume: VolumeSpec,
        world_field: crate::graph::WorldFieldFn,
        reply: Reply,
    },
    SegmentedAsync {
        dump: Arc<GraphDump>,
        root: usize,
        volume: VolumeSpec,
        world_field: crate::graph::WorldFieldFn,
        ticket: u64,
    },
    Collect {
        ticket: u64,
        reply: Reply,
    },
    SegmentedBatched {
        dump: Arc<GraphDump>,
        root: usize,
        volumes: Vec<VolumeSpec>,
        world_field: crate::graph::WorldFieldFn,
        reply: BatchReply,
    },
    /// Background program warmup (Phase 12b): evaluate once on the
    /// dispatcher when idle so programs are built before requests
    /// arrive; requests for unready graphs decline `not_ready`.
    Warmup {
        dump: Arc<GraphDump>,
        root: usize,
        volume: VolumeSpec,
        world_field: crate::graph::WorldFieldFn,
    },
    Fault(Fault),
    SetEnabled(bool),
    Shutdown,
}

/// The dispatcher provider handle (host-side).
/// Live session counters (diagnostics).
#[derive(Debug, Default)]
pub struct SessionStats {
    /// Buffers created by the session.
    pub created_buffers: std::sync::atomic::AtomicUsize,
    /// Program cache load hits (session snapshot).
    pub cache_load_hits: std::sync::atomic::AtomicU64,
    /// Program builds from source (session snapshot).
    pub cache_builds: std::sync::atomic::AtomicU64,
    /// Corrupt cache entries (session snapshot).
    pub cache_corrupt: std::sync::atomic::AtomicU64,
    /// Measured CPU density cost pushed by the host (f64 bits; 0 = unset).
    pub cpu_cost_ms_bits: std::sync::atomic::AtomicU64,
    /// Pool hits.
    pub pool_hits: std::sync::atomic::AtomicUsize,
    /// Accumulated host fill-mirror nanoseconds.
    pub fill_ns: std::sync::atomic::AtomicU64,
    /// Accumulated kernel enqueue+finish nanoseconds.
    pub kernel_ns: std::sync::atomic::AtomicU64,
    /// Successful eval replies.
    pub served: std::sync::atomic::AtomicU64,
    /// Dispatcher batches executed.
    pub batches: std::sync::atomic::AtomicU64,
    /// Points across served requests.
    pub points_total: std::sync::atomic::AtomicU64,
    /// Eval failures delivered to callers (fault path).
    pub failed_other: std::sync::atomic::AtomicU64,
    /// Caller-side declines because disabled.
    pub declined_disabled: std::sync::atomic::AtomicU64,
    /// Caller-side timeouts.
    pub declined_timeout: std::sync::atomic::AtomicU64,
    /// Kernel launches issued by the dispatcher session (mono paths).
    pub launches: std::sync::atomic::AtomicU64,
    /// Total dispatcher batch-execution nanoseconds (busy time).
    pub exec_ns_total: std::sync::atomic::AtomicU64,
    /// EWMA of batch execution duration, nanoseconds (governor input).
    pub ewma_batch_ns: std::sync::atomic::AtomicU64,
    /// Async submissions shed by the governor (EWMA over threshold).
    pub shed_async: std::sync::atomic::AtomicU64,
    /// Segmented requests declined because programs were not ready.
    pub declined_not_ready: std::sync::atomic::AtomicU64,
    /// Sync segmented fills shed by the governor / auto-calibrator.
    pub shed_sync: std::sync::atomic::AtomicU64,
    /// EWMA of segmented service time per chunk (ns).
    pub service_ewma_ns: std::sync::atomic::AtomicU64,
    /// Sync segmented requests reserved or waiting in the dispatcher queue.
    pub queue_depth: std::sync::atomic::AtomicI64,
    /// Service samples folded into the EWMA (warmup excluded).
    pub service_samples: std::sync::atomic::AtomicU64,
    /// Transfer totals snapshot (ns, bytes).
    pub transfer_ns_total: std::sync::atomic::AtomicU64,
    pub transfer_bytes_total: std::sync::atomic::AtomicU64,
    /// Pending async chains at last snapshot.
    pub pending_async: std::sync::atomic::AtomicU64,
    /// Per-kernel statistics snapshot (label -> stat).
    pub kernel_stats: std::sync::Mutex<std::collections::HashMap<String, crate::exec::KernelStat>>,
}

/// Snapshot of provider counters for tests/benchmarks.
#[derive(Debug, Clone, PartialEq)]
pub struct ProviderStats {
    /// Successful eval replies.
    pub served: u64,
    /// Dispatcher batches executed.
    pub batches: u64,
    /// Points across served requests.
    pub points_total: u64,
    /// Eval failures delivered to callers.
    pub failed_other: u64,
    /// Caller-side declines because disabled.
    pub declined_disabled: u64,
    /// Caller-side timeouts.
    pub declined_timeout: u64,
    /// Host fill-mirror nanoseconds (dispatcher session).
    pub fill_ns: u64,
    /// Kernel enqueue+finish nanoseconds (dispatcher session).
    pub kernel_ns: u64,
    /// Kernel launches issued by the dispatcher session (mono paths).
    pub launches: u64,
    /// Total dispatcher batch-execution nanoseconds (busy time).
    pub exec_ns_total: u64,
    /// EWMA of batch execution duration, nanoseconds (governor input).
    pub ewma_batch_ns: u64,
    /// Async submissions shed by the governor (EWMA over threshold).
    pub shed_async: u64,
    /// Segmented requests declined because programs were not ready.
    pub declined_not_ready: u64,
    /// Sync segmented fills shed by the governor / auto-calibrator.
    pub shed_sync: u64,
    /// EWMA of segmented service time per chunk (ns).
    pub service_ewma_ns: u64,
    /// Transfer totals (ns, bytes).
    pub transfer_ns: u64,
    pub transfer_bytes: u64,
    /// Pending async chains at snapshot time.
    pub pending_async: u64,
    /// Per-kernel statistics snapshots (label, stat).
    pub kernel_stats: Vec<(String, crate::exec::KernelStat)>,
    /// Buffers created by the session.
    pub created_buffers: usize,
    /// Program-binary cache loads served from disk.
    pub cache_load_hits: u64,
    /// Program builds from source.
    pub cache_builds: u64,
    /// Corrupt cache entries rebuilt.
    pub cache_corrupt: u64,
    /// Measured CPU density cost (ms) pushed by the host; 0 = unset
    /// (config constant in use).
    pub cpu_cost_ms_measured: f64,
    /// Buffer-pool hits.
    pub pool_hits: usize,
    /// User-enabled gate state.
    pub user_enabled: bool,
    /// Sticky fault-disable state.
    pub fault_disabled: bool,
    /// Active build options (chosen ladder mode).
    pub options: String,
    /// Device label.
    pub device_label: String,
}

pub struct Provider {
    tx: mpsc::Sender<Request>,
    stats: Arc<SessionStats>,
    options: String,
    device_label: String,
    user_enabled: Arc<AtomicBool>,
    fault_disabled: Arc<AtomicBool>,
    timeout: Duration,
    max_wait: Duration,
    route_maxq: f64,
    cpu_cost_ms_cfg: f64,
    next_ticket: std::sync::atomic::AtomicU64,
    join: Option<std::thread::JoinHandle<()>>,
}

impl Provider {
    /// (`fill_ns`, `kernel_ns`) accumulated in the dispatcher session.
    #[must_use]
    pub fn timing_stats(&self) -> (u64, u64) {
        (
            self.stats.fill_ns.load(Ordering::SeqCst),
            self.stats.kernel_ns.load(Ordering::SeqCst),
        )
    }

    /// Extended counter snapshot for audits/benchmarks.
    #[must_use]
    pub fn stats_extended(&self) -> ProviderStats {
        let (created, hits) = self.stats();
        ProviderStats {
            served: self.stats.served.load(Ordering::SeqCst),
            batches: self.stats.batches.load(Ordering::SeqCst),
            points_total: self.stats.points_total.load(Ordering::SeqCst),
            failed_other: self.stats.failed_other.load(Ordering::SeqCst),
            declined_disabled: self.stats.declined_disabled.load(Ordering::SeqCst),
            declined_timeout: self.stats.declined_timeout.load(Ordering::SeqCst),
            fill_ns: self.timing_stats().0,
            kernel_ns: self.timing_stats().1,
            launches: self.stats.launches.load(Ordering::SeqCst),
            exec_ns_total: self.stats.exec_ns_total.load(Ordering::SeqCst),
            ewma_batch_ns: self.stats.ewma_batch_ns.load(Ordering::SeqCst),
            shed_async: self.stats.shed_async.load(Ordering::SeqCst),
            declined_not_ready: self.stats.declined_not_ready.load(Ordering::SeqCst),
            shed_sync: self.stats.shed_sync.load(Ordering::SeqCst),
            service_ewma_ns: self.stats.service_ewma_ns.load(Ordering::SeqCst),
            transfer_ns: self.stats.transfer_ns_total.load(Ordering::SeqCst),
            transfer_bytes: self.stats.transfer_bytes_total.load(Ordering::SeqCst),
            pending_async: self.stats.pending_async.load(Ordering::SeqCst),
            kernel_stats: self
                .stats
                .kernel_stats
                .lock()
                .map(|map| map.iter().map(|(k, v)| (k.clone(), *v)).collect())
                .unwrap_or_default(),
            created_buffers: created,
            cache_load_hits: self.stats.cache_load_hits.load(Ordering::SeqCst),
            cache_builds: self.stats.cache_builds.load(Ordering::SeqCst),
            cache_corrupt: self.stats.cache_corrupt.load(Ordering::SeqCst),
            cpu_cost_ms_measured: loaded_cpu_cost(&self.stats).unwrap_or(0.0),
            pool_hits: hits,
            user_enabled: self.user_enabled.load(Ordering::SeqCst),
            fault_disabled: self.fault_disabled.load(Ordering::SeqCst),
            options: self.options.clone(),
            device_label: self.device_label.clone(),
        }
    }

    /// Live session counters snapshot.
    #[must_use]
    pub fn stats(&self) -> (usize, usize) {
        (
            self.stats.created_buffers.load(Ordering::SeqCst),
            self.stats.pool_hits.load(Ordering::SeqCst),
        )
    }

    /// Sync segmented requests reserved or waiting in the dispatcher queue.
    #[must_use]
    pub fn queue_depth_snapshot(&self) -> u64 {
        u64::try_from(i64::max(self.stats.queue_depth.load(Ordering::SeqCst), 0)).unwrap_or(0)
    }

    /// Effective state: user-enabled and not fault-disabled.
    #[must_use]
    pub fn is_enabled(&self) -> bool {
        self.user_enabled.load(Ordering::SeqCst) && !self.fault_disabled.load(Ordering::SeqCst)
    }

    /// Runtime config flip (plan §9 case 9). Sticky fault-disable wins:
    /// re-enabling after a fault is ignored (D7).
    #[must_use]
    pub fn set_enabled(&self, enabled: bool) -> bool {
        let applied = enabled && !self.fault_disabled.load(Ordering::SeqCst);
        self.user_enabled.store(applied, Ordering::SeqCst);
        drop(self.tx.send(Request::SetEnabled(applied)));
        applied
    }

    /// Ask the dispatcher to shut down without joining (Phase 17
    /// B2 clean exit): the dispatcher thread drops its session (and
    /// the crash sentinel) before the process exits.
    pub fn stop_lane(&self) {
        drop(self.tx.send(Request::Shutdown));
    }

    /// Push the host-measured CPU density cost (ms; Phase 17 B1).
    /// Replaces the fixed config constant for guard/calibrator
    /// decisions. Non-positive/non-finite values are ignored.
    pub fn set_cpu_cost_ms(&self, ms: f64) {
        if ms.is_finite() && ms > 0.0 {
            self.stats
                .cpu_cost_ms_bits
                .store(ms.to_bits(), Ordering::SeqCst);
        }
    }

    /// Inject a fault for the test suite (best-effort).
    pub fn inject(&self, fault: Fault) {
        drop(self.tx.send(Request::Fault(fault)));
    }

    fn exchange(
        &self,
        make_request: impl FnOnce(Reply) -> Request,
    ) -> std::result::Result<Vec<f32>, SubmitError> {
        if !self.is_enabled() {
            return Err(SubmitError::Declined);
        }
        let (reply_tx, reply_rx) = mpsc::channel();
        let request = make_request(reply_tx);
        self.tx
            .send(request)
            .map_err(|_| SubmitError::Failed("dispatcher gone".to_string()))?;
        match reply_rx.recv_timeout(self.timeout) {
            Ok(Ok(values)) => Ok(values),
            Ok(Err(message)) => {
                // Dispatcher "declined:" replies are soft declines (e.g.
                // async ticket shed/dropped by the governor or pending
                // cap): they must not fault-disable the provider.
                if let Some(rest) = message.strip_prefix("declined:") {
                    let _ = rest;
                    return Err(SubmitError::Declined);
                }
                self.fault_disabled.store(true, Ordering::SeqCst);
                self.user_enabled.store(false, Ordering::SeqCst);
                Err(SubmitError::Failed(message))
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {
                self.stats.declined_timeout.fetch_add(1, Ordering::SeqCst);
                self.fault_disabled.store(true, Ordering::SeqCst);
                self.user_enabled.store(false, Ordering::SeqCst);
                drop(self.tx.send(Request::SetEnabled(false)));
                Err(SubmitError::Failed("provider timeout".to_string()))
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                self.fault_disabled.store(true, Ordering::SeqCst);
                Err(SubmitError::Failed("dispatcher disconnected".to_string()))
            }
        }
    }

    /// Evaluate a leaf stack (Tier 0) via the dispatcher.
    ///
    /// # Errors
    /// [`SubmitError::Declined`] when disabled, [`SubmitError::Failed`]
    /// when the session faulted (caller must compute on CPU).
    pub fn try_eval_leaves(
        &self,
        points: &[[f64; 3]],
        xz_scale: f64,
        y_scale: f64,
        octaves: &[OctaveParams],
    ) -> std::result::Result<Vec<f32>, SubmitError> {
        self.exchange(|reply| Request::Leaves {
            points: points.to_vec(),
            xz_scale,
            y_scale,
            octaves: octaves.to_vec(),
            reply,
        })
    }

    /// Evaluate a graph root via Tier 1b segmented evaluation with a
    /// bounded wait (Phase 12b): the caller waits at most
    /// `max_wait`; on expiry (or a dispatcher soft decline:
    /// not-ready/shed/auto-off) it returns a soft decline and the
    /// caller computes on CPU. Soft declines are returned as
    /// `Failed("declined: <reason>")` **without** fault-disabling the
    /// provider; hard failures fault as before.
    ///
    /// # Errors
    /// [`SubmitError::Declined`] when disabled, [`SubmitError::Failed`]
    /// on hard failure or soft decline (see above; caller must
    /// compute on CPU either way).
    pub fn try_eval_segmented(
        &self,
        dump: Arc<GraphDump>,
        root: usize,
        volume: &VolumeSpec,
        world_field: crate::graph::WorldFieldFn,
    ) -> std::result::Result<Vec<f32>, SubmitError> {
        if !self.is_enabled() {
            if self.fault_disabled.load(Ordering::SeqCst) {
                return Err(SubmitError::Declined);
            }
            return Err(SubmitError::Failed(
                "declined: shed_by_governor".to_string(),
            ));
        }
        let volume = *volume;
        if self.route_maxq > 0.0 {
            let cpu_ms = loaded_cpu_cost(&self.stats).unwrap_or(self.cpu_cost_ms_cfg);
            #[allow(
                clippy::cast_precision_loss,
                clippy::as_conversions,
                reason = "match the existing service-time gate arithmetic"
            )]
            let service_ms = self.stats.service_ewma_ns.load(Ordering::SeqCst) as f64 / 1_000_000.0;
            if !reserve_sync_queue_slot(
                &self.stats.queue_depth,
                self.route_maxq,
                service_ms,
                cpu_ms,
            ) {
                self.stats.declined_timeout.fetch_add(1, Ordering::SeqCst);
                return Err(SubmitError::Failed(
                    "declined: route_maxq queue admission".to_string(),
                ));
            }
        } else {
            self.stats.queue_depth.fetch_add(1, Ordering::SeqCst);
        }
        let (reply_tx, reply_rx) = mpsc::channel();
        if self
            .tx
            .send(Request::Segmented {
                dump,
                root,
                volume,
                world_field,
                reply: reply_tx,
            })
            .is_err()
        {
            self.stats.queue_depth.fetch_sub(1, Ordering::SeqCst);
            return Err(SubmitError::Failed("dispatcher gone".to_string()));
        }
        match reply_rx.recv_timeout(self.max_wait) {
            Ok(Ok(values)) => Ok(values),
            Ok(Err(message)) => {
                if message.starts_with("declined:") {
                    return Err(SubmitError::Failed(message));
                }
                self.fault_disabled.store(true, Ordering::SeqCst);
                self.user_enabled.store(false, Ordering::SeqCst);
                Err(SubmitError::Failed(message))
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {
                self.stats.declined_timeout.fetch_add(1, Ordering::SeqCst);
                Err(SubmitError::Failed(
                    "declined: timeout (max_wait exceeded)".to_string(),
                ))
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                self.fault_disabled.store(true, Ordering::SeqCst);
                Err(SubmitError::Failed("dispatcher disconnected".to_string()))
            }
        }
    }

    /// Queue a background warmup eval for one graph root (Phase 12b):
    /// the dispatcher builds its programs when idle and marks the
    /// root ready; requests before that decline `not_ready` to CPU.
    /// Fire-and-forget.
    ///
    /// # Errors
    /// [`SubmitError::Declined`] when disabled.
    pub fn preload_segmented(
        &self,
        dump: Arc<GraphDump>,
        root: usize,
        volume: &VolumeSpec,
        world_field: crate::graph::WorldFieldFn,
    ) -> std::result::Result<(), SubmitError> {
        if !self.is_enabled() {
            return Err(SubmitError::Declined);
        }
        let volume = *volume;
        self.tx
            .send(Request::Warmup {
                dump,
                root,
                volume,
                world_field,
            })
            .map_err(|_| SubmitError::Failed("dispatcher gone".to_string()))
    }

    /// Evaluate many same-shaped chunks in batched launches (Phase
    /// 14.1 replay/integration path): one launch per kernel per
    /// batch. Bounded by `max_wait` like the sync path; soft
    /// declines use the `declined: <reason>` prefix convention.
    ///
    /// # Errors
    /// [`SubmitError::Declined`] when disabled, [`SubmitError::Failed`]
    /// on hard failure or soft decline (prefix-tagged).
    pub fn try_eval_segmented_batched(
        &self,
        dump: Arc<GraphDump>,
        root: usize,
        volumes: &[VolumeSpec],
        world_field: crate::graph::WorldFieldFn,
    ) -> std::result::Result<Vec<Vec<f32>>, SubmitError> {
        if !self.is_enabled() {
            if self.fault_disabled.load(Ordering::SeqCst) {
                return Err(SubmitError::Declined);
            }
            return Err(SubmitError::Failed(
                "declined: shed_by_governor".to_string(),
            ));
        }
        let (reply_tx, reply_rx) = mpsc::channel();
        self.tx
            .send(Request::SegmentedBatched {
                dump,
                root,
                volumes: volumes.to_vec(),
                world_field,
                reply: reply_tx,
            })
            .map_err(|_| SubmitError::Failed("dispatcher gone".to_string()))?;
        match reply_rx.recv_timeout(self.max_wait) {
            Ok(Ok(values)) => Ok(values),
            Ok(Err(message)) => {
                if message.starts_with("declined:") {
                    return Err(SubmitError::Failed(message));
                }
                self.fault_disabled.store(true, Ordering::SeqCst);
                self.user_enabled.store(false, Ordering::SeqCst);
                Err(SubmitError::Failed(message))
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {
                self.stats.declined_timeout.fetch_add(1, Ordering::SeqCst);
                Err(SubmitError::Failed(
                    "declined: timeout (max_wait exceeded)".to_string(),
                ))
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                self.fault_disabled.store(true, Ordering::SeqCst);
                Err(SubmitError::Failed("dispatcher disconnected".to_string()))
            }
        }
    }

    /// Enqueue a segmented evaluation without waiting for its result
    /// (Phase 11.5 async look-ahead). Fire-and-forget: returns as soon
    /// as the request is queued to the dispatcher; collect the values
    /// with [`Provider::collect_segmented_async`]. Enqueue failures
    /// and pending-capacity drops (at most 256 chains pending) surface
    /// as collect errors for that ticket.
    ///
    /// # Errors
    /// [`SubmitError::Declined`] when disabled, [`SubmitError::Failed`]
    /// when the dispatcher is gone.
    pub fn try_submit_segmented_async(
        &self,
        dump: Arc<GraphDump>,
        root: usize,
        volume: &VolumeSpec,
        world_field: crate::graph::WorldFieldFn,
    ) -> std::result::Result<SegmentedTicket, SubmitError> {
        if !self.is_enabled() {
            return Err(SubmitError::Declined);
        }
        let ticket = SegmentedTicket(self.next_ticket.fetch_add(1, Ordering::SeqCst));
        let volume = *volume;
        self.tx
            .send(Request::SegmentedAsync {
                dump,
                root,
                volume,
                world_field,
                ticket: ticket.0,
            })
            .map_err(|_| SubmitError::Failed("dispatcher gone".to_string()))?;
        Ok(ticket)
    }

    /// Collect the values of a previously submitted async segmented
    /// evaluation (blocking readback of its device buffer).
    ///
    /// # Errors
    /// [`SubmitError::Declined`] when disabled, [`SubmitError::Failed`]
    /// on readback failure, unknown ticket, or timeout.
    pub fn collect_segmented_async(
        &self,
        ticket: SegmentedTicket,
    ) -> std::result::Result<Vec<f32>, SubmitError> {
        self.exchange(|reply| Request::Collect {
            ticket: ticket.0,
            reply,
        })
    }

    /// Bounded collect (Phase 11.5 hybrid lane): waits at most
    /// `grace` for the readback reply. `Ok(None)` means "not ready in
    /// time" (timeout, shed, or disabled) — the caller computes on
    /// CPU; the ticket may still complete in the dispatcher and is
    /// consumed (reply discarded) when processed. Hard readback
    /// failures still fault the provider.
    ///
    /// # Errors
    /// [`SubmitError::Failed`] on readback failure or disconnect.
    pub fn try_collect_segmented_async(
        &self,
        ticket: SegmentedTicket,
        grace: Duration,
    ) -> std::result::Result<Option<Vec<f32>>, SubmitError> {
        if !self.is_enabled() {
            return Ok(None);
        }
        let (reply_tx, reply_rx) = mpsc::channel();
        self.tx
            .send(Request::Collect {
                ticket: ticket.0,
                reply: reply_tx,
            })
            .map_err(|_| SubmitError::Failed("dispatcher gone".to_string()))?;
        match reply_rx.recv_timeout(grace) {
            Ok(Ok(values)) => Ok(Some(values)),
            Ok(Err(message)) => {
                if message.starts_with("declined:") {
                    return Ok(None);
                }
                self.fault_disabled.store(true, Ordering::SeqCst);
                self.user_enabled.store(false, Ordering::SeqCst);
                Err(SubmitError::Failed(message))
            }
            Err(mpsc::RecvTimeoutError::Timeout) => Ok(None),
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                self.fault_disabled.store(true, Ordering::SeqCst);
                Err(SubmitError::Failed("dispatcher disconnected".to_string()))
            }
        }
    }

    /// Orderly shutdown: drains the channel then joins the dispatcher.
    pub fn shutdown(mut self) {
        drop(self.tx.send(Request::Shutdown));
        if let Some(join) = self.join.take() {
            drop(join.join());
        }
    }
}

impl Drop for Provider {
    fn drop(&mut self) {
        drop(self.tx.send(Request::Shutdown));
        if let Some(join) = self.join.take() {
            drop(join.join());
        }
    }
}

/// Start a provider on the dispatcher thread.
///
/// The runtime's loader and the device handle move into the thread; the
/// session is opened there so all `OpenCL` calls stay single-threaded.
///
/// # Errors
/// Unknown device label.
#[expect(
    clippy::too_many_lines,
    reason = "dispatcher loop: batching plus per-request execution in one thread body"
)]
pub(crate) fn start(
    loader: crate::ffi::Loader,
    device_raw: usize,
    config: ProviderConfig,
) -> Provider {
    let ProviderConfig {
        device_label,
        options,
        batch_max_points,
        window,
        timeout,
        profiling,
        program_cache_load_authorized,
        mode,
        max_wait,
        cpu_cost_ms,
        host_t_ms,
        host_d_ms,
        host_eff_cores,
        guard,
        render_duty,
    } = config;
    // Env experiment knobs (Phase 15.0.2): one binary, whole matrices.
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
    let render_duty = std::env::var("WGOCL_RENDER_DUTY")
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
        .map_or(render_duty, |v| v.clamp(0.0, 1.0));
    let route_maxq = std::env::var("WGOCL_ROUTE_MAXQ")
        .ok()
        .and_then(|value| value.parse::<f64>().ok())
        .filter(|value| value.is_finite() && *value > 0.0)
        .unwrap_or(0.0);
    let (tx, rx) = mpsc::channel::<Request>();
    let user_enabled = Arc::new(AtomicBool::new(mode != ProviderMode::Off));
    let fault_disabled = Arc::new(AtomicBool::new(false));
    let thread_enabled = Arc::clone(&user_enabled);
    let thread_fault = Arc::clone(&fault_disabled);
    let stats = Arc::new(SessionStats::default());
    let thread_stats = Arc::clone(&stats);
    let batch_max = batch_max_points.max(1);
    let raw_usize = device_raw;
    let provider_options = options.clone();
    let provider_label = device_label.clone();
    let panic_fault = Arc::clone(&fault_disabled);
    let join = std::thread::spawn(move || {
        let body_result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
            // The handle is an opaque OpenCL device id obtained by enumeration
            // on the caller's thread; it is only dereferenced here, on the
            // thread that now owns the loader and session.
            #[expect(
                clippy::as_conversions,
                reason = "opaque handle transported as usize to its owning thread"
            )]
            let device_raw = raw_usize as *mut c_void;
            let mut session = Session::open(&loader, device_raw, profiling).ok();
            if let Some(active) = session.as_mut() {
                active.program_cache_load_authorized = program_cache_load_authorized;
            }
            let mut fault_off = false;
            if let Some(active) = session.as_ref() {
                if active.lane_stale_sentinel {
                    // Crash sentinel (Phase 17 B2): previous lane was
                    // active during an unclean exit. Disable for this
                    // session; CPU path continues.
                    fault_off = true;
                    thread_fault.store(true, Ordering::SeqCst);
                    thread_enabled.store(false, Ordering::SeqCst);
                    eprintln!(
                        "[wgoCL] OpenCL lane was active during an unclean exit; disabled (stale sentinel). Restart the game to re-enable the lane."
                    );
                }
            }
            if session.is_none() {
                eprintln!(
                    "[wgoCL] dispatcher session failed to open; provider will decline everything"
                );
            }
            let mut user_off = false;
            // Async segmented chains awaiting collect (Phase 11.5), by ticket.
            let mut pending_tickets: std::collections::HashMap<
                u64,
                (crate::exec::Buffer, VolumeSpec),
            > = std::collections::HashMap::new();
            // Collects carried across batches (Phase 11.7): readbacks run
            // only after the next batch's chains are enqueued, so the
            // device queue never drains while this thread waits.
            let mut carry_collects: Vec<(crate::exec::Buffer, VolumeSpec, Reply)> = Vec::new();
            // Event-based readbacks (Phase 13.2): issued NB reads awaiting
            // completion events; polled each loop iteration so enqueue
            // never blocks on readback waits. Disabled by
            // WGOCL_EVENT_READS=0 (blocking fallback).
            let event_reads = std::env::var("WGOCL_EVENT_READS").is_ok_and(|v| v != "0");
            let mut awaiting_reads: Vec<AwaitingRead> = Vec::new();
            let mut guard_tripped = false;
            let mut guard_over_checks = 0u32;
            let mut guard_warned = false;
            let mut duty_state: (Instant, u64) = (Instant::now(), 0);
            let mut auto_disabled_at: Option<Instant> = None;
            // Background-compile state (Phase 12b): graphs whose programs
            // are built, queued warmup jobs, Auto calibrator verdict.
            let mut ready_graphs: std::collections::HashSet<(usize, usize)> =
                std::collections::HashSet::new();
            let mut preload_requested: std::collections::HashSet<(usize, usize)> =
                std::collections::HashSet::new();
            let mut warmup_attempts: std::collections::HashMap<(usize, usize), u8> =
                std::collections::HashMap::new();
            let mut warmup_queue: std::collections::VecDeque<(
                Arc<GraphDump>,
                usize,
                VolumeSpec,
                crate::graph::WorldFieldFn,
            )> = std::collections::VecDeque::new();
            let mut auto_disabled = false;
            let mut auto_calibrated = false;
            let mut first_served_printed = false;
            let loop_started = Instant::now();
            loop {
                // First request blocks; then collect a batch within the
                // window. With carried collects pending, peek first: a
                // queued next batch enqueues before carried readbacks run
                // (device stays fed); an empty queue runs the carry now so
                // collect replies are never stranded waiting for work.
                // Priority at loop top (Phase 12b): queued requests first
                // (device stays fed), then carried collect readbacks, then
                // one background warmup job, then block ( brief spin first
                // to cut wakeup latency in bursts).
                // Auto guard re-test (Phase 15.0.1): periodically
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
                    fault_off = poll_awaiting_reads(
                        &mut session,
                        &mut awaiting_reads,
                        fault_off,
                        user_off,
                        &thread_stats,
                        &thread_fault,
                        &thread_enabled,
                    );
                }
                let mut first_opt = rx.try_recv().ok();
                if first_opt.is_none() && !carry_collects.is_empty() {
                    fault_off = execute_carry_collects(
                        &mut session,
                        &mut carry_collects,
                        fault_off,
                        user_off,
                        &thread_stats,
                        &thread_fault,
                        &thread_enabled,
                        &mut awaiting_reads,
                        event_reads,
                    );
                    first_opt = rx.try_recv().ok();
                }
                if first_opt.is_none() {
                    if let Some((wdump, wroot, wvolume, wfield)) = warmup_queue.pop_front() {
                        // Warmup eval in the idle gap (background compile):
                        // builds every segment program for this root.
                        let warmed = if fault_off || user_off {
                            false
                        } else if let Some(active) = session.as_mut() {
                            let started = Instant::now();
                            // Unsupported roots warm "successfully" (adapter
                            // classification declines them before submit);
                            // only driver/build failures fault the session.
                            let ok = match graph::eval_segmented_mono(
                                active,
                                &wdump,
                                wroot,
                                &wvolume,
                                &options,
                                wfield.as_ref(),
                            ) {
                                Ok(_) | Err(crate::error::Error::UnsupportedGraph(_)) => true,
                                Err(e) => {
                                    eprintln!("[wgoCL] warmup eval failed root={wroot}: {e}");
                                    false
                                }
                            };
                            let _ = started;
                            ok
                        } else {
                            false
                        };
                        if warmed {
                            ready_graphs.insert((std::ptr::from_ref(&*wdump).addr(), wroot));
                            if profiling {
                                eprintln!(
                                    "[wgoCL-timing] warmup done root={wroot} ready={}",
                                    ready_graphs.len()
                                );
                            }
                        } else if !fault_off && !user_off {
                            // One retry (transient driver/compile contention
                            // must not permanently fault the provider);
                            // second failure faults as before.
                            let key = (std::ptr::from_ref(&*wdump).addr(), wroot);
                            let attempts = warmup_attempts.entry(key).or_insert(0);
                            *attempts = attempts.saturating_add(1);
                            if *attempts < 2 {
                                warmup_queue.push_back((wdump, wroot, wvolume, wfield));
                            } else {
                                fault_off = true;
                                thread_fault.store(true, Ordering::SeqCst);
                                thread_enabled.store(false, Ordering::SeqCst);
                            }
                        }
                        if warmup_queue.is_empty()
                            && mode == ProviderMode::Auto
                            && !auto_calibrated
                            && thread_stats.service_samples.load(Ordering::SeqCst) >= 16
                        {
                            auto_calibrated = true;
                            let ewma_ms = f64::from(
                                u32::try_from(thread_stats.service_ewma_ns.load(Ordering::SeqCst))
                                    .unwrap_or(u32::MAX),
                            ) / 1_000_000.0;
                            let (gain, _) = combined_gain_estimate(
                                host_t_ms,
                                loaded_cpu_cost(&thread_stats).unwrap_or(host_d_ms),
                                host_eff_cores,
                                ewma_ms.max(0.01),
                            );
                            if gain < 1.08 {
                                auto_disabled = true;
                                auto_disabled_at = Some(Instant::now());
                                thread_enabled.store(false, Ordering::SeqCst);
                                thread_stats.shed_sync.fetch_add(1, Ordering::SeqCst);
                            }
                        }
                        continue;
                    }
                    // Brief spin before blocking, only when an
                    // experiment asks for it (WGOCL_DISPATCH_SPIN,
                    // default 0 = block immediately; Phase 15 H1).
                    let mut spun = rx.try_recv();
                    let mut spins = 0u32;
                    while spun.is_err() && spins < dispatch_spin {
                        std::hint::spin_loop();
                        spins = spins.saturating_add(1);
                        spun = rx.try_recv();
                    }
                    first_opt = spun.ok();
                    if first_opt.is_none() {
                        first_opt = rx.recv().ok();
                    }
                }
                let Some(first) = first_opt else { break };
                let mut batch: Vec<Request> = vec![first];
                let deadline = Instant::now().checked_add(window);
                let mut points_total: usize = batch_points(&batch);
                // "Big" requests (segmented/async/collect) never wait out
                // the collection window: a timed wait idles the device
                // between batches. The window only batches small leaves
                // requests; any big request switches collection to
                // drain-ready mode.
                let is_big = |request: &Request| {
                    matches!(
                        request,
                        Request::Segmented { .. }
                            | Request::SegmentedAsync { .. }
                            | Request::SegmentedBatched { .. }
                            | Request::Collect { .. }
                    )
                };
                let mut big_present = batch.iter().any(is_big);
                while (points_total < batch_max || big_present) && batch.len() < 64 {
                    if big_present {
                        match rx.try_recv() {
                            Ok(request) => {
                                if is_big(&request) {
                                    big_present = true;
                                }
                                points_total =
                                    points_total.saturating_add(request_points(&request));
                                batch.push(request);
                            }
                            Err(_) => break,
                        }
                        continue;
                    }
                    let remaining =
                        deadline.map_or(window, |d| d.saturating_duration_since(Instant::now()));
                    if remaining.is_zero() {
                        break;
                    }
                    match rx.recv_timeout(remaining) {
                        Ok(request) => {
                            if is_big(&request) {
                                big_present = true;
                            }
                            points_total = points_total.saturating_add(request_points(&request));
                            batch.push(request);
                        }
                        Err(_) => break,
                    }
                }
                let sync_count = batch
                    .iter()
                    .filter(|request| matches!(request, Request::Segmented { .. }))
                    .count();
                if sync_count > 0 {
                    thread_stats.queue_depth.fetch_sub(
                        i64::try_from(sync_count).unwrap_or(i64::MAX),
                        Ordering::SeqCst,
                    );
                }
                let mut shutdown = false;
                let mut pending_segmented: Vec<(
                    Arc<GraphDump>,
                    usize,
                    VolumeSpec,
                    crate::graph::WorldFieldFn,
                    Reply,
                )> = Vec::new();
                let mut pending_async: SegmentedAsyncRun = Vec::new();
                let mut pending_collects: Vec<(u64, Reply)> = Vec::new();
                let exec_started = Instant::now();
                for request in batch {
                    match request {
                        Request::Shutdown => {
                            shutdown = true;
                        }
                        Request::SetEnabled(enabled) => {
                            user_off = !enabled;
                            thread_enabled.store(enabled && !fault_off, Ordering::SeqCst);
                        }
                        Request::Fault(fault) => {
                            if let Some(active) = session.as_mut() {
                                match fault {
                                    Fault::BadSource => active.fault_bad_source = true,
                                    Fault::SleepMs(ms) => {
                                        active.fault_sleep = Some(Duration::from_millis(ms));
                                    }
                                    Fault::AllocHuge => active.fault_alloc_huge = true,
                                    Fault::Panic => active.fault_panic = true,
                                }
                            }
                        }
                        Request::Leaves {
                            points,
                            xz_scale,
                            y_scale,
                            octaves,
                            reply,
                        } => {
                            let result = if fault_off || user_off {
                                Err("provider disabled".to_string())
                            } else if let Some(active) = session.as_mut() {
                                leaves::eval_stack_session(
                                    active, &points, xz_scale, y_scale, &octaves, &options,
                                )
                                .map_err(|e| e.to_string())
                            } else {
                                Err("session unavailable".to_string())
                            };
                            if result.is_ok() {
                                thread_stats.served.fetch_add(1, Ordering::SeqCst);
                                thread_stats.points_total.fetch_add(
                                    u64::try_from(points.len()).unwrap_or(u64::MAX),
                                    Ordering::SeqCst,
                                );
                            } else {
                                thread_stats.failed_other.fetch_add(1, Ordering::SeqCst);
                                fault_off = true;
                                thread_fault.store(true, Ordering::SeqCst);
                                thread_enabled.store(false, Ordering::SeqCst);
                            }
                            drop(reply.send(result));
                        }
                        Request::Segmented {
                            dump,
                            root,
                            volume,
                            world_field,
                            reply,
                        } => {
                            pending_segmented.push((dump, root, volume, world_field, reply));
                        }
                        Request::SegmentedAsync {
                            dump,
                            root,
                            volume,
                            world_field,
                            ticket,
                        } => {
                            pending_async.push((dump, root, volume, world_field, ticket));
                            // Flush immediately (Phase 11.5): enqueue now so
                            // the device stays fed while later batch items
                            // (collect readbacks) block this thread.
                            let run = std::mem::take(&mut pending_async);
                            fault_off = execute_async_run(
                                &mut session,
                                &mut pending_tickets,
                                &run,
                                &options,
                                fault_off,
                                user_off,
                                &thread_stats,
                                &thread_fault,
                                &thread_enabled,
                                &mut ready_graphs,
                                &preload_requested,
                                auto_disabled,
                                &mut duty_state,
                                render_duty,
                            );
                        }
                        Request::Warmup {
                            dump,
                            root,
                            volume,
                            world_field,
                        } => {
                            preload_requested.insert((std::ptr::from_ref(&*dump).addr(), root));
                            warmup_queue.push_back((dump, root, volume, world_field));
                        }
                        Request::SegmentedBatched {
                            dump,
                            root,
                            volumes,
                            world_field,
                            reply,
                        } => {
                            let result = if fault_off || user_off {
                                Err("provider disabled".to_string())
                            } else if auto_disabled {
                                thread_stats.shed_sync.fetch_add(
                                    u64::try_from(volumes.len()).unwrap_or(u64::MAX),
                                    Ordering::SeqCst,
                                );
                                Err("declined: auto_off".to_string())
                            } else if let Some(active) = session.as_mut() {
                                let started = Instant::now();
                                let evaluated = graph::eval_segmented_batched_mono(
                                    active,
                                    &dump,
                                    root,
                                    &volumes,
                                    &options,
                                    world_field.as_ref(),
                                );
                                match evaluated {
                                    Ok(values) => {
                                        let per_item = started
                                            .elapsed()
                                            .as_nanos()
                                            .checked_div(u128::try_from(volumes.len()).unwrap_or(1))
                                            .unwrap_or(0);
                                        update_service_ewma(&thread_stats, per_item);
                                        Ok(values)
                                    }
                                    Err(e) => Err(e.to_string()),
                                }
                            } else {
                                Err("session unavailable".to_string())
                            };
                            match &result {
                                Ok(values) => {
                                    thread_stats.served.fetch_add(
                                        u64::try_from(values.len()).unwrap_or(u64::MAX),
                                        Ordering::SeqCst,
                                    );
                                    let points: u64 = values
                                        .iter()
                                        .map(|v| u64::try_from(v.len()).unwrap_or(u64::MAX))
                                        .sum();
                                    thread_stats
                                        .points_total
                                        .fetch_add(points, Ordering::SeqCst);
                                }
                                Err(message) => {
                                    if message.starts_with("declined:") {
                                        thread_stats.shed_sync.fetch_add(
                                            u64::try_from(volumes.len()).unwrap_or(u64::MAX),
                                            Ordering::SeqCst,
                                        );
                                    } else {
                                        thread_stats.failed_other.fetch_add(
                                            u64::try_from(volumes.len()).unwrap_or(u64::MAX),
                                            Ordering::SeqCst,
                                        );
                                        fault_off = true;
                                        thread_fault.store(true, Ordering::SeqCst);
                                        thread_enabled.store(false, Ordering::SeqCst);
                                    }
                                }
                            }
                            drop(reply.send(result));
                        }
                        Request::Collect { ticket, reply } => {
                            // Deferred to batch end (Phase 11.5): enqueue
                            // work always precedes blocking readbacks in the
                            // device queue, so the device never idles waiting
                            // for this thread to finish a read.
                            pending_collects.push((ticket, reply));
                        }
                    }
                    // Execute any accumulated segmented run when the next
                    // request is not a matching segmented one is handled by
                    // flushing at loop end / before non-segmented arms above
                    // in-order semantics are preserved by flushing here when
                    // the run is complete (size cap) or at shutdown.
                    let run_complete = pending_segmented.len() >= 64 || pending_async.len() >= 64;
                    if run_complete {
                        if !pending_segmented.is_empty() {
                            let run = std::mem::take(&mut pending_segmented);
                            fault_off = execute_segmented_run(
                                &mut session,
                                &run,
                                &options,
                                fault_off,
                                user_off,
                                &thread_stats,
                                &thread_fault,
                                &thread_enabled,
                                &mut ready_graphs,
                                &preload_requested,
                                auto_disabled,
                                mode,
                                cpu_cost_ms,
                            );
                        }
                        if !pending_async.is_empty() {
                            let run = std::mem::take(&mut pending_async);
                            fault_off = execute_async_run(
                                &mut session,
                                &mut pending_tickets,
                                &run,
                                &options,
                                fault_off,
                                user_off,
                                &thread_stats,
                                &thread_fault,
                                &thread_enabled,
                                &mut ready_graphs,
                                &preload_requested,
                                auto_disabled,
                                &mut duty_state,
                                render_duty,
                            );
                        }
                    }
                }
                if !pending_segmented.is_empty() {
                    let run = std::mem::take(&mut pending_segmented);
                    fault_off = execute_segmented_run(
                        &mut session,
                        &run,
                        &options,
                        fault_off,
                        user_off,
                        &thread_stats,
                        &thread_fault,
                        &thread_enabled,
                        &mut ready_graphs,
                        &preload_requested,
                        auto_disabled,
                        mode,
                        cpu_cost_ms,
                    );
                }
                if !pending_async.is_empty() {
                    let run = std::mem::take(&mut pending_async);
                    fault_off = execute_async_run(
                        &mut session,
                        &mut pending_tickets,
                        &run,
                        &options,
                        fault_off,
                        user_off,
                        &thread_stats,
                        &thread_fault,
                        &thread_enabled,
                        &mut ready_graphs,
                        &preload_requested,
                        auto_disabled,
                        &mut duty_state,
                        render_duty,
                    );
                }
                // Carried collects from the previous batch (Phase 11.7):
                // this batch's chains are already enqueued above, so these
                // blocking readbacks execute while the device works on
                // them instead of draining the queue.
                fault_off = execute_carry_collects(
                    &mut session,
                    &mut carry_collects,
                    fault_off,
                    user_off,
                    &thread_stats,
                    &thread_fault,
                    &thread_enabled,
                    &mut awaiting_reads,
                    event_reads,
                );
                // This batch's collects become next batch's carry. Unknown
                // tickets (shed/dropped/double-collect) decline softly.
                for (ticket, reply) in pending_collects {
                    if fault_off || user_off {
                        thread_stats.failed_other.fetch_add(1, Ordering::SeqCst);
                        fault_off = true;
                        thread_fault.store(true, Ordering::SeqCst);
                        thread_enabled.store(false, Ordering::SeqCst);
                        drop(reply.send(Err("provider disabled".to_string())));
                        continue;
                    }
                    if let Some((buffer, volume)) = pending_tickets.remove(&ticket) {
                        carry_collects.push((buffer, volume, reply));
                    } else {
                        thread_stats.shed_async.fetch_add(1, Ordering::SeqCst);
                        drop(reply.send(Err("declined: unknown async ticket".to_string())));
                    }
                }
                if mode == ProviderMode::Auto && !auto_calibrated && warmup_queue.is_empty() {
                    let samples = thread_stats.service_samples.load(Ordering::SeqCst);
                    if samples >= 16 {
                        auto_calibrated = true;
                        let ewma_ms = f64::from(
                            u32::try_from(thread_stats.service_ewma_ns.load(Ordering::SeqCst))
                                .unwrap_or(u32::MAX),
                        ) / 1_000_000.0;
                        let (gain, _) = combined_gain_estimate(
                            host_t_ms,
                            host_d_ms,
                            host_eff_cores,
                            ewma_ms.max(0.01),
                        );
                        if gain < 1.08 {
                            auto_disabled = true;
                            thread_enabled.store(false, Ordering::SeqCst);
                            eprintln!(
                                "[wgoCL] auto-calibration: service EWMA {ewma_ms:.2}ms predicted gain {gain:.2}x < 1.08x — GPU lane off (CPU path)"
                            );
                        }
                    }
                }
                // Governor accounting (Phase 11.7): busy time + batch EWMA.
                let exec_sample =
                    u64::try_from(exec_started.elapsed().as_nanos()).unwrap_or(u64::MAX);
                thread_stats
                    .exec_ns_total
                    .fetch_add(exec_sample, Ordering::SeqCst);
                let prev_ewma = thread_stats.ewma_batch_ns.load(Ordering::SeqCst);
                let new_ewma = if prev_ewma == 0 {
                    exec_sample
                } else if exec_sample > prev_ewma {
                    prev_ewma.saturating_add(exec_sample.saturating_sub(prev_ewma) / 5)
                } else {
                    prev_ewma.saturating_sub(prev_ewma.saturating_sub(exec_sample) / 5)
                };
                thread_stats.ewma_batch_ns.store(new_ewma, Ordering::SeqCst);
                // Runtime guard latch (Phase 13.3): in Force mode, sustained
                // service far above CPU cost disables the lane (soft shed,
                // never below-CPU throughput by policy). Auto mode sheds
                // per-request instead; this latch is the Force safety net.
                if mode != ProviderMode::Off
                    && guard_mode != GuardMode::Off
                    && !guard_tripped
                    && thread_stats.batches.load(Ordering::SeqCst) >= 1000
                    && thread_stats.batches.load(Ordering::SeqCst) % 200 == 0
                {
                    let service_ms = f64::from(
                        u32::try_from(thread_stats.service_ewma_ns.load(Ordering::SeqCst))
                            .unwrap_or(u32::MAX),
                    ) / 1_000_000.0;
                    let cpu_cost_ms = loaded_cpu_cost(&thread_stats).unwrap_or(cpu_cost_ms);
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
                }
                thread_stats.batches.fetch_add(1, Ordering::SeqCst);
                if let Some(active) = session.as_ref() {
                    thread_stats
                        .created_buffers
                        .store(active.created_buffers, Ordering::SeqCst);
                    thread_stats
                        .cache_load_hits
                        .store(active.cache_load_hits, Ordering::SeqCst);
                    thread_stats
                        .cache_builds
                        .store(active.cache_builds, Ordering::SeqCst);
                    thread_stats
                        .cache_corrupt
                        .store(active.cache_corrupt, Ordering::SeqCst);
                    thread_stats
                        .pool_hits
                        .store(active.pool_hits, Ordering::SeqCst);
                    thread_stats.fill_ns.store(
                        u64::try_from(active.fill_ns).unwrap_or(u64::MAX),
                        Ordering::SeqCst,
                    );
                    thread_stats.kernel_ns.store(
                        u64::try_from(active.kernel_ns).unwrap_or(u64::MAX),
                        Ordering::SeqCst,
                    );
                    thread_stats
                        .launches
                        .store(active.launches, Ordering::SeqCst);
                    thread_stats.transfer_ns_total.store(
                        u64::try_from(active.transfer_ns).unwrap_or(u64::MAX),
                        Ordering::SeqCst,
                    );
                    thread_stats.transfer_bytes_total.store(
                        u64::try_from(active.transfer_bytes).unwrap_or(u64::MAX),
                        Ordering::SeqCst,
                    );
                    if let Ok(mut map) = thread_stats.kernel_stats.lock() {
                        map.clone_from(&active.kernel_stats);
                    }
                }
                thread_stats.pending_async.store(
                    u64::try_from(pending_tickets.len()).unwrap_or(u64::MAX),
                    Ordering::SeqCst,
                );
                if profiling
                    && !first_served_printed
                    && thread_stats.served.load(Ordering::SeqCst) > 0
                {
                    first_served_printed = true;
                    eprintln!(
                        "[wgoCL-timing] first served volume after {:?} (programs ready: {} graphs)",
                        loop_started.elapsed(),
                        ready_graphs.len()
                    );
                }
                if shutdown {
                    // Flush carried collects before exiting (replies must
                    // not be dropped for well-behaved shutdowns).
                    fault_off = execute_carry_collects(
                        &mut session,
                        &mut carry_collects,
                        fault_off,
                        user_off,
                        &thread_stats,
                        &thread_fault,
                        &thread_enabled,
                        &mut awaiting_reads,
                        event_reads,
                    );
                    poll_awaiting_reads(
                        &mut session,
                        &mut awaiting_reads,
                        fault_off,
                        user_off,
                        &thread_stats,
                        &thread_fault,
                        &thread_enabled,
                    );
                    break;
                }
            }
            // Shutdown: let queued work (including non-blocking writes
            // referencing session staging) finish before buffers/staging
            // are dropped with the session.
            if let Some(active) = session.as_mut() {
                drop(active.finish());
                active.staging.clear();
            }
            carry_collects.clear();
            if !awaiting_reads.is_empty() {
                // Queue was finished above: every read event is complete;
                // reply (senders may be gone — drops are ignored).
                for item in awaiting_reads.drain(..) {
                    let values = graph::bytes_to_values(&item.host);
                    drop(item.reply.send(Ok(values)));
                }
            }
            pending_tickets.clear();
        }));
        if body_result.is_err() {
            eprintln!("[wgoCL] dispatcher thread panicked — lane disabled, clients decline");
            panic_fault.store(true, std::sync::atomic::Ordering::SeqCst);
        }
    });
    Provider {
        tx,
        stats,
        options: provider_options,
        device_label: provider_label,
        user_enabled,
        fault_disabled,
        timeout,
        max_wait,
        route_maxq,
        cpu_cost_ms_cfg: cpu_cost_ms,
        next_ticket: std::sync::atomic::AtomicU64::new(0),
        join: Some(join),
    }
}

type SegmentedRun = Vec<(
    Arc<GraphDump>,
    usize,
    VolumeSpec,
    crate::graph::WorldFieldFn,
    Reply,
)>;

/// Fold one segmented service sample (ns) into the EWMA. The first
/// 64 samples are counted but not folded (cold-compile contamination
/// would poison both the governor and the Auto calibrator).
fn update_service_ewma(thread_stats: &SessionStats, sample_ns: u128) {
    let seen = thread_stats
        .service_samples
        .fetch_add(1, Ordering::SeqCst)
        .saturating_add(1);
    if seen <= 64 {
        return;
    }
    let sample = u64::try_from(sample_ns).unwrap_or(u64::MAX);
    let prev = thread_stats.service_ewma_ns.load(Ordering::SeqCst);
    let new = if prev == 0 {
        sample
    } else if sample > prev {
        prev.saturating_add(sample.saturating_sub(prev) / 5)
    } else {
        prev.saturating_sub(prev.saturating_sub(sample) / 5)
    };
    thread_stats.service_ewma_ns.store(new, Ordering::SeqCst);
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "dispatcher execution state bundle; grouped segmented execution in one thread body"
)]
fn execute_segmented_run(
    session: &mut Option<Session>,
    run: &SegmentedRun,
    options: &str,
    fault_off: bool,
    user_off: bool,
    thread_stats: &SessionStats,
    thread_fault: &AtomicBool,
    thread_enabled: &AtomicBool,
    ready_graphs: &mut std::collections::HashSet<(usize, usize)>,
    preload_requested: &std::collections::HashSet<(usize, usize)>,
    auto_disabled: bool,
    mode: ProviderMode,
    cpu_cost_ms: f64,
) -> bool {
    let mut faulted = fault_off;
    // Group consecutive items by (dump identity, root, volume shape,
    // world-field identity). Chunk position (`minimum`) may differ per
    // item; each item still carries its own full volume spec.
    let mut index = 0usize;
    while index < run.len() {
        let Some((dump0, root0, volume0, world0, _)) = run.get(index) else {
            break;
        };
        let mut end = index.saturating_add(1);
        while end < run.len() {
            let Some((dump_n, root_n, volume_n, world_n, _)) = run.get(end) else {
                break;
            };
            if Arc::ptr_eq(dump0, dump_n)
                && root_n == root0
                && volume_n.sizes == volume0.sizes
                && volume_n.steps == volume0.steps
                && Arc::ptr_eq(world0, world_n)
            {
                end = end.saturating_add(1);
            } else {
                break;
            }
        }
        let Some(group) = run.get(index..end) else {
            break;
        };
        // Phase 12b readiness/governor pre-checks: soft declines go to
        // CPU on the caller; never queued behind unbuilt programs.
        let graph_key = (std::ptr::from_ref(&**dump0).addr(), *root0);
        let service_over_cpu = mode == ProviderMode::Auto
            && f64::from(
                u32::try_from(thread_stats.service_ewma_ns.load(Ordering::SeqCst))
                    .unwrap_or(u32::MAX),
            ) / 1_000_000.0
                > cpu_cost_ms;
        let not_ready =
            preload_requested.contains(&graph_key) && !ready_graphs.contains(&graph_key);
        if auto_disabled || not_ready || service_over_cpu {
            let (message, counter): (&str, &std::sync::atomic::AtomicU64) = if auto_disabled {
                ("declined: auto_off", &thread_stats.shed_sync)
            } else if not_ready {
                ("declined: not_ready", &thread_stats.declined_not_ready)
            } else {
                ("declined: shed_by_governor", &thread_stats.shed_sync)
            };
            counter.fetch_add(
                u64::try_from(group.len()).unwrap_or(u64::MAX),
                Ordering::SeqCst,
            );
            for (_, _, _, _, reply) in group {
                drop(reply.send(Err(message.to_string())));
            }
        } else if fault_off || user_off {
            for (_, _, volume, _, reply) in group {
                thread_stats.failed_other.fetch_add(1, Ordering::SeqCst);
                drop(reply.send(Err("provider disabled".to_string())));
                let _ = volume;
            }
        } else if let Some(active) = session.as_mut() {
            if group.len() == 1 {
                let Some((_, _, _, _, reply)) = group.first() else {
                    break;
                };
                let Some((dump, root, volume, world_field, _)) = group.first() else {
                    index = end;
                    continue;
                };
                let started = Instant::now();
                let result = graph::eval_segmented_mono(
                    active,
                    dump,
                    *root,
                    volume,
                    options,
                    &**world_field,
                )
                .map_err(|e| e.to_string());
                if result.is_ok() {
                    update_service_ewma(thread_stats, started.elapsed().as_nanos());
                    ready_graphs.insert(graph_key);
                }
                if result.is_ok() {
                    thread_stats.served.fetch_add(1, Ordering::SeqCst);
                    thread_stats.points_total.fetch_add(
                        u64::try_from(volume.size()).unwrap_or(u64::MAX),
                        Ordering::SeqCst,
                    );
                } else {
                    faulted = true;
                    thread_stats.failed_other.fetch_add(1, Ordering::SeqCst);
                    thread_fault.store(true, Ordering::SeqCst);
                    thread_enabled.store(false, Ordering::SeqCst);
                }
                drop(reply.send(result));
            } else {
                // Deferred-readback bursts (Phase 11.3): enqueue up to
                // 32 items' segment chains first, then read back in
                // order. The in-order queue keeps the device fed across
                // chunk boundaries; non-blocking-write staging stays
                // retained until the burst's first readback completes.
                let mut burst_start = 0usize;
                let burst_started = Instant::now();
                let mut burst_served = 0usize;
                while burst_start < group.len() {
                    let burst_end = burst_start.saturating_add(32).min(group.len());
                    let Some(burst) = group.get(burst_start..burst_end) else {
                        break;
                    };
                    let mut buffers: Vec<crate::exec::Buffer> = Vec::with_capacity(burst.len());
                    let mut enqueue_error: Option<String> = None;
                    for (dump, root, volume, world_field, _) in burst {
                        match graph::eval_segmented_mono_enqueue(
                            active,
                            dump,
                            *root,
                            volume,
                            options,
                            &**world_field,
                        ) {
                            Ok(buffer) => buffers.push(buffer),
                            Err(e) => {
                                enqueue_error = Some(e.to_string());
                                break;
                            }
                        }
                    }
                    if let Some(message) = enqueue_error {
                        faulted = true;
                        thread_stats.failed_other.fetch_add(
                            u64::try_from(burst.len()).unwrap_or(u64::MAX),
                            Ordering::SeqCst,
                        );
                        thread_fault.store(true, Ordering::SeqCst);
                        thread_enabled.store(false, Ordering::SeqCst);
                        graph::abort_mono_buffers(active, buffers);
                        for (_, _, _, _, reply) in burst {
                            drop(reply.send(Err(message.clone())));
                        }
                    } else {
                        let mut buffers_iter = buffers.into_iter();
                        let mut position = 0usize;
                        for (_, _, volume, _, reply) in burst {
                            let Some(buffer) = buffers_iter.next() else {
                                break;
                            };
                            match graph::readback_mono_buffer(active, buffer, volume) {
                                Ok(values) => {
                                    burst_served = burst_served.saturating_add(1);
                                    thread_stats.served.fetch_add(1, Ordering::SeqCst);
                                    thread_stats.points_total.fetch_add(
                                        u64::try_from(volume.size()).unwrap_or(u64::MAX),
                                        Ordering::SeqCst,
                                    );
                                    drop(reply.send(Ok(values)));
                                }
                                Err(e) => {
                                    faulted = true;
                                    let message = e.to_string();
                                    let remaining_count =
                                        burst.len().saturating_sub(position).saturating_sub(1);
                                    thread_stats.failed_other.fetch_add(
                                        u64::try_from(remaining_count.saturating_add(1))
                                            .unwrap_or(u64::MAX),
                                        Ordering::SeqCst,
                                    );
                                    thread_fault.store(true, Ordering::SeqCst);
                                    thread_enabled.store(false, Ordering::SeqCst);
                                    let remaining: Vec<crate::exec::Buffer> =
                                        buffers_iter.collect();
                                    graph::abort_mono_buffers(active, remaining);
                                    drop(reply.send(Err(message.clone())));
                                    if let Some(rest) = burst.get(position.saturating_add(1)..) {
                                        for (_, _, _, _, rest_reply) in rest {
                                            drop(rest_reply.send(Err(message.clone())));
                                        }
                                    }
                                    break;
                                }
                            }
                            position = position.saturating_add(1);
                        }
                    }
                    burst_start = burst_end;
                }
                if burst_served > 0 {
                    ready_graphs.insert(graph_key);
                    let per_item = burst_started
                        .elapsed()
                        .as_nanos()
                        .checked_div(u128::try_from(burst_served).unwrap_or(1))
                        .unwrap_or(0);
                    update_service_ewma(thread_stats, per_item);
                }
            }
        } else {
            faulted = true;
            for (_, _, _, _, reply) in group {
                drop(reply.send(Err("session unavailable".to_string())));
            }
        }
        index = end;
    }
    faulted
}

fn request_points(request: &Request) -> usize {
    match request {
        Request::Leaves { points, .. } => points.len(),
        Request::Segmented { volume, .. } | Request::SegmentedAsync { volume, .. } => volume.size(),
        Request::SegmentedBatched { volumes, .. } => volumes.iter().map(VolumeSpec::size).sum(),
        _ => 0,
    }
}

type SegmentedAsyncRun = Vec<(
    Arc<GraphDump>,
    usize,
    VolumeSpec,
    crate::graph::WorldFieldFn,
    u64,
)>;

/// Pending async chains cap: submissions beyond this are dropped
/// (their tickets fail at collect time).
const MAX_PENDING_ASYNC: usize = 256;

type CarryCollects = Vec<(crate::exec::Buffer, VolumeSpec, Reply)>;

/// Execute carried collect readbacks (Phase 11.7). Returns the
/// (possibly newly set) fault state.
#[expect(
    clippy::too_many_arguments,
    reason = "dispatcher execution state bundle"
)]
fn execute_carry_collects(
    session: &mut Option<Session>,
    carry: &mut CarryCollects,
    fault_off: bool,
    user_off: bool,
    thread_stats: &SessionStats,
    thread_fault: &AtomicBool,
    thread_enabled: &AtomicBool,
    awaiting: &mut Vec<AwaitingRead>,
    event_reads: bool,
) -> bool {
    if event_reads {
        return issue_carry_reads(
            session,
            carry,
            awaiting,
            fault_off,
            user_off,
            thread_stats,
            thread_fault,
            thread_enabled,
        );
    }
    let mut faulted = fault_off;
    let items = std::mem::take(carry);
    for (buffer, volume, reply) in items {
        let volume_size = volume.size();
        let result = if faulted || user_off {
            // Return the buffer to the pool unread.
            if let Some(active) = session.as_mut() {
                active.release_buffer(crate::ffi::CL_MEM_READ_WRITE, buffer);
            }
            Err("provider disabled".to_string())
        } else if let Some(active) = session.as_mut() {
            graph::readback_mono_buffer(active, buffer, &volume).map_err(|e| e.to_string())
        } else {
            Err("session unavailable".to_string())
        };
        if result.is_ok() {
            thread_stats.served.fetch_add(1, Ordering::SeqCst);
            thread_stats.points_total.fetch_add(
                u64::try_from(volume_size).unwrap_or(u64::MAX),
                Ordering::SeqCst,
            );
        } else {
            thread_stats.failed_other.fetch_add(1, Ordering::SeqCst);
            faulted = true;
            thread_fault.store(true, Ordering::SeqCst);
            thread_enabled.store(false, Ordering::SeqCst);
        }
        drop(reply.send(result));
    }
    faulted
}

/// One issued non-blocking readback awaiting its event (Phase 13.2).
struct AwaitingRead {
    volume: VolumeSpec,
    reply: Reply,
    host: Vec<u8>,
    event: crate::exec::Event,
    buffer: crate::exec::Buffer,
    submitted: Instant,
    /// Session staging bytes this read's writes depend on; freed
    /// with the entry at completion (never cleared globally while
    /// later writes may still be in flight).
    #[expect(
        dead_code,
        reason = "held alive until the read event completes; dropped with the entry"
    )]
    staging: Vec<Vec<u8>>,
}

/// Issue NB reads for carried collects (never blocks on device waits).
#[expect(
    clippy::too_many_arguments,
    reason = "dispatcher execution state bundle"
)]
fn issue_carry_reads(
    session: &mut Option<Session>,
    carry: &mut CarryCollects,
    awaiting: &mut Vec<AwaitingRead>,
    fault_off: bool,
    user_off: bool,
    thread_stats: &SessionStats,
    thread_fault: &AtomicBool,
    thread_enabled: &AtomicBool,
) -> bool {
    let mut faulted = fault_off;
    let items = std::mem::take(carry);
    for (buffer, volume, reply) in items {
        if faulted || user_off {
            if let Some(active) = session.as_mut() {
                active.release_buffer(crate::ffi::CL_MEM_READ_WRITE, buffer);
            }
            thread_stats.failed_other.fetch_add(1, Ordering::SeqCst);
            faulted = true;
            thread_fault.store(true, Ordering::SeqCst);
            thread_enabled.store(false, Ordering::SeqCst);
            drop(reply.send(Err("provider disabled".to_string())));
            continue;
        }
        let Some(active) = session.as_mut() else {
            thread_stats.failed_other.fetch_add(1, Ordering::SeqCst);
            faulted = true;
            drop(reply.send(Err("session unavailable".to_string())));
            continue;
        };
        if awaiting.len() >= 256 {
            // Backpressure: too many reads in flight — fall back to a
            // blocking readback for this item (bounds memory).
            let result =
                graph::readback_mono_buffer(active, buffer, &volume).map_err(|e| e.to_string());
            if result.is_ok() {
                thread_stats.served.fetch_add(1, Ordering::SeqCst);
                thread_stats.points_total.fetch_add(
                    u64::try_from(volume.size()).unwrap_or(u64::MAX),
                    Ordering::SeqCst,
                );
            } else {
                thread_stats.failed_other.fetch_add(1, Ordering::SeqCst);
                faulted = true;
                thread_fault.store(true, Ordering::SeqCst);
                thread_enabled.store(false, Ordering::SeqCst);
            }
            drop(reply.send(result));
            continue;
        }
        let mut host = vec![0u8; volume.size().checked_mul(4).unwrap_or(0)];
        let symbols = *active.symbols();
        match crate::exec::enqueue_read_nb(&symbols, active.queue(), &buffer, &mut host) {
            Ok(event) => {
                awaiting.push(AwaitingRead {
                    volume,
                    reply,
                    host,
                    event,
                    buffer,
                    submitted: Instant::now(),
                    staging: std::mem::take(&mut active.staging),
                });
            }
            Err(e) => {
                active.release_buffer(crate::ffi::CL_MEM_READ_WRITE, buffer);
                thread_stats.failed_other.fetch_add(1, Ordering::SeqCst);
                faulted = true;
                thread_fault.store(true, Ordering::SeqCst);
                thread_enabled.store(false, Ordering::SeqCst);
                drop(reply.send(Err(e.to_string())));
            }
        }
    }
    let _ = poll_awaiting_reads(
        session,
        awaiting,
        faulted,
        user_off,
        thread_stats,
        thread_fault,
        thread_enabled,
    );
    faulted
}

/// Reply to collects whose read events have completed; keeps the
/// rest awaiting. Returns the (possibly newly set) fault state.
fn poll_awaiting_reads(
    session: &mut Option<Session>,
    awaiting: &mut Vec<AwaitingRead>,
    fault_off: bool,
    user_off: bool,
    thread_stats: &SessionStats,
    thread_fault: &AtomicBool,
    thread_enabled: &AtomicBool,
) -> bool {
    let mut faulted = fault_off;
    if awaiting.is_empty() {
        return faulted;
    }
    let Some(active) = session.as_mut() else {
        return faulted;
    };
    let symbols = *active.symbols();
    let mut index = 0usize;
    let mut completed_any = false;
    while index < awaiting.len() {
        let Some(item) = awaiting.get(index) else {
            break;
        };
        if crate::exec::event_complete(&symbols, &item.event) {
            let item = awaiting.swap_remove(index);
            completed_any = true;
            let volume_size = item.volume.size();
            let duration_ns = item.submitted.elapsed().as_nanos();
            active.transfer_ns = active.transfer_ns.saturating_add(duration_ns);
            active.transfer_bytes = active
                .transfer_bytes
                .saturating_add(u128::try_from(item.host.len()).unwrap_or(u128::MAX));
            active.release_buffer(crate::ffi::CL_MEM_READ_WRITE, item.buffer);
            let values = graph::bytes_to_values(&item.host);
            if faulted || user_off {
                faulted = true;
                drop(item.reply.send(Err("provider disabled".to_string())));
            } else {
                thread_stats.served.fetch_add(1, Ordering::SeqCst);
                thread_stats.points_total.fetch_add(
                    u64::try_from(volume_size).unwrap_or(u64::MAX),
                    Ordering::SeqCst,
                );
                update_service_ewma(thread_stats, duration_ns);
                drop(item.reply.send(Ok(values)));
            }
            let _ = (thread_fault, thread_enabled);
            continue;
        }
        index = index.saturating_add(1);
    }
    if completed_any {
        active.drain_profiling_events();
    }
    faulted
}

#[expect(
    clippy::too_many_arguments,
    reason = "dispatcher execution state bundle"
)]
fn execute_async_run(
    session: &mut Option<Session>,
    pending_tickets: &mut std::collections::HashMap<u64, (crate::exec::Buffer, VolumeSpec)>,
    run: &SegmentedAsyncRun,
    options: &str,
    fault_off: bool,
    user_off: bool,
    thread_stats: &SessionStats,
    thread_fault: &AtomicBool,
    thread_enabled: &AtomicBool,
    ready_graphs: &mut std::collections::HashSet<(usize, usize)>,
    preload_requested: &std::collections::HashSet<(usize, usize)>,
    auto_disabled: bool,
    duty_state: &mut (Instant, u64),
    render_duty: f64,
) -> bool {
    let mut faulted = fault_off;
    // Render duty-cycle cap (Phase 17 B3): shed async prefetches when
    // async execution consumed more than render_duty of the last
    // window. Sync fills are never duty-shed.
    let duty_started = Instant::now();
    if render_duty < 1.0 {
        let (window_start, async_ns) = duty_state;
        let elapsed = window_start.elapsed();
        if elapsed >= Duration::from_secs(1) {
            *window_start = duty_started;
            *async_ns = 0;
        } else {
            #[expect(
                clippy::cast_sign_loss,
                clippy::cast_possible_truncation,
                clippy::as_conversions,
                reason = "duty permille from a clamped 0.0-1.0 config value"
            )]
            let permille = (render_duty * 1000.0) as u128;
            let budget_ns = elapsed.as_nanos().saturating_mul(permille) / 1000;
            if u128::from(*async_ns) > budget_ns {
                thread_stats.shed_async.fetch_add(
                    u64::try_from(run.len()).unwrap_or(u64::MAX),
                    Ordering::SeqCst,
                );
                return faulted;
            }
        }
    }
    // Governor shed (Phase 11.7): when recent batch execution is slow
    // (device saturated or dispatcher starved) beyond warmup and a
    // real backlog exists, drop prefetches to the CPU lane instead of
    // queueing deeper. Dropped tickets decline softly at collect.
    // Sync fills are never shed.
    let shed = thread_stats.batches.load(Ordering::SeqCst) >= 20
        && thread_stats.ewma_batch_ns.load(Ordering::SeqCst) > 25_000_000
        && pending_tickets.len() >= 32;
    for (dump, root, volume, world_field, ticket) in run {
        if shed {
            thread_stats.shed_async.fetch_add(1, Ordering::SeqCst);
            continue;
        }
        if fault_off || user_off {
            thread_stats.failed_other.fetch_add(1, Ordering::SeqCst);
            continue;
        }
        let async_key = (std::ptr::from_ref(&**dump).addr(), *root);
        if auto_disabled
            || (preload_requested.contains(&async_key) && !ready_graphs.contains(&async_key))
        {
            thread_stats
                .declined_not_ready
                .fetch_add(1, Ordering::SeqCst);
            continue;
        }
        if pending_tickets.len() >= MAX_PENDING_ASYNC {
            continue;
        }
        let Some(active) = session.as_mut() else {
            faulted = true;
            continue;
        };
        match graph::eval_segmented_mono_enqueue(
            active,
            dump,
            *root,
            volume,
            options,
            &**world_field,
        ) {
            Ok(buffer) => {
                ready_graphs.insert(async_key);
                pending_tickets.insert(*ticket, (buffer, *volume));
            }
            Err(_e) => {
                faulted = true;
                thread_stats.failed_other.fetch_add(1, Ordering::SeqCst);
                thread_fault.store(true, Ordering::SeqCst);
                thread_enabled.store(false, Ordering::SeqCst);
            }
        }
    }
    duty_state.1 = duty_state
        .1
        .saturating_add(u64::try_from(duty_started.elapsed().as_nanos()).unwrap_or(u64::MAX));
    faulted
}

fn batch_points(batch: &[Request]) -> usize {
    batch.iter().map(request_points).sum()
}

impl Provider {
    /// Calibrate: enable only if dispatcher leaves throughput beats the CPU
    /// reference by the D3 threshold (≥1.08×) on the sample domain.
    /// Returns the measured speedup.
    ///
    /// # Errors
    /// [`SubmitError::Failed`] if the calibration eval itself fails.
    pub fn calibrate(
        &self,
        points: &[[f64; 3]],
        xz_scale: f64,
        y_scale: f64,
        octaves: &[OctaveParams],
    ) -> std::result::Result<f64, SubmitError> {
        let started = std::time::Instant::now();
        let cpu_reduced: Vec<_> = points
            .iter()
            .flat_map(|raw| {
                octaves
                    .iter()
                    .map(move |oct| crate::leaves::reduce_point(*raw, xz_scale, y_scale, oct))
            })
            .collect();
        let _ = crate::leaves::eval_reference(&cpu_reduced, octaves)
            .map_err(|e| SubmitError::Failed(e.to_string()))?;
        let cpu_time = started.elapsed();
        let started = std::time::Instant::now();
        let was_enabled = self.is_enabled();
        if !was_enabled && !self.set_enabled(true) {
            return Ok(0.0);
        }
        let result = self.try_eval_leaves(points, xz_scale, y_scale, octaves);
        let gpu_time = started.elapsed();
        let values = result?;
        let _ = values;
        let speedup = if gpu_time.as_secs_f64() > 0.0 {
            cpu_time.as_secs_f64() / gpu_time.as_secs_f64()
        } else {
            0.0
        };
        if speedup < 1.08 && self.set_enabled(false) {
            return Ok(0.0);
        }
        Ok(speedup)
    }

    /// Measure steady-state segmented service time g (ms per chunk,
    /// single-client sync path, programs cached after warmup).
    ///
    /// # Errors
    /// Propagates [`SubmitError`] from the measurement evals.
    pub fn measure_segmented_service(
        &self,
        dump: &Arc<GraphDump>,
        root: usize,
        volume: &VolumeSpec,
        world_field: &crate::graph::WorldFieldFn,
        reps: usize,
    ) -> std::result::Result<f64, SubmitError> {
        let reps = reps.max(1);
        // Warmup + timed reps go through the async path so the sync
        // governor shed (Auto mode) cannot distort the measurement.
        let warmup_ticket = self.try_submit_segmented_async(
            Arc::clone(dump),
            root,
            volume,
            Arc::clone(world_field),
        )?;
        let _ = self.collect_segmented_async(warmup_ticket)?;
        let started = std::time::Instant::now();
        for _ in 0..reps {
            let ticket = self.try_submit_segmented_async(
                Arc::clone(dump),
                root,
                volume,
                Arc::clone(world_field),
            )?;
            let _ = self.collect_segmented_async(ticket)?;
        }
        let reps_f = f64::from(u32::try_from(reps).unwrap_or(u32::MAX));
        Ok(started.elapsed().as_secs_f64() * 1000.0 / reps_f)
    }

    /// Combined CPU+GPU calibration (Phase 11.7): measures segmented
    /// service time on this device and evaluates
    /// [`combined_gain_estimate`] with host-supplied production costs
    /// (`t_ms` total CPU ms/chunk, `d_ms` removable density ms/chunk,
    /// `eff_cores` effective parallel cores). Returns
    /// `(g_ms, best_gain, best_gpu_fraction)`.
    ///
    /// # Errors
    /// Propagates [`SubmitError`] from the measurement evals.
    #[expect(
        clippy::too_many_arguments,
        reason = "calibration inputs: graph handle plus host-measured cost model"
    )]
    pub fn calibrate_segmented(
        &self,
        dump: &Arc<GraphDump>,
        root: usize,
        volume: &VolumeSpec,
        world_field: &crate::graph::WorldFieldFn,
        t_ms: f64,
        d_ms: f64,
        eff_cores: f64,
    ) -> std::result::Result<(f64, f64, f64), SubmitError> {
        let g_ms = self.measure_segmented_service(dump, root, volume, world_field, 8)?;
        let (gain, best_f) = combined_gain_estimate(t_ms, d_ms, eff_cores, g_ms);
        Ok((g_ms, gain, best_f))
    }
}

/// Atomically check the route gate and reserve a queue slot.
fn reserve_sync_queue_slot(
    queue_depth: &std::sync::atomic::AtomicI64,
    route_maxq: f64,
    service_ms: f64,
    cpu_ms: f64,
) -> bool {
    let mut current = queue_depth.load(Ordering::SeqCst);
    loop {
        #[allow(
            clippy::cast_precision_loss,
            clippy::as_conversions,
            reason = "preserve the existing f64 queue gate arithmetic"
        )]
        let depth = i64::max(current, 0) as f64;
        if service_ms > 0.0 && depth * service_ms > route_maxq * cpu_ms {
            return false;
        }
        let Some(next) = current.checked_add(1) else {
            return false;
        };
        match queue_depth.compare_exchange_weak(current, next, Ordering::SeqCst, Ordering::SeqCst) {
            Ok(_) => return true,
            Err(observed) => current = observed,
        }
    }
}

/// Combined CPU+GPU throughput model (Phase 11.7): with fraction `f`
/// of chunks served by the GPU, throughput is bounded by CPU work
/// (`eff_cores*1000/(t - f*d)` chunks/s) and by GPU service
/// (`(1000/g)/f` chunks/s). Returns the best `(gain, f)` over
/// `f ∈ [0, 1]` (gain 1.0 at f=0). Degenerate inputs return `(0, 0)`.
///
/// All inputs are measured host/device quantities; the model ignores
/// dispatcher turnaround latency and therefore overestimates gain
/// under worker-pattern load (reconciled in the Phase 11 report).
#[must_use]
/// Host-measured CPU cost (ms) pushed via `Provider::set_cpu_cost_ms`.
fn loaded_cpu_cost(stats: &SessionStats) -> Option<f64> {
    let bits = stats.cpu_cost_ms_bits.load(Ordering::SeqCst);
    if bits == 0 {
        return None;
    }
    let ms = f64::from_bits(bits);
    if ms.is_finite() && ms > 0.0 {
        Some(ms)
    } else {
        None
    }
}

#[must_use]
pub fn combined_gain_estimate(t_ms: f64, d_ms: f64, eff_cores: f64, g_ms: f64) -> (f64, f64) {
    if !t_ms.is_finite()
        || t_ms <= 0.0
        || !eff_cores.is_finite()
        || eff_cores <= 0.0
        || !g_ms.is_finite()
        || g_ms <= 0.0
        || !d_ms.is_finite()
        || d_ms < 0.0
    {
        return (0.0, 0.0);
    }
    let cpu_only = eff_cores * 1000.0 / t_ms;
    let mut best_gain = 1.0f64;
    let mut best_f = 0.0f64;
    for step in 0..=100u32 {
        let f = f64::from(step) / 100.0;
        let denom = t_ms - f * d_ms;
        if denom <= 0.0 {
            continue;
        }
        let cpu_bound = eff_cores * 1000.0 / denom;
        let gpu_bound = if f > 0.0 {
            (1000.0 / g_ms) / f
        } else {
            f64::INFINITY
        };
        let gain = cpu_bound.min(gpu_bound) / cpu_only;
        if gain > best_gain {
            best_gain = gain;
            best_f = f;
        }
    }
    (best_gain, best_f)
}

#[cfg(test)]
mod tests {
    use super::combined_gain_estimate;
    use super::{reserve_sync_queue_slot, resolve_guard, GuardMode, ProviderMode};
    use std::sync::atomic::{AtomicI64, Ordering};

    #[test]
    fn model_synthetic_saturation_gain() {
        // Phase 11.2 synthetic inputs: T=7.62ms, d=3.39ms, 6.14 eff
        // cores, g=1.64ms (segbench saturation) -> gain ~1.3 at f~0.55.
        let (gain, f) = combined_gain_estimate(7.62, 3.39, 6.14, 1.64);
        assert!(
            (1.25..=1.45).contains(&gain),
            "expected gain ~1.3, got {gain}"
        );
        assert!((0.40..=0.65).contains(&f), "expected f ~0.55, got {f}");
    }

    #[test]
    fn model_bench_effective_gain_low() {
        // Bench-pattern effective g (turnaround-inclusive, ~3.6ms):
        // model gain collapses toward ~1.15.
        let (gain, _) = combined_gain_estimate(7.62, 3.39, 6.14, 3.6);
        assert!(gain > 1.05 && gain < 1.20, "expected ~1.15, got {gain}");
    }

    #[test]
    fn model_useless_gpu_gain_one() {
        let (gain, f) = combined_gain_estimate(7.62, 3.39, 6.14, 100.0);
        assert!(gain < 1.01, "expected ~no gain, got {gain}");
        assert!(f <= 0.05, "expected tiny f, got {f}");
    }

    #[test]
    fn guard_defaults_force_warns_auto_sheds() {
        // No env manipulation (crate forbids unsafe env mutation in
        // tests); WGOCL_GUARD override is verified end-to-end in the
        // Phase 15 game runs (force warns instead of shedding).
        assert_eq!(
            resolve_guard(ProviderMode::Force, None),
            GuardMode::Warn,
            "force means force: warn, never shed by default"
        );
        assert_eq!(resolve_guard(ProviderMode::Auto, None), GuardMode::Shed);
        assert_eq!(
            resolve_guard(ProviderMode::Force, Some(GuardMode::Shed)),
            GuardMode::Shed,
            "explicit config beats mode default"
        );
        assert_eq!(
            resolve_guard(ProviderMode::Auto, Some(GuardMode::Off)),
            GuardMode::Off
        );
    }

    #[test]
    fn model_degenerate_inputs() {
        assert_eq!(combined_gain_estimate(0.0, 3.39, 6.14, 1.64), (0.0, 0.0));
        assert_eq!(combined_gain_estimate(7.62, 3.39, 6.14, 0.0), (0.0, 0.0));
        assert_eq!(combined_gain_estimate(7.62, -1.0, 6.14, 1.64), (0.0, 0.0));
    }

    #[test]
    fn queue_admission_reserves_capacity_atomically() {
        let depth = std::sync::Arc::new(AtomicI64::new(0));
        let gate = std::sync::Arc::new(std::sync::Barrier::new(17));
        let mut workers = Vec::new();
        for _ in 0..16 {
            let depth = std::sync::Arc::clone(&depth);
            let gate = std::sync::Arc::clone(&gate);
            workers.push(std::thread::spawn(move || {
                gate.wait();
                reserve_sync_queue_slot(&depth, 2.0, 1.0, 1.0)
            }));
        }
        gate.wait();
        let admitted = workers
            .into_iter()
            .map(|worker| worker.join().unwrap_or(false))
            .filter(|accepted| *accepted)
            .count();

        assert_eq!(admitted, 3);
        assert_eq!(depth.load(Ordering::SeqCst), 3);
    }
}
