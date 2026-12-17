//! `/pregen`, Horizon's own command: generate, light and save every chunk of a
//! square or a circle ahead of the players (docs/pregeneration.md). The task
//! lives on the server and hands its band to the level's streaming, whose
//! workers do the work; chunks behind the band unload and are saved as any
//! chunk the players leave.
use super::{CommandError, Context, Dim, Game, R};
use horizon_client::{
    lan::data::component_nbt,
    pregen::{Pregen, Shape},
    text::{self, Text},
};
use horizon_protocol::packets::play::{self, Clientbound as C};
use std::time::{Duration, Instant};

/// How often the progress is reported.
const REPORT_EVERY: Duration = Duration::from_secs(5);
/// How long the band may stay put before the task looks for what holds it.
const STALL: Duration = Duration::from_secs(30);

pub(in crate::game) struct PregenTask {
    pregen: Pregen,
    dim: Dim,
    paused: bool,
    /// Time spent running, up to the last pause, and when it last resumed.
    ran: Duration,
    resumed: Instant,
    reported: Instant,
    /// When the band last moved, to notice a task that stopped advancing.
    moved: Instant,
    /// The player who started it, told the progress too (a guest's connection).
    owner: Option<u32>,
}

impl PregenTask {
    fn running_for(&self) -> Duration {
        if self.paused {
            self.ran
        } else {
            self.ran + self.resumed.elapsed()
        }
    }
    fn progress(&self) -> Text {
        let p = &self.pregen;
        let seconds = self.running_for().as_secs_f64();
        let rate = p.done as f64 / seconds.max(1e-3);
        let left = p.total - p.done;
        let eta = if rate > 0.0 {
            duration(left as f64 / rate)
        } else {
            "unknown".into()
        };
        Text::literal(format!(
            "Pregenerating {}: {} of {} chunks ({:.1}%), {rate:.1} chunks/s, {} left",
            self.dim.id(),
            p.done,
            p.total,
            100.0 * p.done as f64 / p.total.max(1) as f64,
            if p.done == p.total {
                "nothing".into()
            } else {
                eta
            },
        ))
    }
}

fn failure(message: &str) -> CommandError {
    CommandError::new(Text::literal(message))
}

/// `1h 02m 03s`.
fn duration(seconds: f64) -> String {
    let s = seconds.round() as u64;
    match (s / 3600, s / 60 % 60, s % 60) {
        (0, 0, s) => format!("{s}s"),
        (0, m, s) => format!("{m}m {s:02}s"),
        (h, m, s) => format!("{h}h {m:02}m {s:02}s"),
    }
}

impl Game<'_> {
    pub(super) fn cmd_pregen(&mut self, id: &str, ctx: &Context) -> R<i32> {
        match id {
            "pregen.start" => {
                if self.cmds.pregen.is_some() {
                    return Err(failure(
                        "Pregeneration is already running: /pregen cancel stops it",
                    ));
                }
                let radius = Self::int(ctx, "radius").unwrap_or(0);
                let shape = if ctx.literals.iter().any(|l| l == "circle") {
                    Shape::Circle
                } else {
                    Shape::Square
                };
                let [x, z] = if ctx.get("center").is_some() {
                    self.column_arg(ctx, "center")?
                } else {
                    let p = self.source_position();
                    [p[0].floor() as i32, p[2].floor() as i32]
                };
                let pregen = Pregen::new((x >> 4, z >> 4), radius >> 4, shape);
                let now = Instant::now();
                let total = pregen.total;
                self.feedback(Text::literal(format!(
                    "Pregenerating {total} chunks of {}: a {} of radius {radius} around {x} {z}",
                    self.dim.id(),
                    match shape {
                        Shape::Square => "square",
                        Shape::Circle => "circle",
                    },
                )));
                self.cmds.pregen = Some(PregenTask {
                    pregen,
                    dim: self.dim,
                    paused: false,
                    ran: Duration::ZERO,
                    resumed: now,
                    reported: now,
                    moved: now,
                    owner: self.lan_acting,
                });
                Ok(total as i32)
            }
            "pregen.pause" | "pregen.continue" => {
                let pause = id == "pregen.pause";
                let task = self
                    .cmds
                    .pregen
                    .as_mut()
                    .ok_or_else(|| failure("No pregeneration is running"))?;
                if task.paused != pause {
                    task.paused = pause;
                    if pause {
                        task.ran += task.resumed.elapsed();
                    } else {
                        task.resumed = Instant::now();
                    }
                }
                let (progress, dim) = (task.progress(), task.dim);
                if pause && self.dim == dim {
                    self.streaming.set_band(None);
                }
                self.feedback(
                    Text::literal(if pause { "Paused. " } else { "Continuing. " }).append(progress),
                );
                Ok(1)
            }
            "pregen.cancel" => {
                let task = self
                    .cmds
                    .pregen
                    .take()
                    .ok_or_else(|| failure("No pregeneration is running"))?;
                if self.dim == task.dim {
                    self.streaming.set_band(None);
                }
                self.feedback(Text::literal("Cancelled. ").append(task.progress()));
                Ok(task.pregen.done as i32)
            }
            _ => {
                let task = self
                    .cmds
                    .pregen
                    .as_ref()
                    .ok_or_else(|| failure("No pregeneration is running"))?;
                let progress = task.progress();
                let done = task.pregen.done as i32;
                self.feedback(progress);
                Ok(done)
            }
        }
    }

    /// Move the task's band past the rows that are lit and hand it to the
    /// level's streaming, and report the progress now and then. Runs before
    /// each streaming update of the level in place.
    pub(in crate::game) fn tick_pregen(&mut self) {
        let Some(task) = self.cmds.pregen.as_mut() else {
            return;
        };
        if task.dim != self.dim || task.paused {
            return;
        }
        // A row is done once its chunks are lit and post-processed
        // (`postprocess_chunks`, on the tick), as vanilla's are by the time
        // they are FULL: then they may unload and be saved.
        let (streaming, chunks) = (&mut self.streaming, &self.world.chunks);
        if task.pregen.advance(|x, z| {
            streaming.is_lit(x, z)
                && chunks
                    .get(&(x, z))
                    .is_some_and(|c| c.postprocess.is_empty())
        }) {
            task.moved = Instant::now();
        }
        streaming.set_band(task.pregen.band());
        if task.moved.elapsed() >= STALL {
            // Nothing advanced for a while: say what the first row waits
            // for, and queue light again for chunks that lost their job.
            task.moved = Instant::now();
            let row = task.pregen.first_row();
            let waiting = row
                .iter()
                .filter(|k| chunks.get(k).is_some_and(|c| !c.postprocess.is_empty()))
                .count();
            let [missing, lighting, unlit] = streaming.unstick_light(&mut self.world, &row);
            log::warn!(
                "Horizon: pregeneration waits on row {:?}: {missing} not loaded, {lighting} being lit, \
                 {unlit} unlit with no light job (queued again), {waiting} not post-processed; {:?}",
                row.first(),
                streaming.stages()
            );
        }
        let finished = task.pregen.finished();
        if finished || task.reported.elapsed() >= REPORT_EVERY {
            task.reported = Instant::now();
            let (owner, mut message) = (task.owner, task.progress());
            if finished {
                let summary = pregen_gpu_summary(task);
                eprintln!("[wgoCL] pregen finish summary:{summary}");
                write_pregen_log(task);
                message = Text::literal("Done. ")
                    .append(message)
                    .append(Text::literal(summary))
                    .with_color(text::GREEN);
                self.cmds.pregen = None;
            }
            self.pregen_report(owner, message);
        }
    }

    /// Whether the level in place has a running task, which the server pumps
    /// between its ticks (`pump_chunks`).
    pub(in crate::game) fn pregen_runs_here(&self) -> bool {
        self.cmds
            .pregen
            .as_ref()
            .is_some_and(|t| t.dim == self.dim && !t.paused)
    }

    /// The level a running task needs ticked, whoever is in it.
    pub(in crate::game) fn pregen_level(&self) -> Option<Dim> {
        self.cmds.pregen.as_ref().map(|t| t.dim)
    }

    /// Keep the workers fed until `until`: collect what they finished and
    /// hand them the next jobs as soon as each one is done, rather than once
    /// a tick.
    pub(in crate::game) fn pump_chunks(&mut self, until: Instant, paused: bool) {
        // Force-loaded chunks too: decorating in vanilla's order, a chunk
        // waits for its neighbours far more often than once a tick allows.
        // And the players' chunks while they load, as vanilla's server runs
        // its chunk tasks while it waits for the next tick
        // (`MinecraftServer.waitUntilNextTick`): once a tick, a few jobs per
        // worker (`schedule_generation`) capped joining a world at about 120
        // columns a second with two workers, the workers idle most of the
        // time. Not while a respawn search waits for a chunk: its area is
        // only asked for by the tick's own `update_world`.
        let players = !paused && self.spawn_wait.is_empty();
        while self.pregen_runs_here()
            || ((players || !self.streaming.forced.is_empty()) && self.streaming.busy())
        {
            let now = Instant::now();
            if now >= until {
                break;
            }
            self.streaming.wait(
                until
                    .saturating_duration_since(now)
                    .min(Duration::from_millis(5)),
            );
            self.update_world();
        }
    }

    /// The console and the player who started the task get the progress.
    fn pregen_report(&mut self, owner: Option<u32>, message: Text) {
        if self.options.dedicated.is_some() {
            super::super::dedicated::log("INFO", &message.plain());
        } else {
            log::info!("{}", message.plain());
        }
        if let Some(host) = &self.lan {
            if let Some(g) = owner.and_then(|c| host.hub.guest(c)) {
                g.send(&C::SystemChat(play::SystemChat {
                    content: component_nbt(&message.component()),
                    overlay: false,
                }));
            }
        } else if self.options.dedicated.is_none() {
            self.system_message(message);
        }
    }
}

/// Playtest GPU summary appended to the final `/pregen` report
/// (Phase 12b, patch 0004): served fraction + kernel table.
fn pregen_gpu_summary(task: &PregenTask) -> String {
    let counters = horizon_core::density::batch_counters();
    let (prefetched, hits, evicted, collect_ms, ewma_ms, fault) =
        horizon_world::worldgen::gpu_adapter::playtest_stats();
    let (pending, transfer_ns, transfer_bytes) =
        horizon_world::worldgen::gpu_adapter::playtest_pending();
    let mut text = format!(
        "\nGPU: final_density served {}/{} ({}%) | total served {} | shadow {}/{} mismatched={} | prefetched={} hits={} evicted={} | collect_avg={:.3}ms batch_ewma={:.3}ms pending={} transfer={:.1}MB/{}ms fault_disabled={}",
        counters.final_served,
        counters.final_calls,
        counters
            .final_served
            .saturating_mul(100)
            .checked_div(counters.final_calls)
            .unwrap_or(0),
        counters.served,
        counters.shadow_compared,
        counters.shadow_mismatched,
        counters.shadow_mismatched,
        prefetched,
        hits,
        evicted,
        collect_ms as f64 / 1000.0,
        ewma_ms as f64 / 1000.0,
        pending,
        transfer_bytes as f64 / 1_000_000.0,
        transfer_ns / 1_000_000,
        fault != 0,
    );
    for row in horizon_core::density::root_counters() {
        if row.requests == 0 && row.served == 0 && row.point_samples == 0 {
            continue;
        }
        text.push_str(&format!(
            "\n  {}: req={} served={} not_ready={} timeout={} dynamic={} unsupported={} shed={} fault={}",
            row.name,
            row.requests,
            row.served,
            row.declined_not_ready,
            row.declined_timeout,
            row.declined_dynamic,
            row.declined_unsupported,
            row.declined_shed,
            row.declined_fault,
        ));
    }
    for (label, launches, points, enqueue_ns, device_ns) in
        horizon_world::worldgen::gpu_adapter::playtest_kernel_stats()
    {
        text.push_str(&format!(
            "\n  kernel {label}: launches={launches} points={points} enqueue_ms={:.3} device_ms={:.3}",
            enqueue_ns as f64 / 1_000_000.0,
            device_ns as f64 / 1_000_000.0,
        ));
    }
    let (batches, exec_ns, service_ewma_ns, shed_sync, not_ready, timeout) =
        horizon_world::worldgen::gpu_adapter::playtest_runtime_stats();
    let (misses, cache_bytes) = horizon_world::worldgen::gpu_adapter::playtest_cache_stats();
    let wasted = horizon_world::worldgen::gpu_adapter::playtest_wasted();
    let wall_ns = task.running_for().as_nanos();
    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let blocked_pct = if wall_ns > 0 {
        counters.fill_wait_ns as f64 / (wall_ns as f64 * workers as f64) * 100.0
    } else {
        0.0
    };
    let dispatch_busy_pct = if wall_ns > 0 {
        exec_ns as f64 / wall_ns as f64 * 100.0
    } else {
        0.0
    };
    text.push_str(&format!(
        "\nGPU runtime: batches={batches} avg_batch={:.1} dispatcher_busy={dispatch_busy_pct:.1}% service_ewma={:.3}ms shed_sync={shed_sync} not_ready={not_ready} timeout={timeout} cache_misses={misses} cache_bytes={cache_bytes} cache_wasted={wasted} blocked_worker~{blocked_pct:.1}%",
        if batches > 0 {
            counters.served as f64 / batches as f64
        } else {
            0.0
        },
        service_ewma_ns as f64 / 1_000_000.0,
    ));
    let (cache_hits, cache_builds, cache_corrupt) =
        horizon_world::worldgen::gpu_adapter::playtest_cache_counters();
    if counters.final_calls > 100 && counters.final_served == 0 {
        text.push_str(
            "\nWARNING: GPU lane enabled but served 0 final_density volumes — measurement invalid (Phase 17 B8 zero-served guard).",
        );
    }
    text.push_str(&format!(
        "\ncpu: {} workers={} program_cache=hit:{cache_hits}/build:{cache_builds}/corrupt:{cache_corrupt}",
        horizon_world::worldgen::gpu_adapter::cpu_freq_table(),
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1),
    ));
    text.push_str(&format!(
        "\nthreads: {}",
        horizon_world::worldgen::gpu_adapter::thread_cpu_table()
    ));
    let _ = task;
    text
}

/// Write the playtest pregen JSON log (Phase 12b): directory from
/// `WGOCL_LOG_DIR` (default `wgo-pregen-logs` under the working
/// directory). Best-effort; failures only log to stderr.
fn write_pregen_log(task: &PregenTask) {
    let dir = std::env::var("WGOCL_LOG_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|_| std::path::PathBuf::from("wgo-pregen-logs"));
    if std::fs::create_dir_all(&dir).is_err() {
        return;
    }
    let counters = horizon_core::density::batch_counters();
    let (prefetched, hits, evicted, collect_ms, ewma_ms, fault) =
        horizon_world::worldgen::gpu_adapter::playtest_stats();
    let (pending, transfer_ns, transfer_bytes) =
        horizon_world::worldgen::gpu_adapter::playtest_pending();
    let seconds = task.running_for().as_secs_f64();
    let wall_ns = task.running_for().as_nanos();
    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let (rt_batches, rt_exec_ns, rt_service_ewma, rt_shed, rt_not_ready, rt_timeout) =
        horizon_world::worldgen::gpu_adapter::playtest_runtime_stats();
    let (cache_misses, cache_bytes) = horizon_world::worldgen::gpu_adapter::playtest_cache_stats();
    let fill_wait_ms_per_call = if counters.fill_calls_timed > 0 {
        counters.fill_wait_ns as f64 / counters.fill_calls_timed as f64 / 1_000_000.0
    } else {
        0.0
    };
    let blocked_worker_pct_approx = if wall_ns > 0 {
        counters.fill_wait_ns as f64 / (wall_ns as f64 * workers as f64) * 100.0
    } else {
        0.0
    };
    let dispatcher_busy_pct = if wall_ns > 0 {
        rt_exec_ns as f64 / wall_ns as f64 * 100.0
    } else {
        0.0
    };
    let roots_json: Vec<serde_json::Value> = horizon_core::density::root_counters()
        .iter()
        .filter(|r| r.requests > 0 || r.served > 0 || r.point_samples > 0)
        .map(|r| {
            serde_json::json!({
                "name": r.name,
                "requests": r.requests,
                "served": r.served,
                "point_samples": r.point_samples,
                "declined_not_ready": r.declined_not_ready,
                "declined_timeout": r.declined_timeout,
                "declined_dynamic": r.declined_dynamic,
                "declined_unsupported": r.declined_unsupported,
                "declined_point_sample": r.declined_point_sample,
                "declined_shed": r.declined_shed,
                "declined_fault": r.declined_fault,
                "declined_other": r.declined_other,
            })
        })
        .collect();
    let kernels_json: Vec<serde_json::Value> =
        horizon_world::worldgen::gpu_adapter::playtest_kernel_stats()
            .iter()
            .map(|(label, launches, points, enqueue_ns, device_ns)| {
                serde_json::json!({
                    "label": label,
                    "launches": launches,
                    "points": points,
                    "enqueue_ms": *enqueue_ns as f64 / 1_000_000.0,
                    "device_ms": *device_ns as f64 / 1_000_000.0,
                })
            })
            .collect();
    let record = serde_json::json!({
        "dimension": task.dim.id(),
        "center_chunk": task.pregen.center,
        "radius_chunks": task.pregen.radius,
        "shape": match task.pregen.shape {
            horizon_client::pregen::Shape::Square => "square",
            horizon_client::pregen::Shape::Circle => "circle",
        },
        "total_chunks": task.pregen.total,
        "done_chunks": task.pregen.done,
        "seconds": seconds,
        "chunks_s": if seconds > 0.0 { task.pregen.done as f64 / seconds } else { 0.0 },
        "wgo_mode": std::env::var("WGOCL_MODE").unwrap_or_else(|_| "force(default)".to_string()),
        "device": horizon_world::worldgen::gpu_adapter::device_label(),
        "gpu_final_served": counters.final_served,
        "gpu_final_calls": counters.final_calls,
        "gpu_served_total": counters.served,
        "gpu_shadow_compared": counters.shadow_compared,
        "gpu_shadow_mismatched": counters.shadow_mismatched,
        "gpu_prefetched": prefetched,
        "gpu_cache_hits": hits,
        "gpu_evicted": evicted,
        "gpu_collect_avg_ms": collect_ms as f64 / 1000.0,
        "gpu_batch_ewma_ms": ewma_ms as f64 / 1000.0,
        "gpu_pending_async": pending,
        "gpu_transfer_mb": transfer_bytes as f64 / 1_000_000.0,
        "gpu_transfer_ms": transfer_ns / 1_000_000,
        "gpu_fault_disabled": fault != 0,
        "gpu_fill_wait_ms_per_call": fill_wait_ms_per_call,
        "gpu_blocked_worker_pct_approx": blocked_worker_pct_approx,
        "gpu_dispatcher_busy_pct": dispatcher_busy_pct,
        "gpu_batches": rt_batches,
        "gpu_service_ewma_ms": rt_service_ewma as f64 / 1_000_000.0,
        "gpu_shed_sync": rt_shed,
        "gpu_declined_not_ready": rt_not_ready,
        "gpu_declined_timeout": rt_timeout,
        "gpu_cache_misses": cache_misses,
        "gpu_cache_wasted": horizon_world::worldgen::gpu_adapter::playtest_wasted(),
        "gpu_thread_cpu": horizon_world::worldgen::gpu_adapter::thread_cpu_table(),
        "gpu_cache_bytes": cache_bytes,
        "gpu_cpu_freq": horizon_world::worldgen::gpu_adapter::cpu_freq_table(),
        "gpu_workers": std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1),
        "gpu_program_cache": format!("hit:{}/build:{}/corrupt:{}",
            horizon_world::worldgen::gpu_adapter::playtest_cache_counters().0,
            horizon_world::worldgen::gpu_adapter::playtest_cache_counters().1,
            horizon_world::worldgen::gpu_adapter::playtest_cache_counters().2),
        "roots": roots_json,
        "kernels": kernels_json,
    });
    let path = dir.join(format!(
        "pregen-{}-r{}-{}.json",
        task.dim.id().replace(':', "_"),
        task.pregen.radius,
        task.pregen.done,
    ));
    match serde_json::to_string_pretty(&record) {
        Ok(text) => {
            if std::fs::write(&path, text).is_ok() {
                eprintln!("[wgoCL] pregen log written: {}", path.display());
            }
        }
        Err(e) => eprintln!("[wgoCL] pregen log failed: {e}"),
    }
}
