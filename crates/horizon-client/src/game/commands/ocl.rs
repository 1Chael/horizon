//! `/ocl`: OpenCL worldgen playtest status/reset/off (Phase 12b).
//! Only present when Horizon's own commands are enabled
//! (`--pregen` / `horizon-pregen=true`, or the playtest env gate).
use super::{CommandError, Context, Game, R};
use horizon_client::text::Text;

fn failure(message: &str) -> CommandError {
    CommandError::new(Text::literal(message))
}

impl Game<'_> {
    pub(super) fn cmd_ocl(&mut self, id: &str, _ctx: &Context) -> R<i32> {
        match id {
            "ocl.reset" => {
                horizon_core::density::reset_root_counters();
                self.feedback(Text::literal(
                    "OpenCL root counters reset (aggregate wrapper counters keep running).",
                ));
                Ok(1)
            }
            "ocl.off" => {
                let visited = horizon_world::worldgen::gpu_adapter::set_all_enabled(false);
                self.feedback(Text::literal(format!(
                    "OpenCL worldgen disabled for this session ({visited} provider(s)); CPU computes everything. Restart the game to re-enable."
                )));
                Ok(1)
            }
            "ocl.report" => {
                // Scrubbed bug-report bundle (Phase 17 B6): counters and
                // device label only — no paths, UUIDs or hostnames.
                let counters = horizon_core::density::batch_counters();
                let (hits, builds, corrupt) =
                    horizon_world::worldgen::gpu_adapter::playtest_cache_counters();
                let report = serde_json::json!({
                    "device": horizon_world::worldgen::gpu_adapter::device_label(),
                    "cpu_freq": horizon_world::worldgen::gpu_adapter::cpu_freq_table(),
                    "workers": std::thread::available_parallelism().ok().map(|n| n.get()),
                    "final_served": counters.final_served,
                    "final_calls": counters.final_calls,
                    "served": counters.served,
                    "shadow_compared": counters.shadow_compared,
                    "shadow_mismatched": counters.shadow_mismatched,
                    "selfcheck_compared": counters.selfcheck_compared,
                    "selfcheck_mismatched": counters.selfcheck_mismatched,
                    "selfcheck_cpu_ms": counters.selfcheck_cpu_ns as f64 / 1_000_000.0,
                    "cpu_fill_calls": counters.cpu_fill_calls,
                    "cpu_cost_ms_measured": horizon_core::density::cpu_cost_ms_snapshot(),
                    "program_cache_hits": hits,
                    "program_cache_builds": builds,
                    "program_cache_corrupt": corrupt,
                    "cache_wasted": horizon_world::worldgen::gpu_adapter::playtest_wasted(),
                });
                let dir = std::path::PathBuf::from("wgo-logs");
                let mut message = String::from("OpenCL report write failed");
                if std::fs::create_dir_all(&dir).is_ok() {
                    let path = dir.join("ocl-report.json");
                    if std::fs::write(&path, report.to_string()).is_ok() {
                        message = format!("OpenCL report written to {}", path.display());
                    }
                }
                self.feedback(Text::literal(message));
                Ok(1)
            }
            _ => {
                let counters = horizon_core::density::batch_counters();
                let (prefetched, hits, evicted, collect_ms, ewma_ms, fault) =
                    horizon_world::worldgen::gpu_adapter::playtest_stats();
                let (pending, transfer_ns, transfer_bytes) =
                    horizon_world::worldgen::gpu_adapter::playtest_pending();
                let mut text = format!(
                    "OpenCL status: final {}/{} served, served={} shadow={}/{} mismatched={}, prefetched={} hits={} evicted={}, collect_avg={:.3}ms batch_ewma={:.3}ms pending={}, transfer={:.1}MB/{}ms, fault_disabled={}",
                    counters.final_served,
                    counters.final_calls,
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
                    if row.requests == 0 && row.point_samples == 0 && row.served == 0 {
                        continue;
                    }
                    text.push_str(&format!(
                        "\n  {}: req={} served={} not_ready={} timeout={} dynamic={} unsupported={} point={} shed={} fault={} other={} point_samples={}",
                        row.name,
                        row.requests,
                        row.served,
                        row.declined_not_ready,
                        row.declined_timeout,
                        row.declined_dynamic,
                        row.declined_unsupported,
                        row.declined_point_sample,
                        row.declined_shed,
                        row.declined_fault,
                        row.declined_other,
                        row.point_samples,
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
                match horizon_world::worldgen::gpu_adapter::device_label() {
                    Some(label) => text.push_str(&format!("\ndevice: {label}")),
                    None => text.push_str("\ndevice: none registered (CPU path)"),
                }
                self.feedback(Text::literal(text));
                if id != "ocl.status" {
                    return Err(failure("unknown /ocl subcommand"));
                }
                Ok(1)
            }
        }
    }
}
