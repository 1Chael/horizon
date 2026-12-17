import pathlib
p = pathlib.Path('$REPO/worldgen-ocl/crates/worldgen-ocl/src/runtime.rs')
t = p.read_text()

def rep(old, new):
    global t
    assert old in t, f"NOT FOUND:\n{old[:180]}"
    t = t.replace(old, new, 1)

# BatchReply type + Request variant
rep("""type Reply = mpsc::Sender<std::result::Result<Vec<f32>, String>>;""",
"""type Reply = mpsc::Sender<std::result::Result<Vec<f32>, String>>;

/// Reply for batched segmented evals (Phase 14.1): one result vector
/// per chunk in the batch.
type BatchReply = mpsc::Sender<std::result::Result<Vec<Vec<f32>>, String>>;""")

rep("""    Collect {
        ticket: u64,
        reply: Reply,
    },""",
"""    Collect {
        ticket: u64,
        reply: Reply,
    },
    SegmentedBatched {
        dump: Arc<GraphDump>,
        root: usize,
        volumes: Vec<VolumeSpec>,
        world_field: crate::graph::WorldFieldFn,
        reply: BatchReply,
    },""")

# Provider method after try_eval_segmented
rep("""    /// Enqueue a segmented evaluation without waiting for its result""",
"""    /// Evaluate many same-shaped chunks in batched launches (Phase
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

    /// Enqueue a segmented evaluation without waiting for its result""")

# batch collection is_big includes SegmentedBatched
rep("""                        Request::Segmented { .. }
                            | Request::SegmentedAsync { .. }
                            | Request::Collect { .. }""",
"""                        Request::Segmented { .. }
                            | Request::SegmentedAsync { .. }
                            | Request::SegmentedBatched { .. }
                            | Request::Collect { .. }""")

# request_points: batched counts its total points
rep("""        Request::Segmented { volume, .. } | Request::SegmentedAsync { volume, .. } => volume.size(),""",
"""        Request::Segmented { volume, .. } | Request::SegmentedAsync { volume, .. } => volume.size(),
        Request::SegmentedBatched { volumes, .. } => {
            volumes.iter().map(VolumeSpec::size).sum()
        }""")

# dispatcher arm: execute inline in batch loop (before Collect arm)
rep("""                    Request::Collect { ticket, reply } => {""",
"""                    Request::SegmentedBatched {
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
                                &**world_field,
                            );
                            match evaluated {
                                Ok(values) => {
                                    let per_item = started
                                        .elapsed()
                                        .as_nanos()
                                        .checked_div(
                                            u128::try_from(volumes.len()).unwrap_or(1),
                                        )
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
                                thread_stats.points_total.fetch_add(points, Ordering::SeqCst);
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
                    Request::Collect { ticket, reply } => {""")

p.write_text(t)
print("runtime batched ok")
