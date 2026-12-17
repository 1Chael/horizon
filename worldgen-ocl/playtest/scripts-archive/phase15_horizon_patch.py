import pathlib

WT = pathlib.Path("$HORIZON_WT")

def edit(rel, pairs):
    p = WT / rel
    t = p.read_text()
    for old, new in pairs:
        assert old in t, f"{rel} NOT FOUND:\n{old[:220]}"
        t = t.replace(old, new, 1)
    p.write_text(t)
    print(rel, "ok")

# ---- trait: wasted snapshot (default) ----
edit("crates/horizon-core/src/density/batch_provider.rs", [(
    """    /// Sync fills taken without a prefetched entry (Phase 13
    /// instrumentation). Default: 0.
    fn cache_misses_snapshot(&self) -> u64 {
        0
    }""",
    """    /// Sync fills taken without a prefetched entry (Phase 13
    /// instrumentation). Default: 0.
    fn cache_misses_snapshot(&self) -> u64 {
        0
    }

    /// Prefetch completions discarded because the entry was already
    /// gone (evicted / timed out / consumed) (Phase 15 cache hygiene).
    /// Default: 0.
    fn wasted_snapshot(&self) -> u64 {
        0
    }""")])

# ---- gpu_adapter.rs ----
edit("crates/horizon-world/src/worldgen/gpu_adapter.rs", [
    # struct field
    ("""    cache_misses: std::sync::atomic::AtomicU64,
    supported_roots:""",
     """    cache_misses: std::sync::atomic::AtomicU64,
    cache_wasted: std::sync::atomic::AtomicU64,
    supported_roots:"""),
    ("""            cache_misses: std::sync::atomic::AtomicU64::new(0),""",
     """            cache_misses: std::sync::atomic::AtomicU64::new(0),
            cache_wasted: std::sync::atomic::AtomicU64::new(0),"""),
    # entry-cap env knob
    ("""const PREFETCH_CAP: usize = 1024;""",
     """/// Prefetch entry-count cap (`WGOCL_CACHE_ENTRIES`, default 1024).
fn prefetch_cap_entries() -> usize {
    static CAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        std::env::var("WGOCL_CACHE_ENTRIES")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1024)
            .max(1)
    })
}"""),
    ("""                && (state.map.len() >= PREFETCH_CAP""",
     """                && (state.map.len() >= prefetch_cap_entries()"""),
    # banner guard line
    ("""             [wgoCL] governor: shed sync fills over cpu_cost (auto mode); async shed on EWMA>25ms with backlog>=32\\n\\""",
     """             [wgoCL] governor: WGOCL_GUARD=off|warn|shed (default auto=shed, force=warn: lane stays on); async shed on EWMA>25ms with backlog>=32\\n\\"""),
    # initial Ready hit: consume = remove entry
    ("""        let hit = {
            let state = lock_prefetch(&self.prefetch);
            match state.map.get(&key) {
                Some(CacheEntry::Ready(values)) => Hit::Ready(values.clone()),
                Some(CacheEntry::Pending) => Hit::Pending,
                None => Hit::Absent,
            }
        };""",
     """        let hit = {
            // Consuming a Ready entry removes it (Phase 15 H2): dead
            // entries previously filled the byte cap until eviction.
            let mut state = lock_prefetch(&self.prefetch);
            match state.map.remove(&key) {
                Some(CacheEntry::Ready(values)) => {
                    state.bytes = state.bytes.saturating_sub(entry_bytes_of(&key));
                    state.order.retain(|existing| existing != &key);
                    Hit::Ready(values)
                }
                Some(CacheEntry::Pending) => {
                    state.map.insert(key, CacheEntry::Pending);
                    Hit::Pending
                }
                None => Hit::Absent,
            }
        };"""),
    # pending-wait Ready arm: remove + copy out (no clone)
    ("""                loop {
                    match state.map.get(&key) {
                        Some(CacheEntry::Ready(values)) => {
                            let values = values.clone();
                            drop(state);""",
     """                loop {
                    // Consume-on-ready: take the entry out (Phase 15 H2).
                    if matches!(state.map.get(&key), Some(CacheEntry::Ready(_))) {
                        if let Some(CacheEntry::Ready(values)) = state.map.remove(&key) {
                            state.bytes = state.bytes.saturating_sub(entry_bytes_of(&key));
                            state.order.retain(|existing| existing != &key);
                            drop(state);"""),
])

# pending-wait loop: the Ready arm body after our replacement must close the new if-let.
# Original arm body ends with:
#   return FillOutcome::Declined(DeclineReason::Other);
# }  <- arm close, then Some(Pending) arm.
# Our replacement opened `if matches { if let Some {` needing one extra close before the Pending arm.
p = WT / "crates/horizon-world/src/worldgen/gpu_adapter.rs"
t = p.read_text()
old = """                            return FillOutcome::Declined(DeclineReason::Other);
                        }
                        Some(CacheEntry::Pending) if grace_remaining(grace, started).is_some() => {"""
new = """                            return FillOutcome::Declined(DeclineReason::Other);
                            }
                        }
                        match state.map.get(&key) {
                        Some(CacheEntry::Pending) if grace_remaining(grace, started).is_some() => {"""
assert old in t, "pending arm close not found"
t = t.replace(old, new, 1)
p.write_text(t)
print("pending loop restructured")

edit("crates/horizon-world/src/worldgen/gpu_adapter.rs", [
    # feeder wasted counting
    ("""                    Ok(values) => {
                        let mut state = lock_prefetch(&provider.prefetch);
                        if matches!(state.map.get(&key), Some(CacheEntry::Pending)) {
                            state.map.insert(key, CacheEntry::Ready(values));
                        }
                        drop(state);""",
     """                    Ok(values) => {
                        let mut state = lock_prefetch(&provider.prefetch);
                        if matches!(state.map.get(&key), Some(CacheEntry::Pending)) {
                            state.map.insert(key, CacheEntry::Ready(values));
                        } else {
                            // Wasted completion (Phase 15 H2): entry was
                            // evicted, timed out, or consumed already.
                            provider.cache_wasted.fetch_add(1, Ordering::Relaxed);
                        }
                        drop(state);"""),
    # trait impl
    ("""    fn cache_misses_snapshot(&self) -> u64 {
        use std::sync::atomic::Ordering;
        self.cache_misses.load(Ordering::Relaxed)
    }""",
     """    fn cache_misses_snapshot(&self) -> u64 {
        use std::sync::atomic::Ordering;
        self.cache_misses.load(Ordering::Relaxed)
    }

    fn wasted_snapshot(&self) -> u64 {
        use std::sync::atomic::Ordering;
        self.cache_wasted.load(Ordering::Relaxed)
    }"""),
])

# free playtest_wasted after playtest_cache_stats
p = WT / "crates/horizon-world/src/worldgen/gpu_adapter.rs"
t = p.read_text()
anchor = "pub fn playtest_stats() -> (u64, u64, u64, u64, u64, u64) {"
assert anchor in t
fn_text = """pub fn playtest_wasted() -> u64 {
    let Some(cache) = PROVIDER_CACHE.get() else {
        return 0;
    };
    let Ok(guard) = cache.lock() else {
        return 0;
    };
    let mut total = 0u64;
    for provider in guard.values() {
        total = total.saturating_add(provider.wasted_snapshot());
    }
    total
}

"""
t = t.replace(anchor, fn_text + anchor, 1)
p.write_text(t)
print("playtest_wasted ok")

# ---- pregen.rs: wasted + thread cpu ----
edit("crates/horizon-client/src/game/commands/pregen.rs", [
    ("""    let (misses, cache_bytes) = horizon_world::worldgen::gpu_adapter::playtest_cache_stats();
    let wall_ns = u128::try_from(task.running_for().as_nanos()).unwrap_or(0);""",
     """    let (misses, cache_bytes) = horizon_world::worldgen::gpu_adapter::playtest_cache_stats();
    let wasted = horizon_world::worldgen::gpu_adapter::playtest_wasted();
    let wall_ns = u128::try_from(task.running_for().as_nanos()).unwrap_or(0);"""),
    ("""        "\\nGPU runtime: batches={batches} avg_batch={:.1} dispatcher_busy={dispatch_busy_pct:.1}% service_ewma={:.3}ms shed_sync={shed_sync} not_ready={not_ready} timeout={timeout} cache_misses={misses} cache_bytes={cache_bytes} blocked_worker~{blocked_pct:.1}%",""",
     """        "\\nGPU runtime: batches={batches} avg_batch={:.1} dispatcher_busy={dispatch_busy_pct:.1}% service_ewma={:.3}ms shed_sync={shed_sync} not_ready={not_ready} timeout={timeout} cache_misses={misses} cache_bytes={cache_bytes} cache_wasted={wasted} blocked_worker~{blocked_pct:.1}%\\nthreads: {}","""),
])

# thread_cpu_table fn + JSON fields
p = WT / "crates/horizon-client/src/game/commands/pregen.rs"
t = p.read_text()
# after GPU runtime push_str block, the format args need thread table; simpler: append separate push_str after runtime block.
old = """    let _ = task;
    text
}"""
# this pattern might appear multiple times; find the one after GPU runtime by checking context via index
idx = t.index("\nGPU runtime:")
idx2 = t.index(old, idx)
new = """    text.push_str(&format!(
        "\\nthreads: {}",
        thread_cpu_table()
    ));
    let _ = task;
    text
}"""
t = t[:idx2] + new + t[idx2 + len(old):]
# remove the \\nthreads placeholder we added in format string above to avoid double print: revert that part
t = t.replace('blocked_worker~{blocked_pct:.1}%\\nthreads: {}","', 'blocked_worker~{blocked_pct:.1}%","', 1)
# JSON fields
old_json = """        "gpu_cache_misses": cache_misses,"""
assert old_json in t
# wasted var is in scope of write_pregen_log? The (misses..) line we patched is in summary fn (different fn). Add wasted local in write_pregen_log separately below.
t = t.replace(old_json, old_json + """
        "gpu_cache_wasted": horizon_world::worldgen::gpu_adapter::playtest_wasted(),
        "gpu_thread_cpu": thread_cpu_table(),""", 1)
p.write_text(t)
print("pregen json ok")

# append thread_cpu_table fn at end of pregen.rs
p = WT / "crates/horizon-client/src/game/commands/pregen.rs"
t = p.read_text()
if "fn thread_cpu_table" not in t:
    t += '''
/// Per-thread CPU accounting (Phase 15 H1): delta of
/// utime+stime from `/proc/self/task/*/stat` since the previous
/// call, top threads by %. CLK_TCK assumed 100 (x86_64 Linux).
fn thread_cpu_table() -> String {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    use std::time::Instant;
    static PREV: OnceLock<Mutex<HashMap<u32, (u64, Instant)>>> = OnceLock::new();
    let prev = PREV.get_or_init(|| Mutex::new(HashMap::new()));
    let now = Instant::now();
    let mut current: Vec<(u32, String, u64)> = Vec::new();
    if let Ok(entries) = std::fs::read_dir("/proc/self/task") {
        for entry in entries.flatten() {
            let Ok(stat) = std::fs::read_to_string(entry.path().join("stat")) else {
                continue;
            };
            let Some(close) = stat.rfind(')') else {
                continue;
            };
            let comm = stat
                .split('(')
                .nth(1)
                .and_then(|s| s.split(')').next())
                .unwrap_or("?")
                .to_string();
            let rest: Vec<&str> = stat[close + 1..].split_whitespace().collect();
            // rest[0]=state(3), utime=rest[11] (14), stime=rest[12] (15)
            let utime: u64 = rest.get(11).and_then(|v| v.parse().ok()).unwrap_or(0);
            let stime: u64 = rest.get(12).and_then(|v| v.parse().ok()).unwrap_or(0);
            let tid: u32 = entry
                .file_name()
                .to_string_lossy()
                .parse()
                .unwrap_or(0);
            current.push((tid, comm, utime.saturating_add(stime)));
        }
    }
    let mut rows: Vec<(f64, u32, String)> = Vec::new();
    let mut guard = prev.lock().unwrap_or_else(|e| e.into_inner());
    for (tid, comm, ticks) in &current {
        if let Some((prev_ticks, prev_at)) = guard.get(tid) {
            let dt = now.duration_since(*prev_at).as_secs_f64();
            if dt > 0.05 {
                let dcpu = ticks.saturating_sub(*prev_ticks) as f64 / 100.0;
                rows.push((dcpu / dt * 100.0, *tid, comm.clone()));
            }
        }
    }
    guard.clear();
    for (tid, _comm, ticks) in &current {
        guard.insert(*tid, (*ticks, now));
    }
    drop(guard);
    rows.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    rows.truncate(8);
    if rows.is_empty() {
        return "warming up".to_string();
    }
    rows.iter()
        .map(|(pct, tid, comm)| format!("{comm}#{tid}={pct:.0}%"))
        .collect::<Vec<_>>()
        .join(" ")
}
'''
    p.write_text(t)
    print("thread table ok")
print("ALL OK")
