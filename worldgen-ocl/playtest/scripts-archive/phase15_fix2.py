import pathlib
WT = pathlib.Path("$HORIZON_WT")

p = WT / "crates/horizon-client/src/game/commands/pregen.rs"
t = p.read_text()
old = 'blocked_worker~{blocked_pct:.1}%\\nthreads: {}","'
new = 'blocked_worker~{blocked_pct:.1}%","'
assert old in t
t = t.replace(old, new, 1)
old2 = """        service_ewma_ns as f64 / 1_000_000.0,
    ));
    let _ = task;"""
assert old2 in t
t = t.replace(old2, """        service_ewma_ns as f64 / 1_000_000.0,
    ));
    text.push_str(&format!("\\nthreads: {}", thread_cpu_table()));
    let _ = task;""", 1)
oldj = '"gpu_cache_misses": cache_misses,'
assert oldj in t
t = t.replace(oldj, oldj + '\n        "gpu_cache_wasted": horizon_world::worldgen::gpu_adapter::playtest_wasted(),\n        "gpu_thread_cpu": thread_cpu_table(),', 1)
p.write_text(t)
print("pregen ok")

p = WT / "crates/horizon-world/src/worldgen/gpu_adapter.rs"
t = p.read_text()
old = """                        match state.map.get(&key) {
                        Some(CacheEntry::Pending) if grace_remaining(grace, started).is_some() => {"""
new = """                        match state.map.get(&key) {
                        Some(CacheEntry::Ready(_)) => continue,
                        Some(CacheEntry::Pending) if grace_remaining(grace, started).is_some() => {"""
assert old in t
t = t.replace(old, new, 1)
p.write_text(t)
print("adapter ok")
