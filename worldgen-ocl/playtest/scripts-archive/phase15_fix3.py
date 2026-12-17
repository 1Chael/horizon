import pathlib
WT = pathlib.Path("$HORIZON_WT")

# 1. gpu_adapter: add pub thread_cpu_table (copy from pregen.rs tail) + grace default 3
pregen = WT / "crates/horizon-client/src/game/commands/pregen.rs"
pt = pregen.read_text()
start = pt.index("\n/// Per-thread CPU accounting (Phase 15 H1)")
local_fn = pt[start:]
pt = pt[:start]
pt = pt.replace("thread_cpu_table()", "horizon_world::worldgen::gpu_adapter::thread_cpu_table()")
pregen.write_text(pt)
print("pregen local fn removed")

adapter = WT / "crates/horizon-world/src/worldgen/gpu_adapter.rs"
at = adapter.read_text()
# make the copied fn public when appending
local_fn_pub = local_fn.replace("fn thread_cpu_table()", "pub fn thread_cpu_table()")
# strip leading doc comment duplication is fine
at += "\n" + local_fn_pub
old = """/// `WGOCL_COLLECT_GRACE_MS`, default 15ms (Phase 13 sweep: 15–30ms
/// dominates 3ms with the feeder design)."""
assert old in at
at = at.replace(old, """/// `WGOCL_COLLECT_GRACE_MS`, default 3ms (Phase 15 sweep with the
/// cache-consume fix: 1–3ms beats 15ms; workers must not wait longer
/// than the ~3.4ms CPU density cost).""", 1)
old2 = """            .unwrap_or(15);
        std::time::Duration::from_millis(ms)"""
assert old2 in at
at = at.replace(old2, """            .unwrap_or(3);
        std::time::Duration::from_millis(ms)""", 1)
adapter.write_text(at)
print("adapter ok")

# 2. main.rs timer: threads line after runtime eprintln block.
# Insert after the runtime eprintln! macro closing: find "cache_cap_bytes_for_table" block end.
main = WT / "crates/horizon-client/src/main.rs"
mt = main.read_text()
anchor = "horizon_world::worldgen::gpu_adapter::cache_cap_bytes_for_table(),"
assert anchor in mt
idx = mt.index(anchor)
# find closing ");" of that eprintln (first "\n    );" after idx)
end = mt.index("\n    );", idx) + len("\n    );")
insert = '\n    eprintln!(\n        "[wgoCL] threads: {}",\n        horizon_world::worldgen::gpu_adapter::thread_cpu_table()\n    );'
mt = mt[:end] + insert + mt[end:]
main.write_text(mt)
print("main ok")
