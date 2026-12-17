# Debugging

Everything here is dev/playtest surface. `WGOCL_ENABLED=0` (or the
setting Off) beats every other knob.

## In-game commands

- `/ocl status` — served/counters snapshot.
- `/ocl report` — writes a scrubbed JSON bundle
  (`wgo-logs/ocl-report.json`: device label, freq, workers,
  served/shadow/self-check counters, program-cache counters).
  Attach this to bug reports.
- `/ocl reset` — reset per-root counters.
- `/ocl off` — disable all providers for the session (restart to
  re-enable).

## F3 / status lines

Device label, mode, served fraction, cache state. The 30 s
counter table and the `/pregen` summary print: per-root
requests/served/declined-by-reason, per-kernel
launches/points/enqueue (device time when profiling timestamps
exist — on the AMD stack they currently read 0), dispatcher busy,
service EWMA, cache misses/bytes/wasted, program-cache
hit/build/corrupt counts, CPU freq + worker count, per-thread CPU
table, and guard warnings with numbers. A `WARNING: GPU lane
enabled but served 0...` line means the run is invalid (B8 guard).

## Environment knobs (dev-only)

| Var | Meaning |
|---|---|
| `WGOCL_ENABLED=0/1` | master switch (beats settings) |
| `WGOCL_MODE=off\|auto\|force` | operating mode (`force` dev-only intent) |
| `WGOCL_DEV=1` | allows `force` from settings files |
| `WGOCL_GUARD=off\|warn\|shed` | guard behaviour (default auto=shed, force=warn) |
| `WGOCL_GUARD_RETEST_SECS` | auto re-test period (default 180) |
| `WGOCL_COLLECT_GRACE_MS` | prefetch collect wait (default 3) |
| `WGOCL_MAX_WAIT_MS` | sync fill bound (default 50) |
| `WGOCL_LOOKAHEAD` | feeder queue look-ahead (default 64) |
| `WGOCL_FEEDERS` | feeder threads (default 3) |
| `WGOCL_CACHE_MB` / `WGOCL_CACHE_ENTRIES` | prefetch cache bounds |
| `WGOCL_BATCH_MAX_POINTS`, `WGOCL_BATCH_WINDOW_MS` | dispatcher batching |
| `WGOCL_DISPATCH_SPIN` | dispatcher pre-block spin (default 0) |
| `WGOCL_FILL_MODE=device\|host` | device fill vs host fill experiment |
| `WGOCL_FISSION=1` | cache-boundary kernel fission experiment |
| `WGOCL_KERNEL_DIR` | load fill kernels from disk (dev iteration) |
| `WGOCL_PROGRAM_CACHE`, `WGOCL_PROGRAM_CACHE_LOAD` | program cache dir; load only after child validation (or `=1` forced) |
| `WGOCL_RENDER_DUTY` | async duty-cycle cap 0..1 (client default 0.5, dedicated 1.0) |
| `WGOCL_SELFCHECK_N` | sampled self-check period in auto (default 128, 0=off) |
| `WGOCL_SERVE_CLIMATE=0` | decline climate roots immediately |
| `WGOCL_EVENT_READS=0` | blocking readbacks instead of event reads |
| `WGOCL_TIMING=1` | profiling queue request |
| `WGOCL_SHADOW=1` | shadow compare every volume (slow, dev) |
| `WGOCL_LOG_DIR` | pregen JSON output dir |

## Tools

- `ocl-cert --probe` — certificates + ladder probe reports +
  verdict cache status.
- `ocl-cert --replay-batch <dump>` — batched replay vs per-chunk
  reference (bit-exact compare, kernel points per chunk).
- `ocl-cert --graph1b <dump>` — segmented vs CPU reference.
- `ocl-cert --copybench` — pageable vs mapped transfer GB/s.
- `ocl-cert --bundle` — scrubbed compatibility bundle (see
  COMPATIBILITY.md); validate with `playtest/validate-bundle.py`.
- `wgocl-probe --out <file> --cache-dir <dir>` — first-contact
  child validation (normally spawned by the game itself).

## Reading the tables

- `served` low + `timeout` high: workers fell back to CPU after
  the grace expired (normal at grace 1–3 ms).
- `cache_wasted` high: feeder completions discarded (entry
  timed out/evicted first) — device work wasted.
- `dispatcher_busy` ≈ exec time / wall; >100% readings in the
  30 s tick are a known cosmetic artifact of that timer.
- `service_ewma` > measured CPU cost (see `cpu_cost_ms_measured`
  in `/ocl report`) means the lane is slower than CPU right now.
- `program_cache=hit:0/build:N` with load enabled means the
  child marker is missing (run `wgocl-probe` once or check the
  banner line); `corrupt>0` means entries failed validation and
  were rebuilt.
