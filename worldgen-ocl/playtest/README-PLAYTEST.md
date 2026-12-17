# OpenCL worldgen play-test kit (Phase 12a)

This kit lets you try the experimental OpenCL world-generation path in the
real game client, for correctness and feel. It is **exact-or-off**: wherever
the GPU path cannot be used, the game computes on CPU exactly as before, and
wherever it does compute, results are bit-identical to CPU (verified by the
checks below). It is **measured slower than CPU** on the test machine
(roughly 0.5–0.9× depending on mode and worker count), so this is a
correctness/feel test, not a speed test.

## Build (one command)

From this `playtest/` directory:

```
./playtest.sh
```

That creates a scratch copy of the pinned Horizon commit
(`sunrise-latest/worldgen-ocl/playtest/work/horizon-wt`), applies the patch
series (`0001` core hook, `0002` world adapter, `0003` entry hook), and
builds the client in release. Your main Horizon checkout is not touched.
Add `--protected` to also apply the per-pipeline provider injection edit
(described under “What is not supported” below). Add `--clean` to rebuild
the scratch tree from scratch.

## Prerequisites

- A working OpenCL runtime with at least one eligible device. Check with:

  ```
  cargo run --release -p ocl-cert -- --probe   # from sunrise-latest/worldgen-ocl
  ```

  You want a device line that says eligible with mode
  `default+fp32crdsq` (AMD + PoCL passed on the test machine; rusticl is
  blocklisted). If no device is eligible, the game simply stays on CPU.
- Close other GPU-heavy applications (including any other mod doing GPU
  work) before any timing comparison: two OpenCL workloads on one GPU make
  timings meaningless.
- A **throwaway world**. Do not test in a world you care about.

## Run it (same binary, same world/seed/coordinates)

CPU baseline:

```
WGOCL_ENABLED=0 /path/to/work/horizon-wt/target/release/horizon-client
```

OpenCL path:

```
WGOCL_ENABLED=1 /path/to/work/horizon-wt/target/release/horizon-client
```

You will see a banner at startup (`Experimental — exact-or-off … Use a
throwaway world`) only in the second mode. Add your usual launch flags
/world selection after the binary path in both cases.

Optional shadow mode (dual-compute every volume on GPU and CPU and
compare; slower; in release a mismatch falls back to the CPU result and
is counted, not fatal):

```
WGOCL_ENABLED=1 WGOCL_SHADOW=1 /path/to/work/horizon-wt/target/release/horizon-client
```

Operating modes (`WGOCL_MODE`, default `force` in this build):

- `force`: use the GPU whenever its programs are built and it answers
  within `WGOCL_MAX_WAIT_MS` (default 50 ms); otherwise CPU. Bounded:
  workers never wait unboundedly. Chunk generation additionally uses a
  feeder-ahead cache (the streaming scheduler submits upcoming chunks'
  density work early); `WGOCL_LOOKAHEAD` sets how far ahead it looks
  (default 64 queued chunks) and `WGOCL_COLLECT_GRACE_MS` (default 15)
  bounds how long a worker waits for a prefetched volume before
  computing it on CPU.
- `auto`: calibrator-gated — the provider measures its own service
  time after background warmup and disables itself if the predicted
  combined gain is under 1.08×; the governor also sheds sync fills
  whose recent service time exceeds the CPU cost
  (`WGOCL_CPU_COST_MS`, default 3.39).
- `off`: provider not started; everything is CPU.

Program binaries are cached on disk under `~/.cache/worldgen-ocl/programs`
(`WGOCL_PROGRAM_CACHE` to move it, empty to disable) and validated by a
known-answer probe before use. *Loading* cached binaries is opt-in
(`WGOCL_PROGRAM_CACHE_LOAD=1`) because AMD's driver crashed the process
when loading them in our tests; storing happens regardless, and startup
uses background compilation either way.

## What to look for

Every 30 seconds (and once at exit) the client prints a `[wgoCL]` counters
**table** to stderr, and the same data is available in-game with
`/ocl status` (`/ocl reset` zeroes the per-root counters, `/ocl off`
disables the provider for the session; F3 shows two compact `OCL`/`CPU`
lines while the debug screen is open). At startup the client prints a
banner block with the selected platform/device/driver, mode, build
options, FP64 availability, compute units, memory, env overrides and
queue/governor settings, plus one `skip …` line per platform/device that
failed the probe (e.g. rusticl). A healthy session shows rows like:

```
[wgoCL] tick final=530/531 served=4505 shadow=0/0 mismatched=0 ...
[wgoCL] roots: name req served | not_ready timeout dynamic unsupported point shed fault other | point-samples
[wgoCL]   final_density            req=531 served=530 | 0 0 1 0 0 0 0 0 | point=0
[wgoCL] kernels: name launches points enqueue_ms device_ms
[wgoCL]   mono_segment       launches=N points=M enqueue_ms=... device_ms=...
[wgoCL] queue: pending_async=0 batch_ewma_ms=... transfer_mb=... transfer_ms=... | cpu: workers=... process_cpu_pct=...
```

How to read the numbers (plain language):

- `served`: volumes the GPU filled. `req`: volume requests for that root.
  Point samples (single-point climate/biome queries) are counted
  separately under `point=` — those always run on CPU by design.
- Decline reasons: `not_ready` = programs still compiling in the
  background (first seconds); `timeout` = GPU did not answer within
  `max_wait`; `dynamic` = blended/beardifier chunk; `unsupported` =
  root the tier cannot serve; `shed` = governor said CPU is faster;
  `fault` = provider errored. All declines compute the identical
  result on CPU.
- (Legacy aggregate counter `declined_fill_false` in older logs counted
  *every* decline above for any root — mostly unsupported roots and
  point-sampled roots; it was not an error signal by itself. The
  per-root table replaces it.)
- What the original “first tick” meant: `final_calls=4 final_served=0`
  30 s into startup was the cold-start stall this kit fixes: workers
  blocked behind synchronous program compilation and an unbounded
  queue. With background warmup, early fills decline instantly to CPU
  (`not_ready`) and the GPU takes over once compiled; `fault_disabled`
  stays false and serving then climbs normally (exit tick in that
  session: 1926 served).
- `shadow_mismatched` must stay 0 in shadow mode.
- `fault_disabled=true`: the provider hit a hard error and stuck to
  CPU for the rest of the session (exact-or-off by design); restart
  to retry.

## Pregen benchmark (`/pregen`, patch 0004)

The playtest build enables Horizon's `/pregen` command (and `/ocl`)
when `WGOCL_PREGEN=1` is set (otherwise `--pregen` / `horizon-pregen=true`
still work as upstream). Same seed/center/radius in two throwaway
dedicated worlds, one command each way via the kit script (radius in
blocks; 128 → 289 chunks, 256 → 1089 chunks):

```
./pregen_ab.sh <client-resources-dir> 128
```

It drives the dedicated server console (`pregen start …`), prints the
command's own chunks/s progress, writes a JSON summary per run to
`wgo-logs/` under each throwaway world (override with
`WGOCL_LOG_DIR`), then compares the saved region data chunk-for-chunk
(volatile timestamp/UUID fields filtered) and reports identical counts.
Note: a dedicated-server run needs the provider to serve without a
client-side registration, so build with `--protected` for these runs.

## Automated A/B compare (recommended first check)

Generates the same fixed area twice (CPU, then GPU) into throwaway output
directories and compares every chunk byte-for-byte:

```
./ab_compare.sh <client-resources-dir> 0 5
```

Example output: per-chunk identical/different report, the GPU run's
`served_fraction`, and a PASS/FAIL line. Any `DIFFERENT` chunk is a hard
stop: report the seed and the chunk coordinates printed.

## What is not supported

- **End `final_density`** declines to CPU (unsupported graph nodes).
- **Blended/dynamic chunks** (chunk blending, beardifiers) decline to CPU.
- **One seed/settings per process** unless built with `--protected`:
  without the protected edit, the GPU provider is registered for a single
  settings+seed at startup; other seeds/dimensions in the same process
  use CPU for `final_density`. With `--protected`, providers are created
  per pipeline (settings+seed) automatically.
- Aquifer `surface_level`, `depth`, `exclusion`, `chunk_surface_level`,
  and nether `temperature`/`vegetation` roots decline (unsupported).
- No speed benefit is claimed anywhere: expect slower chunk generation.

## Turning it off

`WGOCL_ENABLED=0` (or unset) — the same binary runs the unchanged CPU
path. There is no config file and nothing is enabled by default.

## Reporting a problem

Please include, with **no account identifiers or personal paths**:

1. The output of `ocl-cert --probe` (device lines are enough).
2. The exact mode (`WGOCL_ENABLED`, `WGOCL_SHADOW`) and seed/coordinates.
3. The `[wgoCL]` counters lines from your session log.
4. If shadow mode caught a mismatch: the `shadow_mismatched` count and
   the chunk coordinates; if the A/B script reported differences, its
   `DIFFERENT:` lines.
