# Phase 12b report — startup stall, observability, `/pregen` benchmark

Result line: `Phase 12b: DONE — stall root-caused and fixed (background compile, bounded waits, governor shed); GPU path fully observable (banner, per-root/per-kernel tables, F3 lines, /ocl); /pregen benchmark works (GPU 0.70-0.90x, regions identical). W3 verdict unchanged.`

## 1. Stall reproduction and root causes (MEASURED)

Timeline instrumented via `WGOCL_TIMING=1` (banner, per-platform skip
lines, warmup completion prints, first-served timing) on `gen_area`
(seed 0, 5×5) plus the user's client log:

- Fixed startup cost dominates both modes: registry/data load ≈1.4 s
  before provider start; banner appears right after.
- Cold synchronous builds were the stall: the first sync fills queued
  behind per-segment program compilation on the single dispatcher
  (hundreds of ms, serialized), with workers blocked unboundedly
  (30 s timeout). Chunk creation requests many fills at once, so the
  whole spawn area stalls — matches the user's first tick
  (`final_calls=4`, all declined) 30 s in.
- Two further bugs found while fixing:
  1. Warmup of unsupported roots (climate roots) returned hard errors
     and **fault-poISONED the session permanently**. Fixed: warmup of
     unsupported roots is a no-op success; hard failures retry once
     before faulting; adapter no longer preloads unsupported roots.
  2. Profiling-queue creation fails on this AMD driver
     (`clCreateCommandQueueWithProperties` with the profiling flag),
     which made `Session::open` fail wholesale under `WGOCL_TIMING=1`.
     Fixed with a fallback chain (properties → plain 1.2 with flag →
     plain without profiling; device times then report 0 honestly).

## 2. Fixes (12b-1)

- **Background compile; CPU until ready.** Adapter preloads
  `final_density` first, then other supported router roots; the
  dispatcher compiles them in idle gaps. Requests for preloaded-but-
  unready graphs decline `not_ready` immediately (soft CPU fallback).
  Direct API users without preload compile inline on first use
  (unchanged semantics for tests/bench).
- **Program-binary cache (plan §8).** Binaries exported after source
  builds, stored atomically under `~/.cache/worldgen-ocl/programs`
  (keyed by source+options+kernel+device name|driver), validated by a
  leaves known-answer probe before trust. *Loading* is opt-in
  (`WGOCL_PROGRAM_CACHE_LOAD=1`, default off): measured process crash
  inside AMD `clCreateProgramWithBinary` on locally produced binaries,
  reproduced from both Rust and ctypes. Export on CPU (PoCL) devices
  crashes PoCL in-process, so the cache is disabled there entirely.
- **Bounded sync waits.** `max_wait` (default 50 ms,
  `WGOCL_MAX_WAIT_MS`): sync segmented fills that exceed it decline
  softly (`declined_timeout`, no fault) and compute on CPU.
- **Governor shed for sync fills (Auto).** Service-time EWMA per
  segmented request; when it exceeds the measured CPU density cost
  (`WGOCL_CPU_COST_MS`, default 3.39 ms) sync fills shed to CPU.
  The Phase 11 "sync fills never shed" rule is withdrawn.
- **Modes.** `WGOCL_MODE=off|auto|force`, playtest default `force`
  (use GPU when ready, within `max_wait`; never blocks unboundedly).
  `auto` calibrates after warmup (conservative: cold-build times are
  included, so it disables on this machine — measured
  `final_served=1` in the Auto bench run, i.e. correctly CPU-bound).
- **Platform allowlist.** Only probe-eligible devices are selected;
  each skipped platform/device prints one line with the rejection
  reasons; no context is created on ineligible platforms. Set env
  overrides (`RUSTICL_*`, `HSA_OVERRIDE_*` — the test shell had
  `HSA_OVERRIDE_GFX_VERSION=10.3.0` — and ocl-icd loader vars) are
  printed in the banner. The rusticl enumeration warning itself comes
  from the ICD loader enumerating all vendors; with ocl-icd,
  `OCL_ICD_VENDORS`/`OCL_ICD_FILENAMES` can exclude the Mesa ICD
  (documented in the playtest README).

## 3. Observability (12b-2)

- Startup banner: platform/version, device, driver, OpenCL version,
  mode + build options, FP64, compute units, global memory,
  host-unified flag, env overrides, tiers, `max_wait`, governor
  settings, other-GPU-app timing warning. Printed once per process.
- 30 s timer + exit summary (client): aggregate line, per-root table
  (requests/served/declines by reason/point-samples), per-kernel
  table (launches/points/enqueue ms/device ms from profiling events
  where the queue supports them), queue depth, batch EWMA, transfer
  totals, shadow counts, CPU context (parallelism + process CPU%),
  static stage-coverage line (biome/climate CPU, noise-density
  GPU+CPU, interp-fill GPU, surface/carvers/features/structures/
  light CPU) with the 3.39 ms CPU density reference.
- Per-root counters live in the wrapper (lock-free atomics; 14 known
  roots + other), including a new `point_samples` count that names
  the old confusing `declined_fill_false` mass: point-sampled roots
  are CPU by design. Legacy aggregate counters are unchanged.
- F3 overlay: two compact `OCL`/`CPU` lines at the top of the debug
  entries when enabled (unprotected `debug_lines.rs`).
- `/ocl status|reset|off` console commands (tree added to Horizon's
  own-commands block; requires `/pregen` gating on, which patch 0004
  enables under `WGOCL_PREGEN=1`).

## 4. `/pregen` benchmark (12b-3)

Found existing: `/pregen start|pause|continue|cancel|status`
(`game/commands/pregen.rs`), gated by `--pregen` /
`horizon-pregen=true`. Patch 0004 (playtest-only) enables it via
`WGOCL_PREGEN=1` (single-player arg parse + dedicated property site),
adds `/ocl`, F3 lines, and extends the finish report: GPU summary in
chat/log plus a JSON record under `WGOCL_LOG_DIR` (default
`wgo-pregen-logs/`). Kit script: `playtest/pregen_ab.sh` (dedicated
server, console-fed, both modes, region compare via
`pregen_compare.py`).

Measured (dedicated server, seed 0, throwaway worlds, port 25599):

| run | chunks | CPU chunks/s | GPU chunks/s | ratio | final served (GPU) | regions identical |
|---|---|---|---|---|---|---|
| radius 8 (128 blocks) | 289 | 110.9 | 97.8–99.5 | 0.88–0.90× | 530/531 | 4/4 |
| radius 16 (256 blocks) | 1089 | 231.5 | 161.2 | 0.70× | — (see JSON log) | 4/4 |

## 5. Verification (12b-4)

- A/B compare (`ab_compare.sh`, seed 0, 5×5): **identical=25
  different=0**, GPU `served_fraction=1.000`; early fills show the
  designed `not_ready`/`timeout` declines (1–2 per climate root)
  before warmup completes. Shadow spot-check: 201 compared,
  0 mismatched.
- ABBA once more at workers {4, 12} (Force, `max_wait` 50 ms):
  gpu-sync 0.74×/0.54×, gpu-async 0.72×/0.85×, hybrid f=0.5
  0.84×/0.86×. Bounded-wait expiry now makes pure sync *worse* than
  Phase 11 (wasted enqueue + CPU recompute); hybrid/async unchanged
  within noise. **No configuration ≥1.00×; D3 verdict unchanged**
  (auto never; opt-in not met). Auto mode measured: calibrator
  disables after warmup (by design, conservative), yielding ~1.0×
  CPU-equivalent throughput.
- Runtime test suite green throughout (incl. new cache/ready paths);
  patches verified to apply in order on pristine `cbb08efd3ef`:
  0001 (621), 0002 (1188), 0003 (197), 0004 (378) lines; protected
  files untouched by the series.

## 6. Notes

- The user's first-tick numbers are explained in the playtest README
  (cold compilation stall + legacy counter naming).
- Feeder-thread/event-readback restructure remains a listed future
  option only (Phase 11 report §4), not started.
- Nothing pushed or posted; scratch worktree left intact at the
  user's request (no cleanup performed).
