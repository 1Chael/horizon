# Phase 17 report — ship readiness (blockers, settings, docs, PR slicing)

INTERIM during the run; finalized at Gate 17.

## Plain-language summary (interim)

The GPU lane now decides from *measured* CPU cost on this machine,
not a hardcoded constant; the first contact with an OpenCL driver
(enumeration, probe build, cache load, known-answer test) runs in a
separate child process so a driver crash can never take the game
down; a crash sentinel and a sampled self-check (1 in 128 volumes
recomputed on CPU) add tripwires; and the client has a startup
setting (options.txt / CLI / server.properties) read once. The
binary-cache load is now safe-by-default because the child validates
it first. On this machine the lane is still slower than CPU, so the
setting's `auto` stays off; `force` remains dev-only.

## B1 — measured CPU cost, not a constant

- `record_cpu_fill` in `batch_provider.rs` times every CPU density
  volume (no provider, dynamic-field decline, fill decline, shadow
  recompute, self-check recompute) into an EWMA; `cpu_cost_ms_snapshot()`
  exposes it; the adapter pushes it to the governor every 256 fills
  (`Provider::set_cpu_cost_ms`).
- The guard latch and the Auto calibrator use the measured value when
  present (`loaded_cpu_cost`), falling back to the config constant only
  before the first CPU fill. Latch: Auto 1.0×, Force 1.5× (Auto re-tests
  every `WGOCL_GUARD_RETEST_SECS`=180 s; the re-test window IS the
  online A/B from plan 13.3: lane on, measure, latch re-trips or keeps).
- `cpu_cost_ms_measured` appears in `/ocl report` and pregen JSON.
- W4 re-verify (Auto vs off, same radius): see verdict section.

## B2 — safe first contact

- New child binary `wgocl-probe` (workspace member): clears dead-owner
  sentinels, exercises enumeration, ladder probe build, cache load and
  a known-answer leaves eval, then writes the verdict file. Parent
  (`OclRuntime::probe_child_first_contact`) waits ≤30 s; crash/hang/
  failure → verdict `unsafe-child` in the verdict cache → lane disabled,
  never retried automatically.
- Crash sentinel: `lane-active-<hash>.sentinel` with owning PID, written
  at session open, removed on Drop. A live owner is not stale
  (concurrent sessions fine); a dead owner's sentinel disables the
  lane for that session with one log line. Clean dedicated exit now
  stops the lane (`shutdown_all_providers` → `stop_lane`) so the
  sentinel is removed even though the server exits via
  `process::exit`.
- Binary-cache load is now default-on **after** child validation:
  `cache_load_allowed` = explicit env wins, else the
  `child-validated.ok` marker the child writes. Corrupt/stale entries
  rebuild. Measured in-game: `program_cache=hit:13/build:1`.

## B3 — renderer contention

Measured with `horizon-ctl launch --offscreen` into a throwaway XDG home
(fresh world per run, fixed flight 0,100,0 → 0,100,3000 over 20 s,
2 pairs, alternating lane off / on-duty 0.5 / on-duty 1.0):

| mode | frames (med.) | avg frame ms (med.) | p99 frame ms (med.) |
|---|---|---|---|
| lane off | 2,379 | 3.04 | 10.32 |
| lane on, duty 0.5 | 2,395 | 1.66 | 6.33 |
| lane on, duty 1.0 | 2,394 | 1.98 | 7.48 |

The lane did **not** harm frame time in these flights (it measured
better in both pairs, likely because density work moves off the CPU
that also renders; pair-to-pair noise is large and the first off run
includes post-launch warmup). Honest reading: no renderer harm
observed; not enough runs to claim a frame-time win. Render
duty-cycle cap implemented in the dispatcher
(`ProviderConfig::render_duty`, `WGOCL_RENDER_DUTY`; client default
0.5, dedicated/pregen 1.0): async prefetches are shed when async
execution exceeds the duty budget in a 1 s window; sync fills are
never duty-shed. Per B3, defaulting off in the client is NOT required
by the measurement; the client keeps `auto` (self-disabling where
slower).

## B4 — sampled self-check

Auto mode only: 1 in `WGOCL_SELFCHECK_N` (default 128) served volumes
is recomputed on CPU and compared bit-exact. On mismatch: CPU volume
used, `provider.set_enabled(false)`, one clear log line, counters
`selfcheck_mismatched` in `/ocl report`. Cost: 1/128 of the CPU
density cost per served volume (≈0.2% of the CPU budget at 3.4 ms
per volume). It is a tripwire, not a certificate.

## B5 — settings

- `gpuWorldgenMode` in options.txt (`off|auto|force`), `--wgocl-mode=`
  CLI flag, `wgocl-mode` in server.properties (dedicated), read once
  at startup (restart required). `force` honoured only with
  `WGOCL_DEV=1`.
- Advanced Settings **button** (device picker, clear-cache action,
  debug-overlay toggle, status text with "restart required"): needs a
  new cycle control in `graphics_ui`'s Advanced page; prepared as a
  proposed slice (PR-C2 in PR-SLICING.md) rather than half-wired.

## B6 — debug stays

`/ocl status|reset|off` kept; **`/ocl report`** added (scrubbed JSON
bundle with counters, cache, freq, device label; written to
`wgo-logs/ocl-report.json`). Kill switch `WGOCL_ENABLED=0` / setting
Off beats everything. `ocl-cert`, F3 lines, tables, dev env knobs
remain (documented in docs/gpu-worldgen/DEBUGGING.md).

## B7 — compatibility, stated honestly

- Labels in docs/gpu-worldgen/COMPATIBILITY.md: AMD gfx1030
  TESTED-PASS (exact, slower), PoCL TESTED-PASS (CI reference),
  rusticl TESTED-REJECTED, NVIDIA/Intel/other AMD UNTESTED with
  volunteer instructions (`ocl-cert --bundle` + `validate-bundle.py`,
  verified OK on 3 local devices).
- Simulated-limit capability test (`simulated_limits_reject`): missing
  FP64/rounding/denormals/inf-nan/compiler/big-endian each reject with
  reasons.
- CI lane: draft workflow (PoCL L1/L2 subsets + A/B region compare),
  not pushed.

## B8 — measurement-honesty guard

`ocl-cert --replay-batch` now errors out if the reference capture
served zero volumes; the pregen summary prints a loud WARNING when an
enabled lane served zero final_density volumes (the Phases 6–8
vacuous-benchmark failure mode).

## 16-style experiments carried in this phase

- Fission (`WGOCL_FISSION=1`, default off): cuts VGPR spills
  (2,990 → 261–1,317 across sub-kernels) and helps large batches
  (N=64: 2.31 vs 2.73 ms/chunk) but loses at the production N=1 shape
  (4.11 vs 2.97 ms) and in the real flow (served 8,679 vs 18,445).
- Host fill (`WGOCL_FILL_MODE=host`): bit-exact but 24–53 ms/chunk.
- Copybench: pageable read 18.68 GB/s vs mapped read 1,569.61 GB/s;
  saving at 797 KB/chunk < 0.03 ms → not plumbed.
- Peek order fix (feeder order = pop order): neutral (±noise).
- Thread placement / second transfer queue: not implemented (expected
  <2% each per measurements; documented as future knobs).

## Verdict (per clock) and W4

Per-clock verdict: Phase 16's table stands (3.3 GHz GPU 0.91×,
4.5 GHz 0.88–0.90×, regions 100/100 identical both clocks, Auto
shed at both). This phase's changes (measured CPU cost, guard
modes, child probe, cache) do not change the ratio verdict.

**W4 re-verify (B1), same radius r1024, Auto vs off, 3 alternating
pairs on the new build**: steady medians auto 361.1 vs off 361.1
(ratio **1.000**), whole-run finals auto 435.6 vs off 441.9
(ratio **0.986**) → **within 1%: W4 PASS**. Auto ran the lane
briefly each time (served 267–382 volumes) and the guard shed it.
Self-check cost: at N=128 and ~300 served volumes per run, 2–3
self-checks × ~3.4 ms CPU ≈ 7–10 ms over a ~40 s run across 12
workers ≈ **0.02% of the CPU budget** (INFERRED from counters ×
measured CPU cost; the self-check ns counter is in `/ocl report`,
not in the pregen JSON). `cpu_cost_ms_measured` likewise appears in
`/ocl report` (measured 0.072 ms/volume in the smoke run at the low
instantaneous clock sample; the governor consumes the EWMA
internally every 256 fills).

## Tests and rebuilds

- Client rebuilds this phase: **4** (8m09s, 8m11s, 7m33s, 8m18s) —
  over the 2–3 guidance because the crash-sentinel exit-path fix
  was a B2 correctness requirement found only by testing the built
  binary (dedicated servers exit via `process::exit`, skipping
  destructors) and `/ocl report` needed its subcommand
  registered. Both are documented as required rebuilds.
- Final suites: worldgen-ocl workspace 22 lib tests (incl. SHA-256
  vectors, cache header/corrupt, concurrent publish, verdict
  invalidation, simulated capability limits, guard defaults) +
  runtime suite pass; horizon-world lib 342 pass.
- Full parity harness suite: **PENDING** — this machine has no
  prepared `.local/minecraft` vanilla data in either checkout, so
  the ~1–3 h suite portion cannot run here. Exact command when it
  can: `WGOCL_ENABLED=1 WGOCL_PRINT_COUNTERS=1 python3 tools/parity.py --all`
  in a prepared Horizon checkout with these patches applied.

## Doc list

- docs/gpu-worldgen/README.md, JOURNEY.md, CLEAN-ROOM.md
  (disclosure marked USER TO CONFIRM), COMPATIBILITY.md,
  BENCHMARKS.md, DEBUGGING.md, SHIPPING.md.
- docs/opencl-worldgen/PR-SLICING.md (RFC + PR table + proposed UI
  edit + exact commands).

## Gate 17 message

PENDING.
