# Phase 14 report — crash fix, then chunk-batched go/no-go

Result line: `Phase 14: DONE — Part A crash fixed + hardened (soak clean); Part C NO-GO (replay wall 1.83-2.11 ms/chunk at N=64 vs ≤1.0 criterion; implied ceiling ×0.85 ≈1.03 < 1.08). Batched path not integrated. Auto guard keeps lane off.`

Plain-language summary for the user: the crash was a timer subtraction
that could underflow when the GPU took longer than the wait bound —
exactly the overloaded case. It is fixed everywhere such arithmetic
exists, provider panics now degrade to CPU instead of killing workers,
and a 27.5-minute force-mode pregeneration soak ran clean (0 panics,
regions identical to CPU). For speed: batching many chunks into single
kernel launches (tested standalone, bit-exact) cuts host overhead to
~zero, but the GPU's own arithmetic on this small iGPU still takes
~1.8–2.1 ms per chunk — above the go/no-go bar — so chunk-batched
launches were **not** integrated. Expected experience unchanged:
GPU lane slower than CPU; Auto mode disables itself and runs at CPU
speed.

## Part A — crash fix and hardening

Reproduction: `grace - elapsed` with elapsed > grace panics with the
user's exact message (`overflow when subtracting durations`,
core time.rs:1365) — replicated standalone with overflow checks on.

Audit list (every `Duration`/`Instant` subtraction in our code):

| site | was | now |
|---|---|---|
| adapter collect loop `grace - started.elapsed()` | **crash site** | `grace_remaining()` via `checked_sub` |
| pregen `pump_chunks` `(until - now)` | guarded by same-thread check | `saturating_duration_since` |
| runtime batch deadline | `saturating_duration_since` | already safe |
| exec `event_device_ns` | `checked_sub` | already safe |
| all other `elapsed()` uses | reads only | safe |

Hardening (a provider panic must never kill a generation worker):

- `fill_volume`/`prefetch_volume` wrapped in `catch_unwind`
  (`run_guarded`): panic → `declined_fault`, one log line, lane
  latched off for the session; worker computes on CPU.
- Feeder threads: per-batch `catch_unwind`; panic disables the lane
  and the thread carries on (or exits on drop).
- Dispatcher thread: whole body wrapped; on panic it logs, sets the
  shared fault flag, and exits — channels close, waiting workers
  decline immediately (verified: no hangs).
- Prefetch-state locks are poison-tolerant (`into_inner` recovery),
  so a panic while holding the cache lock cannot cascade.
- Classification is cached per root at provider construction (also
  removes the ~2% Auto-vs-off overhead measured in Phase 13: the
  per-fill graph walk; entry fast-path declines when the lane is off).

Fault suite additions: `Fault::Panic` dispatcher injection test
(panic → error return, lane disabled, shutdown completes, no hang);
adapter unit tests for `grace_remaining` expiry and the guarded
panic latch. All suites green (worldgen-ocl, horizon-world lib 342).

Soak (force mode, `RUST_BACKTRACE=1`): radius 6144 blocks =
591,361 chunks, fresh world, **27.5 min pregen wall, 0 panics** on
any thread; steady-state 318 cps; `final_density` served
418,375/640,008 (rest: bounded-wait timeouts → CPU, dynamic declines);
fault_disabled=false throughout. Region subset vs CPU world
(identical 4/4 interior region files after volatile-field filtering).

Auto vs off (3 alternating pairs, radius 1024): initial Auto runs
measured 315 vs off 395 steady cps (0.80×) because the calibrator —
fed steady-state (post-warmup-excluded) service samples — predicted a
gain and kept the lane on, while loaded service EWMA ran 5–9 ms.
Fix: the sustained-excess latch now applies in both Auto and Force
(>1.5× CPU cost over 3 checks × 200 batches → lane off client-side,
zero submit overhead). After tightening the Auto latch to 1.0× CPU cost (Force stays 1.5×),
all 3 Auto runs trip the latch (EWMA 3.6–5.0 ms > 3.39 ms sustained)
after ~850 served fills: steady-window medians 357–378 vs off
389–395 (the window is a cumulative average, so the pre-trip GPU
period drags it), but whole-run final averages are **437–440 vs
off 438–444 cps — within 1%**, meeting W4. The earlier ~2% Auto cost
was the per-fill classification walk, now cached per root.

## Part B — consistency corrections (Phase 13 report)

- “feeder on, grace 3 ms” steady range is 247–271 (table was right;
  the chat summary mixed steady window with final average).
- “~15 volume fills per chunk” counts *all* dispatcher volume
  requests per chunk (climate/aquifer sync fills included);
  `final_density` itself is one fused request per chunk
  (13.6 mono launches). Wording clarified in PHASE-13-REPORT.md.

## Part C — go/no-go on chunk-batched launches

### 14.0 Real request shape (from pregen JSON counters, force mode)

Per chunk (baseline 12b build, radius 1024): mono_segment 13.6
launches, fill_interpolated 5.3 launches, ~19 launches/chunk total;
dataset totals per run: mono points concentrated in the top segment
(98,304 pts/chunk) plus coarse lattice points; transfer ≈0.80 MB/chunk
(797 KB measured in replay, incl. readback); kernel arguments per
launch ≈12–18 (`clSetKernelArg` per leaf buffer + geometry), i.e.
~250–340 argument sets per chunk — the host-side cost the batching
test attacks. Roots by request share: final_density 1.15/chunk,
climate roots ~1.2/chunk each (×6), chunk_surface_level ~6.4/chunk
(unsupported, declined at classification, no device work).

Which Phase 11 claims were synthetic-only: the 1.64 ms/chunk
saturation service and 0.043 ms/chunk leaves batching came from
submit-only synthetic clients / leaf kernels. Under the real worker
pattern the effective service is ~3.6 ms/chunk (Phase 13 baseline),
dominated by turnaround and per-request host work, not arithmetic.

### 14.1 Batched replay results (`ocl-cert --replay-batch`, AMD gfx1030)

Same-shaped chunk batches through the batched mono/fill kernels vs
per-chunk segmented reference (bit-exact compare on every point):

| N | wall ms/chunk | host enqueue ms/chunk | launches/chunk | transfer KB/chunk | mismatches |
|---|---|---|---|---|---|
| 1 | 3.46 | 0.025 | 11.00 | 797 | 0 |
| 4 | 1.82 | 0.006 | 2.75 | 797 | 0 |
| 16 | 2.04 | 0.004 | 0.69 | 797 | 0 |
| **64** | **2.11** | **0.001** | **0.17** | **797** | **0** |
| 128 | 1.99 | 0.001 | 0.09 | 797 | 0 |
| 256 | 1.83 | 0.000 | 0.04 | 797 | 0 |

Reference (per-chunk segmented): 2.64 ms/chunk.

Implied ceiling at N=64 (g = 2.11 ms wall): with T=16.2 core-ms/chunk,
d=5.5 ms removable, 6.14 eff. cores → model gain ≈1.21×;
×0.85 safety = **1.03× < 1.08×**.

Go criteria at N=64: host CPU ≤0.5 ms/chunk **PASS** (0.001);
device+transfer wall ≤1.0 ms/chunk **FAIL** (2.11);
ceiling×0.85 ≥1.08 **FAIL** (~1.03); 0 mismatches **PASS**.

**Decision: NO-GO.** The batched path is not integrated into the
feeder/production flow (it remains in the standalone workspace as the
replay instrument). The device arithmetic itself (~1.8 ms/chunk on
this 3-CU iGPU) is the floor, and no launch-count reduction changes
it. Per §5 stop rule, no further restructure was started.

### 14.2/14.3 Not applicable (no-go at 14.1)

Final ABBA verdict remains Phase 13's: best GPU-serving configuration
0.74× steady-state; Auto keeps the lane off (≈CPU throughput);
`force` remains a test-only opt-in under the non-blocking rules.
