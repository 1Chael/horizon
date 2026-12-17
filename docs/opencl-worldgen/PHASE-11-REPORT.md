# Phase 11 report — audit, breadth, async look-ahead, and the W3 verdict

Result line: `Phase 11: DONE — W1/W2/W4/W5 PASS, W3 FAIL (measured <1.00x in every configuration; D3: auto never, opt-in threshold not met). Phase 8 stop corrected (was vacuous).`

Programme context: continuation of Phases 0–10 (`PHASE-10-REPORT.md`), goal "make W3 work"
via counters-first audit, breadth/sanitizer closure, cross-chunk batching, device-side fill,
async look-ahead + hybrid scheduling, full-suite exactness with GPU active, and a final
ABBA verdict under the unchanged D3 thresholds (auto ≥1.08×, opt-in 1.00–1.08×, never <1.00×).
Licence set to MIT (user decision); protected-file edits scratch-only
(`proposed-protected-edits/generator.rs.patch`, +41 lines, insertions only).

## 1. Truth audit (11.0) — Phases 6–8 were vacuous

Counters were added twice: wrapper `BatchCounters` (horizon-core) and runtime
`ProviderStats` (served/batches/points/kernel+fill ns/launches/declines).

Root cause found: the adapter submitted the unsupported aquifer `surface_level` root
(Surface node). The eval error fault-poisoned the whole provider session (sticky
fault-disable), so **every later segmented request was declined**. Consequences:

- Phase 6 L3 (`final_served=0` before fix) and Phase 7 e2e (~0.995×) measured a GPU
  path that served ~0 `final_density` volumes. Both conclusions were **vacuous**.
- Phase 8's stop rule ("two consecutive optimisation experiments <1%") was also unmet:
  experiment 1 was a diagnostic, not an optimisation. The stop was recorded honestly
  here as *not triggered*; the Phase 7/8 reports should be read with this correction.

Fix: `worldgen_ocl::graph::segmented_unsupported_reasons` classification pre-check in the
adapter declines unsupported roots per-root **without submitting** (an unsupported root
must never enter the dispatcher). After the fix: L3 seeds 0–3 `final_served` = 100% of
eligible, 0 voxel mismatches; shadow seed 0: 965 compared / 0 mismatched. True
synchronous e2e at audit time: **0.52× @1, 0.29× @4, 0.18× @12 workers**.

Eligible-cost accounting (11.0.4): served roots in a real pipeline are `final_density`
(and a few aquifer roots); declined-at-classification roots include
`aquifer.surface_level`, `depth`, `exclusion`, `chunk_surface_level`, and (nether)
`temperature`/`vegetation`. Dynamic-field contexts (blender/beardifier bound) decline
in the wrapper — observed in nether breadth (e.g. seed 4: 20 dynamic declines, still
0 mismatches, served_fraction 1.000 of eligible).

The 1.25 ms vs 6.84 ms conflict (11.0.5) resolves as: 6.84 ms was the true
single-client segmented latency (old path); the "~800 chunks/s serial throughput"
inference in Phase 7 was invalid because nothing was being served.

## 2. Breadth and memory safety (11.1)

- Tier 1b breadth via full-pipeline L3: **overworld 50 seeds × 123 chunk positions**
  and **nether 50 × 123**, 0 mismatches, served_fraction 1.000 of eligible
  (27,465 `final_density` volumes served in total). End: 10 × 27, 0 mismatches,
  0 served — `final_density` there is unsupported (Slice/EndIslands), correctly
  declined by classification.
- Three overworld seeds initially timed out under 4-process parallel contention
  (0 mismatches; teardown heap corruption on the pre-fix binary — NB-write staging
  could be freed at exit with work queued). Fixed (shutdown `finish()` before
  dropping staging; abort path finishes the queue); sequential reruns PASS clean.
- ASan (nightly, target-specific rustflags): full workspace test suite + 60 s soak
  pass with **no memory errors**. LeakSanitizer reports only allocations inside the
  AMD HSA driver. (valgrind not installed; ASan used instead.)

## 3. Batching, device fill, async (11.2–11.5)

Structural work, each step re-verified bit-identical (L0/L1/Tier1b suites, L3, shadow):

- Leaves batching curve: 2.37 ms/chunk @N=1 → 0.043 ms @N=256 (launch-dominated).
- Monolithic segmented evaluator: per-leaf device-buffer kernel args, segment results
  stay device-resident (no host round trips between segments, no per-segment finish).
- Device-side fill kernel (`kernels/fill.cl`, mirrors production repeated-add Y).
- Device-generated sample coordinates (no per-segment coordinate upload);
  prepared-graph, program-index, and permutation-buffer caches;
  non-blocking worldfield writes with session staging retained until readback;
  deferred cross-batch readbacks (carry); segmented batch collection drains the
  ready queue instead of waiting out the window (that wait alone cost ~2 ms/batch).
- Async tickets: fire-and-forget submit, bounded collect (grace, CPU fallback on
  miss — the plan's hybrid-lane semantics), pending cap 256, unknown/shed tickets
  decline softly (never fault-poison).
- Governor: dispatcher EWMA of batch execution (α=1/5) + shed of async prefetches
  when EWMA > 25 ms with backlog ≥32 after warmup (sync fills never shed).
- Per-pipeline injection: `DensityCompiler.batch_provider` →
  `ProviderSampler::new_with_provider` (per-pipeline wins over the process-global
  registry); `gpu_adapter::provider_for_data` caches one provider per
  (settings-content, seed); generator wiring is the scratch-only protected edit.
- Entry-point init hook: `gpu_adapter::init_from_env()` (env `WGOCL_ENABLED=1`)
  called from `horizon-client` main and both probe binaries' dispatch mains.
- `GeneratorWorker::prefetch_proto` (protected file, scratch-only) starts a chunk's
  `final_density` volume ahead of `generate_proto`.

Measured service after this work (AMD gfx1030, `default+fp32crdsq`):
segbench single-client latency 6.9 → **1.77 ms/chunk**; synthetic saturation
**1.64 ms/chunk (610/s)**.

## 4. Capacity model vs measured reality (11.2 early-stop, 11.7 verdict)

Model inputs (measured): T=7.62 ms @1 worker, d=3.39 ms removable density
(Phase 0), Ceff=6.14 effective cores (802/s @12), g=1.64 ms synthetic saturation.
Model optimum: gain ~1.32× at f≈0.55; ×0.85 safety = 1.12 ≥ 1.08 → early-stop rule
**not** triggered; 11.5/11.7 proceeded as planned.

Measured ABBA verdict (15 rounds/arm, workers {1,4,6,12}, seeds 0/1/2,
pregen size-32; voxel identity pre-checked on every run):

| arm | @1 | @4 | @6 | @12 |
|---|---|---|---|---|
| gpu-sync | 0.75–0.77× | 0.78–0.80× | 0.67–0.68× | 0.59× |
| gpu-async | 0.72–0.77× | 0.66–0.80× | 0.65–0.70× | 0.57–0.85× |
| hybrid f=0.5 | 0.87–0.90× | 0.79–0.86× | 0.71–0.72× | 0.71–0.89× |
| hybrid best (f=0.3, grace 1 ms) | — | — | — | 0.92× |

**Nothing reaches 1.00×.** W3 FAILS; D3 verdict: **auto never; opt-in threshold
(≥1.00×) not met** on this device/pattern. Pregen-style (size 32) hybrid: 0.88×.
Latency p50/p99 and CPU% are in the bench logs (`data/phase11-bench-*.log`).

Model reconciliation: the model's flaw is g. Synthetic saturation (submit-only
clients, deep backlog, bursts of 32) measures 1.64 ms; under the real worker
pattern the effective g is ~3.6 ms because the single dispatcher thread also pays
(a) host enqueue CPU per chain, (b) batch+carry+channel turnaround latency per
collect (measured collect waits: 16 ms unbounded @12 → 2.7 ms bounded),
(c) core steal from the 12 CPU workers (the dispatcher thread competes for the
same ~6 effective cores). With g≈3.6 ms the model itself predicts only ~1.15× —
and worker stalls at collect (even bounded) eat the remainder. The 0.85 safety
factor was not large enough for the pattern-transfer gap. Shared-power effect
was small (+0.9% CPU slowdown under unrelated GPU load).

Identified next steps if W3 is pursued again (not built here): event-based
readbacks with a feeder thread (workers never wait on dispatcher turnaround),
or a second dispatcher thread splitting enqueue from readback. Both are
restructures of the session-ownership design, not tuning.

W4 (host CPU-off): same-binary A/B (CPU arm samplers unbound while the provider
is compiled in and running) and `WGOCL_BENCH_NO_REGISTER=1` runs agree within
noise (757 vs ~780–815 chunks/s medians across runs/seeds). PASS (proxy-grade
evidence, as in Phase 10; the wrapper's per-call overhead is two atomics and a
fields check).

Calibrator: `combined_gain_estimate(t, d, eff_cores, g)` + `measure_segmented_service`
+ `calibrate_segmented` in `runtime.rs`, with unit tests pinning the synthetic
(1.64 ms → ~1.3×) and bench-effective (3.6 ms → ~1.15×) cases. The calibrator
documents that its model ignores turnaround latency; auto-enable must use the
bench-pattern effective g, not the synthetic one.

## 5. Full-suite exactness with GPU active (11.6)

**Stopped by user instruction** after ~27 min (2026-12-15 17:59) while 37
harnesses had completed; the remainder were not run. Setup: entry hook
(`init_from_env` in both probe dispatch mains + client main) with
`WGOCL_ENABLED=1`, per-probe `harness_counters` printed to stderr
(`WGOCL_PRINT_COUNTERS=1`), vanilla data prepared via `lab.py prepare/decompile`
from the local launcher jars into the scratch tree. One local workaround
(scratch-only, not in the patch series): `tools/parity.py` shim symlink→copy
fallback (filesystem rejects symlink creation).

Partial results (full log: `data/phase11-parity-all.log`):

- **37 PASS / 2 FAIL** of the harnesses that ran. Both FAILs are environment
  preparation gaps unrelated to this change (`ambient_sound`,
  `audio_attributes`: "Sound assets missing: run cargo run -p horizon-prepare
  -- sounds first"). No GPU-attributable failures.
- `chunk_generation` PASS (578 s smoke run + in-suite), with GPU counters
  proving real serving inside the probe: e.g. `final_calls=5687
  final_served=4614 final_declined_dynamic=1073 final_declined_fill_false=0`
  (declines are blended/dynamic chunks, which correctly use CPU).
- `blending` PASS with counters. The other passing harnesses do not exercise
  chunk density generation (`final_calls=0` — listed here with that reason,
  per the 11.6 gate wording).
- Aggregate across counter-printing probe runs: 21,389 / 26,226
  `final_density` calls served (remainder: dynamic-field declines and
  CPU-arm probes in the same harnesses).

Gate 11.6 as written (whole suite, 0 regressions) is therefore **partially
met**: every harness that ran passed exactness with the GPU path active and
serving; the suite was stopped before completion at the user's request.
Rerunning to completion needs `horizon-prepare -- sounds` for the two audio
harnesses and ~1–3 h of suite time.

## 6. Licence

MIT (user decision), `license = "MIT"` in both manifests + top-level `LICENSE`.
Provenance vs Horizon's MIT→LGPL-3.0-or-later change (2026-11-15, `fb1135c6020`):
all mirrored logic (Perlin sampler, fill mirror, spline/Java-semantics helpers)
predates the change (host files originate 2026-10-06…18). Ambiguity spot-marked in
`LICENSE-MEMO.md` (line-level post-change host edits not separately audited);
not legal advice. Horizon patches stay under Horizon's licence.

## 7. Suite results (11.6) — see §5 (partial, stopped by user)

## 8. Deliverables and open questions

- Patch series regenerated and verified to apply cleanly in order on pristine
  `cbb08efd3ef`: `0001-core-provider-hook.patch` (418 lines),
  `0002-world-adapter.patch` (906), `0003-entry-hook.patch` (132, new;
  includes the Phase 12a playtest banner/counters timer in client main).
  Protected-file edit saved separately:
  `proposed-protected-edits/generator.rs.patch` (73 lines, insertions only;
  `terrain.rs`, `perlin.rs`, `interpolation.rs` untouched everywhere).
- Dev tools updated in `patches/horizon/dev-tools/` (`ocl_bench.rs`,
  `opencl_shadow_check.rs`).
- Scratch worktree removed after regeneration; main Horizon checkout left in its
  pre-existing dirty state. Nothing pushed or posted in Phase 11.
- Local-only scratch workaround NOT in the series: `tools/parity.py` shim
  symlink→copy fallback (this filesystem rejects symlink creation).
- Open questions for the user: none blocking. Optional follow-ups if W3 is
  revisited: feeder-thread/event readbacks (§4), production scheduler prefetch
  wiring in client streaming (hook point identified: `GeneratorWorker::prefetch_proto`
  callers in `streaming.rs`/`vanillagen.rs`), and a PoCL-CPU-device run of the
  11.7 protocol (device there shares host memory; turnaround costs differ).
