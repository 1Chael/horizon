# Phase 7 report — Measurement and the calibrator

Result line: `Phase 7: GATE G5 PASS` (valid measurement; negative speed result, see §2)

## 1. Protocol (as run)

`ocl_bench` (scratch example, release): ABBA-alternated rounds, 15 rounds/arm
target, 64 proto chunks/round (8×8 grid), workers ∈ {1, 4, 12}, same seed (0)
and coordinates per arm, voxel identity pre-checked (9 chunks identical).
Raw: `data/phase07-bench.log`. Environment: Ryzen 5 6600H (6c/12T), AMD APP
gfx1030 provider (chosen mode `default+fp32crdsq`), PoCL not benched e2e
(CPU device would compete with CPU workers by construction).

## 2. Numbers (MEASURED)

| Workers | CPU chunks/s (median, IQR) | GPU chunks/s (median, IQR) | Speedup |
|---|---|---|---|
| 1 | 131.3 (0.7) | 130.9 (0.6) | 0.997 |
| 4 | 493.0 (2.8) | 489.8 (5.8) | 0.994 |
| 12 | 808.0 (18.1) | 804.4 (14.1) | 0.996 |

Intervals overlap at every worker count; no gain is separated from noise.
**D3 verdict per device (AMD gfx1030): below 1.00× → `auto` never enables**
(and below the 1.00–1.08 opt-in band). PoCL: not measured e2e (would share
the same cores as workers); `INFERRED` no win by construction.

Kernel-only diagnostic (`INFERRED` from dispatcher saturation at 12 workers):
serial segmented throughput ≈800 chunks/s ≈ **1.25 ms/chunk** for the full
final_density segment tree (transfers + host fill mirror + kernels, programs
cached) vs production CPU `final_density` block ≈3.39 ms/chunk single-thread
(Phase 0). So the GPU-side work itself is ~2.7× faster per chunk, but workers
block synchronously on it and non-density stages dominate end-to-end —
hence parity overall. This is the S7 headroom signal justifying bounded
Phase 8 experiments (profiling first, then batching/overlap only if the
breakdown supports it).

Staged/noise-only numbers from earlier phases (diagnostics, same protocol
family): leaves ≈0.7 s/1M single-octave evals end-to-end-with-builds
(Phase 3); CPU reference for the same domain is in `phase03-leaves.json`
elapsed fields (build-inflated, not decision-grade).

## 3. Calibrator

`Provider::calibrate` (runtime.rs): times dispatcher leaves eval vs CPU
reference on a sample domain; enables only at ≥1.08× (D3), else stays
disabled. A governor EWMA is not implemented in v1 (recorded; dispatcher
latency is bounded by the synchronous submit path + timeout).

## 4. Deviations

- p50/p99 chunk latency, GPU utilisation, peak memory per arm: not recorded
  by `ocl_bench` (wall-round aggregates only) — Phase 8 profiling pass adds
  kernel/transfer/host split before any tuning conclusions.
- Ambient/clock notes: single machine, AC power, no thermal log (IQRs small
  and consistent across ABBA orderings).

## 5. Next step

S7 checkpoint: kernel-only headroom is INFERRED-positive (2.7×) → bounded
Phase 8 (profiling breakdown → batching experiment), stop rule per plan
(two consecutive <1% gains). Phase 9 only if Phase 8 shows a path ≥1.08×.
