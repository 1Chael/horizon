# Benchmarks — protocol and results (including negatives)

## Protocol

- Fresh world per run, seed 0, `pause-when-empty-seconds=0`,
  dedicated server (no renderer) unless stated.
- Steady window: median of cumulative cps readings in the 20–40%
  window; final = whole-run average from the pregen JSON.
- Same-session CPU baseline required; alternating runs where the
  protocol says so. CPU clock cap recorded (power-saver ≈3.3 GHz,
  performance ≈4.5 GHz on the test machine; instantaneous
  `scaling_cur_freq` samples vary, the cap is the condition).
- Identity: region-file compare (volatile fields filtered) must be
  identical; zero-served runs are invalid (B8 guard).
- D3 thresholds (fixed before results): ≥1.08× → auto may enable;
  1.00–1.08× → opt-in only; <1.00× → stay off.

## Results (all same-session unless noted)

| Phase | What | Result |
|---|---|---|
| 7 | e2e sync/async GPU vs CPU @1/4/12 threads | 0.997/0.994/0.996× (later shown vacuous, see below) |
| 11.7 | ABBA 15 rounds, workers {1,4,6,12} | best hybrid 0.92× @12; all <1.00× |
| 13 | feeder-ahead + event reads + multi-feeder | baseline 0.59× → best 0.74× steady |
| 14 | soak + batched replay | soak clean; batched wall 1.83–2.11 ms/chunk → NO-GO vs ≤1.0 ms criterion |
| 15 | sweep + verdict r2048 | GPU 401.6 steady vs CPU 409.5 (0.98× steady, 0.90× final) |
| 16 | per-clock r2048 | 3.3 GHz: 392.4 vs 429.4 (0.91×); 4.5 GHz: 449.8 vs 511.9 (0.88×); Auto shed at both clocks |
| 16 | fission A/B (real flow) | 403.7 final vs 422.3 non-fission — worse, default off |
| 16 | copybench | mapped read 1569.61 GB/s vs pageable 18.68 GB/s; saving <0.03 ms/chunk |

Kernel facts (Phase 16, `llvm-readelf` on our own binaries):
fused outer `eval_root` vgpr_count=256 (max), vgpr_spill≈2,990,
private 6,656 B/workitem; coarse segments vgpr 70/12, private 0;
fills vgpr 25–34, private 0. Points/chunk (Phase 15 audit):
mono 104,429 (outer 98,304 + coarse 6,125), fills 5×98,304 —
same counts as CPU.

## Vacuous-benchmark lesson (Phases 6–8)

An unsupported aquifer root was submitted to the GPU session and
fault-poisoned it, so later "GPU" benchmarks served ~0 volumes
while reporting timings as if the lane were active. The audit
(Phase 11.0) corrected the record. Phase 17 adds loud guards:
harness modes fail on zero served, and pregen summaries print an
explicit WARNING when an enabled lane served zero final_density
volumes. **Never trust a GPU benchmark without a served count.**

## Client frame time

Phase 18 P7 (redo of Phase 17 B3; horizon-ctl offscreen flights,
fresh world per run, 20 s fixed flight, alternating lane off / on
at duty 0.5):

- 5 pairs, frames only: median avg **8.39 ms off vs 8.37 ms on**;
  median p99 **10.01 vs 9.34**.
- 3 pairs with chunk counts and CPU sampling: median **4.40 ms per
  generated chunk off vs 4.47 ms on** (+1.6%, noise); p99 10.84 vs
  9.32; generated 4,423-4,919 off vs 3,889-4,537 on; worker CPU
  ~127% off vs ~321% on.

The Phase 17 B3 "improvement" (3.04 → 1.66-1.98 ms) was a confound:
a slower lane generates fewer chunks, so frames carry less work.
With equal chunk counts it does not hold. Statement: **no harm
observed; no benefit claimed.** The render duty-cycle cap defaults
to 0.5 in the client, 1.0 (uncapped) on dedicated servers.
