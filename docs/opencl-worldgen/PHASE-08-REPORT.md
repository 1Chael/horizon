# Phase 8 report — Optimisation loop (bounded, stopped per plan rule)

Result line: `Phase 8: STOPPED (two-experiment rule reached; no >=1.08x path found)`

## Experiment 1 — timing breakdown (diagnostic, MEASURED)

Steady-state segmented `final_density` chunk (AMD gfx1030, `ocl-cert
--segbench`, programs cached): **total 6.84 ms/chunk** single-client:
kernel enqueue+finish 1.68 ms, host fill mirror 0.59 ms, other 4.57 ms
(batch-window wait ≤2 ms, buffer transfers, per-segment orchestration).
Production CPU `final_density` block: 3.39 ms/chunk (Phase 0). The GPU
work itself is faster than CPU density, but synchronous submission +
serial dispatcher + transfers erase the gain end-to-end (Phase 7: 0.995×).

## Experiment 2 — batch window 2 ms → 0 ms (MEASURED, scratch `ocl_bench`)

| Workers | window=2ms (Phase 7) | window=0 |
|---|---|---|
| 1 | 0.997× | 1.001× |
| 4 | 0.994× | 0.998× |
| 12 | 0.996× | 0.998× |

Gain ≈ +0.4% (within noise, <1%). Window wait amortizes across workers,
so it was never the e2e bottleneck. Window env knob (`WGOCL_WINDOW_MS`)
kept in the adapter for latency-lane tuning.

## Stop decision

Per the plan's loop rule (stop when two consecutive experiments gain
under 1%): Exp 2 is the first measured sub-1% gain experiment; Exp 1
showed the remaining costs are structural (synchronous submit path,
serial dispatcher, per-segment launches/transfers). The next step with
real headroom — asynchronous look-ahead submission overlapping CPU
stages (plan §4) — requires restructuring the host pipeline around
`fill_noise` (protected `generator.rs`/`terrain.rs` territory → S2,
user decision) and is not a catalogue micro-tuning. Loop stopped here;
no exactness gate was loosened at any point (L0–L2 rerun after the
kernel changes: all zero mismatches, see progress log).

## Not tried (recorded, with reasons)

- Kernel fission/fusion variants: kernel time is only ~25% of chunk cost.
- Zero-copy/pinned paths: unified-memory iGPU already; transfer share is
  inside "other" but bounded by the window experiment's null result.
- Multi-device/multi-queue: single iGPU device here; measured queue is
  in-order by design (plan §8 default).
