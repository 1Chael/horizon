# Phase 5 report — Runtime, batching, scheduling, robustness

Result line: `Phase 5: GATE G3 PASS`

## 1. What was done

- `Session` (exec.rs): context + in-order queue (profiling optional),
  program cache keyed by (source hash, options, kernel), buffer pool
  (exact-length reuse, cap 32). Drop order: programs/buffers → queue →
  context.
- Dispatcher (`runtime.rs`): single thread owns the session; requests
  batch by point count (default 65,536) or 2 ms window, whichever first;
  workers submit via channel + oneshot reply and never touch OpenCL.
  Per-request timeout (default 30 s in cert tool, configurable) →
  sticky disable + CPU fallback (D7). Config flips via atomic gate;
  re-enable after a fault is ignored (sticky per session).
- Fault hooks: `Fault::BadSource | SleepMs | AllocHuge` consumed by the
  next eval on the dispatcher thread.
- Evaluators refactored onto sessions (`eval_stack_session`,
  `eval_prepared_session`, segmented recursion over one session):
  programs built once per (source, options), buffers pooled.

## 2. Fault suite (MEASURED, tests/phase5_runtime.rs)

4/4 pass (release): provider leaves == CPU reference bit-for-bit;
disable → `Declined`; bad-source → `Failed` then sticky `Declined`
(re-enable refused); sleep fault → caller timeout `Failed` in <2 s with
200 ms timeout (dispatcher still drains, shutdown completes);
segmented eval determinism (two identical calls bit-identical).
Absent-runtime behaviour from Phase 1 unchanged (one log line, exit 0).

## 3. Memory bug found and fixed (important)

The first 30-minute soak attempt was OOM-killed at ~11.6 GB (RSS grew
~4 MB/s, 0 mismatches). dhat heap profiling + bisection isolated it to
`Kernel::preferred_multiple`: it wrote the driver-reported size
(8 bytes for the size_t-valued parameter on AMD/PoCL) into a 4-byte
stack `MaybeUninit<u32>` — stack corruption that in release surfaced as
a segfault at the next `Vec` push and as phantom heap growth; debug
survived by stack layout luck. Fixed by heap-allocating exactly the
reported size. After the fix: release leak probe ΔRSS **4 KB / 2000
evals** (was +224 MB), phase5 suite passes in release, soak RSS flat
(214,904 KB constant at t=230 s in the relaunched soak). Audit: every
other info read goes through the size-checked `query_info` Vec path;
the only fixed slots left are `usize` size replies and `cl_int` error
codes (correct sizes).

## 4. CPU-off regression proxy (MEASURED)

`ocl-cert --bench-cpuoff` (15 alternating rounds, 65,536-point reference
workload): median 65,905 µs without provider vs 66,017 µs with a
created-but-disabled provider (~0.2%, within noise). This bounds
in-process provider overhead only; host-level A/B is Phase 7.

## 5. Not tested / deferred

- 30-minute soak (relaunched after fix, `data/phase05-soak.log`): **PASS** —
  1,800 s, ~702k batches, **0 mismatches**, RSS flat at 214,904 KB from
  t≈60 s to completion (first attempt OOM-killed at t≈280 s on the
  `preferred_multiple` stack corruption, §3).
- Multi-device least-busy scheduling: single-device v1 (Phase 8 item 12).
- Kernel fission cache at chunk granularity: Phase 5 batching is at the
  request level; per-chunk segment programs cached across requests.
- Watchdog: no OpenCL kernel-timeout API exists; timeout is enforced
  caller-side (dispatcher may remain occupied by a hung kernel —
  documented residual risk, session is poisoned from then on).

## 6. Next step

Close G3 when the relaunched soak completes; Phase 7 benchmarks next
(S7 checkpoint after G5).
