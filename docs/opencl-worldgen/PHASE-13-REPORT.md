# Phase 13 report — fix pregen throughput (GPU was 0.55× CPU)

Result line: `Phase 13: DONE (negative) — feeder + event readbacks + guard implemented and measured; best steady-state GPU pregen 0.74x CPU (278 vs 374 cps same session); Auto guard keeps the lane off by itself at CPU-equivalent throughput. No further restructure per §5.`

## 1. Baseline truth (13.0, MEASURED)

Reproduced with the Phase 12b playtest build, dedicated server,
`pause-when-empty-seconds=0`, fresh world per run, radius 1024 blocks
(129×129 = 16,641 chunks), 3 alternating pairs. Steady-state = median
of progress samples in the 20–40% window:

| mode | steady cps (3 runs) | median | final-avg cps |
|---|---|---|---|
| CPU (`WGOCL_MODE=off` path) | 378.1 / 382.4 / 371.9 | **378** | 435 / 419 / 436 |
| GPU (`force`, 12b code) | 212.9 / 222.4 / 225.6 | **222** | 262 / 254 / 259 |

Ratio **0.59×** — matches the user's 0.55–0.60× reading. (Final averages
run higher than steady windows because the band sweep starts with
cheaper edge rows; steady windows are the verdict metric.)

Profile of the GPU runs (JSON logs in `wgo-logs/`):

- Workers blocked on the GPU path: **~51% of worker wall time**
  (`fill_wait` ≈1.5 ms/call; the sync fill waits for dispatcher
  turnaround + device service).
- Dispatcher thread: **~89% busy** (one core), ~32k batches per run
  (≈2 completed fills per batch — turnaround-dominated, not batched).
- Kernel launches per chunk: mono_segment 13.6, fill_interpolated 5.3
  — GPU arithmetic is plentifully parallel; orchestration is the cap.
- Served fraction: final_density 17,779 served of 17,779+declines;
  `prefetch_accepted=0` in the user's log confirmed the look-ahead
  pipeline was never connected to the server scheduler (12b code was
  in the build; the 12b governor did not shed because the playtest
  default mode is `force`, which by design does not shed for speed —
  only `max_wait` bounds each wait).

Ceiling arithmetic (from these measurements): CPU steady 378 cps on
~6.14 effective cores ≈ 16.2 core-ms per fully generated chunk.
GPU-removable CPU work ≈ final_density 3.39 ms + climate/other served
volumes ≈ 5–6 ms total (INFERRED from served-volume counts). Perfect
offload bound ≈ 16.2/(16.2−5.5) ≈ 1.86× before costs; measured
dispatcher cost ≈ 89% of a core at 222 cps ≈ 4.0 core-ms/chunk, giving
a realistic ceiling ≈ 6.14e3/(16.2−5.5+4.0) ≈ **1.15×** if stalls are
eliminated. Above the 1.08× threshold but with little margin → proceed
(no early stop), target: remove the ~51% blocked time via feeder-ahead
submissions + non-blocking event readbacks.

## 2. Experiments (13.1–13.3 implementation status)

- 13.1 feeder: `Jobs::run` peeks queued `Generate` jobs (cap
  `WGOCL_LOOKAHEAD`, default 64) and prefetches via
  `ChunkGenerator::prefetch` (VanillaTerrain → `prefetch_proto`;
  Persistent forwards). Cache byte-bounded (default 256 MB,
  `WGOCL_CACHE_MB`), dedup before classification.
- 13.2 event-based readbacks: NB reads + completion polling in the
  dispatcher (staging owned per-reading; awaiting cap 256 with
  blocking fallback; `WGOCL_EVENT_READS=0` restores blocking).
  Enqueue of batch k+1 no longer waits on readbacks of batch k.
- 13.3 guard: Auto mode sheds sync fills over CPU cost (existing);
  Force mode latch trips at >2× CPU cost sustained (EWMA), shedding
  the lane instead of accepting 0.55×.

Experiment table (radius 1024 blocks, 129×129 = 16,641 chunks,
steady-state 20–40% window medians; CPU reference per session
372–397 cps across sessions — ratios use same-session CPU):

| config | steady cps | vs CPU | served final | blocked | disp busy |
|---|---|---|---|---|---|
| 12b baseline (sync, no feeder) | 222 (med of 3) | 0.59× | 93% | 51% | 89% |
| feeder off, event reads on | 231 | ~0.62× | 93% | 51% | 91% |
| feeder on, grace 3 ms | 247–271 | ~0.70× | 12–32%* | 20–37% | 40–73% |

(Steady-state medians; the same runs' whole-run final averages were
322–364 cps. An earlier chat summary quoted "247–323" by mixing the
steady window of one run with the final average of another — the
table values here are the steady-state ones.)
| feeder on, grace 15 ms | 282–295 | ~0.78× | 43–58% | 22–29% | 42–73% |
| feeder on, grace 30 ms | 291 | ~0.79× | 74% | 33% | 73% |
| feeder on, climate→CPU, grace 15 | 263–292 | ~0.75× | 57% | 21–28% | 40–44% |
| event reads off (feeder on) | 247–264 | ~0.70× | 15–18%* | 22% | 44–46% |
| **final config** (3 feeders, grace 15 default) | **278** | **0.74×** (CPU 374 same session) | 59% | 28% | 72% |
| Auto mode (guard) | 367 | ~0.98× | 0.1%† | 3% | 2% |

\* low served fractions in tripped-guard runs reflect the lane being
shed mid-run (see §3). † lane calibrated off at startup; throughput is
CPU-equivalent by construction.

Exactness: gen_area A/B identical 25/25 (served_fraction 1.000);
pregen region compares identical at radius 8 (4/4 files) and radius
16 / final-config pair at radius 64 chunks (36/36 files); shadow
201 compared / 0 mismatched. No S1 events.

## 3. Verdict

Per §5: implemented 13.1 (feeder-ahead producer with byte-bounded
cache, connected to the real streaming scheduler via `Jobs::run`
peek + trait-default `prefetch`), 13.2 (event-based readbacks with
completion polling, per-read staging ownership, device-resident
segments unchanged), and 13.3 (Auto calibrator + governor shed;
Force-mode sustained-excess latch). Best measured steady-state is
**0.74× CPU** — below the 1.00× floor for opt-in and far below 1.08×
for auto. The runtime guard in Auto mode keeps the lane off on this
machine (calibrator disables after warmup; measured ≈CPU throughput,
never the 0.55× regression). `force` remains available for testing
under the non-blocking rules (bounded waits, soft declines).

Why it still loses, in one paragraph: the feeder fixes *when* work is
submitted but the dispatcher+device still serialize every fill
(`final_density` is one fused chain per chunk at ≈1.7 ms device time;
the ~15 figure counts *all* dispatcher volume requests per chunk
including the climate/aquifer sync fills), and the collect moment is
governed by dispatcher turnaround (batch + carry + poll ≈ 5–30 ms
under load) rather than device time — so 25–45% of submitted chains
complete after the worker's grace expires and are discarded, while
workers still stall 20–30% of wall time on sync fills and grace
waits. Device kernel time itself is not saturated (enqueue totals
≈0.3 s per 50 s run; profiling timestamps unavailable on this driver
via the fallback queue). Closing the remaining gap would need the
feeder-thread/event design already built *plus* either device-side
batching across chunks (one launch per kernel per batch of chunks)
or removing climate fills from the dispatcher entirely — both are
further restructures explicitly out of scope after this verdict.

Workers experiment (§4.5): the dedicated pool already runs
logical-cores−1 workers (11 on this 12-thread machine; dispatcher is
the +1 thread). Mapped/zero-copy (§4.5/13.2.5): not pursued —
measured transfer (454 MB in 1.6 s at radius 8) is not the bottleneck
and the AMD binary-load/driver quirks made the mapped path risky for
no expected gain. Dispatcher priority: not attempted (unprivileged
nice only lowers; no SCHED_FIFO available).

Patch series regenerated and verified (apply-in-order on pristine
`cbb08efd3ef`): 0001 (639 lines), 0002 (1472), 0003 (219), 0004 (587,
feeder + `/ocl` + pregen summary/JSON + F3 lines); protected edits
remain scratch-only in `proposed-protected-edits/` (generator.rs
per-pipeline injection from Phase 11/12; no new protected edits in
Phase 13 — the feeder hooks unprotected streaming/trait paths).
Nothing pushed or posted; scratch worktree left intact per user
instruction.
