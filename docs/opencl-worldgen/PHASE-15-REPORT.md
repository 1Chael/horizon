# Phase 15 report — reach ≈400 cps in force mode, with fast iteration

Result line: `Phase 15: DONE (negative on D3 ratio) — absolute target met at 257×257 (GPU steady 401.6 cps) but same-session CPU was 409.5 steady / 453.8 final, so GPU = 0.98× steady / 0.90× final (< 1.00×): D3 thresholds unchanged, auto stays off, force remains a test-only opt-in. Guard now warns in force (never sheds), all knobs are env vars, 2 client rebuilds total.`

Plain-language summary for the user: `force` now means force — if the
GPU lane is slower than CPU it logs one warning line and keeps
running; it never sheds mid-test unless you set
`WGOCL_GUARD=shed`. In `auto` it still sheds, but re-tests itself
every few minutes instead of needing a restart. Every speed knob
(wait grace, batch size, look-ahead, feeder count, cache size, fill
mode, guard mode) is now an environment variable, so experiments
sweep against one binary; fill kernels can also be loaded from a
directory (`WGOCL_KERNEL_DIR`) without rebuilding. We also fixed a
real cache bug (consumed volumes stayed in cache until evicted) and
removed a busy-spin in the dispatcher. With the best swept settings
the 257×257 pregeneration ran at **402 chunks/s steady-state** —
your ≈400 target in absolute terms — but plain CPU on this machine
the same session did 410 steady / 454 final, so the GPU lane is
still slightly slower than CPU (0.90–0.98×), not faster. Regions are
byte-identical to CPU (100/100). Nothing was pushed or posted.

## What changed (0.1 guard, 0.2 iteration)

- `WGOCL_GUARD=off|warn|shed` (`worldgen-ocl` `GuardMode`): defaults
  `auto`→shed, `force`→warn (one line with the numbers, lane stays
  on). Non-blocking rules (bounded waits, soft declines, panic
  containment from Phase 14) apply in every mode — those are safety,
  not speed policy. `auto`+shed re-tests every
  `WGOCL_GUARD_RETEST_SECS` (default 180 s): lane re-enables for a
  fresh window, latch re-trips within a few hundred batches if still
  bad. Unit test `guard_defaults_force_warns_auto_sheds`.
- Env knobs (one binary, whole matrices): `WGOCL_BATCH_MAX_POINTS`,
  `WGOCL_BATCH_WINDOW_MS`, `WGOCL_DISPATCH_SPIN` (default 0),
  `WGOCL_FILL_MODE=device|host`, `WGOCL_GUARD`,
  `WGOCL_GUARD_RETEST_SECS`, `WGOCL_KERNEL_DIR` (fill kernels from
  disk, ~1 s OpenCL rebuild), `WGOCL_CACHE_ENTRIES`; existing knobs
  kept (cache MB, grace, max_wait, lookahead, feeders, event reads).
- Client rebuilds this phase: **2** (8m17s + 7m56s release). All
  other iteration was in the standalone workspace (1–2 min builds).
  Scripts: `worldgen-ocl/playtest/scripts-archive/{sweep15,verdict15,threadsample,phase15_patch,phase15_horizon_patch}.py`.
- Default collect grace changed 15 ms → 3 ms (sweep below); the
  verdict runs used explicit env (grace 1 ms, max_wait 5 ms,
  lookahead 256, feeders 6, cache 4096 entries / 1024 MB).

## 15.0 diagnostics — H1–H6 verdicts (numbers)

| # | Hypothesis | Verdict | Evidence |
|---|---|---|---|
| H1 | Dispatcher/feeder/driver threads spin | **REFUTED** | Per-thread `/proc/self/task` accounting (external sampler + in-client `threads:` line): workers `horizon-worker-*` ≈890% aggregate (12 threads × ~79%), `horizon-client` comm (main+dispatcher+feeders, all unnamed) ≈67% total, AMD `Command Queue` ≈29%, region writer ≈14%. No waiting thread spins. The one spin site (dispatcher 2000×`try_recv`) is removed (`WGOCL_DISPATCH_SPIN`, default 0). High process CPU is workers doing CPU fallback work, not spinners. |
| H2 | Cache thrash | **CONFIRMED, partially fixed** | Code bug: `Ready` hits cloned values but never removed the entry (both paths) — dead entries filled the 256 MB cap. Fixed: consume removes entry+bytes+order key. Remaining thrash is structural: feeder submits in queue-peek order, workers pop in priority order; with grace 1 ms, `gpu_cache_wasted` (completions discarded) = 6.3–6.8k per 16.6k-chunk run (~30% of prefetches at verdict scale: 20,223 wasted vs 67,417 prefetched at r2048). Device does ~30% wasted final_density work. Not fixed this phase (needs readiness-ordered feeder, see below). |
| H3 | GPU evaluates more per chunk than CPU | **REFUTED** | Kernel-points audit (`ocl-cert --replay-batch`): per chunk `mono_batched` 104,429 pts (outer 98,304 + coarse inputs 6,125), `fill_batched` 491,520 pts = 5 interpolated subgraphs × 98,304. CPU evaluates the same outer volume and the same 5 dense fills; GPU coarse-input counts are at/below CPU lattice counts. 0 mismatches at every N. |
| H4 | Device fill + transfer > host fill | **REFUTED** | Device fill output never leaves the device. `WGOCL_FILL_MODE=host` implemented bit-exact vs CPU reference (`--graph1b` 0 mismatches) but measures 24 ms/chunk (N=1) → 53 ms/chunk (N=64) in replay: per-subgraph blocking readbacks serialize the device. Device fill stays. |
| H5 | Per-voxel host-field upload doubles traffic | **Sized, small** | Transfer constant 797 KB/chunk = final readback 393 KB + ~404 KB uploads (one dense constant world-field leaf). ≲0.05 ms/chunk at unified-memory rates. Eliminating needs a kernel-side constant-field path; deferred as low value. |
| H6 | Waiting > CPU cost is worse than CPU now | **CONFIRMED** | Grace sweep (below): grace 15 ms → served 56% but blocked 29.5%, steady 251. Grace 1–3 ms → served 12–18%, blocked 3–13%, steady 344–361. Workers must never wait longer than the ~3.4 ms CPU density cost. Readiness ≈ grace 1–3 ms implemented via env/default, not queue surgery. |

Launch overhead (Phase 14 hypothesis) is confirmed wrong: enqueue
≈1.5 µs/launch (user console: 0.46 s per 313k launches), replay host
cost 0.001 ms/chunk at N=64. `transfer_ms` includes waiting for
producers in the in-order queue (device time, not copy time):
27k chunks × ~1.8–3.3 ms ≈ the observed totals. `device_ms=0`
remains (no profiling timestamps on this driver).

Model check (prompt's ideal hybrid): with served fraction only
~26% at verdict settings, realized throughput is CPU-dominated;
the paper ceiling (~1.12×) needs served→>95% at ≤2 ms device,
which the feeder-order/wasted-work problem (H2 remainder) prevents.
Measured ceiling this phase: same-session GPU/CPU 0.90–0.98× at
r2048 — below the 1.05× stop gate, so per §3/§5 we stop here
rather than restructure the queue.

## 15.1 fixes applied (cumulative, r1024 steady unless noted)

1. No spinning: dispatcher spin removed (default blocks). Effect: =
   (never measured as a cost; removes a needless wakeup burn).
2. Cache-consume removal + `cache_wasted` counter + entry-count cap
   knob. Effect on default config: small (FIFO eviction was already
   discarding consumed entries first); diagnostics value high.
3. Guard modes + auto re-test (user-requested behaviour change).
4. Grace/max_wait defaults via sweep: default build steady 251 →
   grace1-big **352–361** (final 386–391), blocked 29.5% → ~5%.

Sweep table (r1024 = 129×129, force mode, one binary; CPUsame-session
finals 413–445 across the sweep):

| config | steady cps | final cps | served/19,073 | blocked % | wasted |
|---|---|---|---|---|---|
| cpu-off | 327–372 | 413–445 | 0 | 0 | 0 |
| gpu default (grace15) | 251 | 329 | 10,643 | 29.5 | 5,623 |
| grace0 | 300 | 354 | 2,417 | 3.3 | 6,291 |
| grace1 | 344 | 380 | 2,192 | 6.1 | 6,311 |
| grace1-big | 352–361 | 386–391 | ~3,200 | ~5.2 | ~6,500 |
| grace3 | 361 | 371 | 3,365 | 12.9 | 6,911 |
| grace8-big | 282 | 353 | 6,766 | 17.5 | 5,949 |
| grace15-big | 292 | 351 | 7,645 | 27.1 | 5,554 |
| grace3/8-small | 309/308 | 366/356 | 3,705/4,613 | 17.7/23.4 | 4,875/6,280 |
| grace2-f12 / grace1-f12-mw15 | 292/310 | 366/371 | 4,865/4,583 | 8.3/7.8 | 6,212/6,641 |

Not done (with reasons): queue-order readiness scheduling in
`streaming.rs` (grace≈1–3 ms achieves never-wait without queue
surgery; the remaining H2 waste is feeder-order, a bigger change
than this phase's budget), mapped/pinned buffers (transfer is
wait-dominated, H4/H5), kernel work-group tuning (device points
already minimal per H3), batched launches in real flow (launch
cost proven negligible).

## 15.2 verdict (release build #2, alternating + 257×257)

Protocol: fresh worlds, seed 0, `pause-when-empty` off, steady
window 20–40% cumulative-rate medians; GPU runs used the best swept
env above. 0 panics in all 8 runs.

| run | steady cps | final cps |
|---|---|---|
| cpu r1024 ×3 (alternating) | 318 / 383 / 391 (median 383) | 395 / 444 / 441 (median 441) |
| gpu r1024 ×3 | 318 / 304 / 353 (median 318) | 361 / 351 / 369 (median 361) |
| cpu r2048 (257×257) | **409.5** | **453.8** |
| gpu r2048 (257×257) | **401.6** | **409.5** |

Ratios: r1024 alternating 0.83× steady / 0.82× final; r2048
**0.98× steady / 0.90× final**. D3: <1.00× → auto may not enable,
opt-in threshold (1.00–1.08×) not met on the final-average measure
and only approached on the r2048 steady window. **Verdict: stay
off by default; `force` remains test-only.** The user's absolute
≈400 cps steady mark was reached at 257×257 (401.6), because CPU
itself is faster this session than the 350–370 reference.

Output identity: all 100 region files of the r2048 pair identical
after volatile-field filtering. Suites: horizon-world lib 342 pass;
worldgen-ocl workspace pass (incl. new guard test, Fault::Panic).

Final console summary (gpu r2048, user's format):

```
GPU: final_density served 19119/71992 (26%) | total served 19119 | shadow 0/0 mismatched=0 | prefetched=67417 hits=17447 evicted=1558 | collect_avg=1.098ms batch_ewma=1.710ms pending=0 transfer=41224.2MB/89238ms fault_disabled=false
GPU runtime: batches=19943 avg_batch=1.0 dispatcher_busy=75.8% service_ewma=6.415ms shed_sync=0 not_ready=0 timeout=10636 cache_misses=12287 cache_bytes=974782464 cache_wasted=20223 blocked_worker~5.2%
[wgoCL] governor guard (warn): service EWMA 5.77ms > 1.5x CPU cost 3.39ms sustained — lane kept ON (force means force; WGOCL_GUARD=shed to shed)
[wgoCL] threads: horizon-worker-#…=79% … (12 workers)
```

(The `threads:` line now appears in the 30 s counters table; the
JSON snapshot field reads "warming up" when the finish summary is
the first call in a short run — cosmetic, timer lines carry it.)

## Reproduce

- Plain force (new defaults: grace 3 ms, guard warn):
  `WGOCL_ENABLED=1` + `/pregen start 2048` on a dedicated server.
- Verdict config: add `WGOCL_COLLECT_GRACE_MS=1 WGOCL_MAX_WAIT_MS=5
  WGOCL_LOOKAHEAD=256 WGOCL_FEEDERS=6 WGOCL_CACHE_ENTRIES=4096
  WGOCL_CACHE_MB=1024`.
- Sweep/verdict scripts: `worldgen-ocl/playtest/scripts-archive/`
  (`sweep15.py`, `verdict15.py`, `threadsample.py`).
- Patches regenerated + verified to apply in order on pristine
  `cbb08efd3ef`: 0001 (646), 0002 (1742), 0003 (223), 0004 (608) +
  protected-edit check. Nothing pushed or posted. Scratch worktree
  and sweep/verdict homes remain under
  `horizon/.scratch/{exp15,verdict15}-homes/` (Projects mount);
  `/tmp` cleaned (scripts live in the project tree).
