# Phase 16 report — checkpoint, push CPS, compatibility and per-GPU cache

Result line: `Phase 16: DONE — checkpoint committed+tagged+bundled (local, verified); kernel spill root cause found (fused eval_root: 256 VGPR, ~2990 spills) but fission loses in the real flow; peek-order fix neutral; per-clock verdict: 3.3GHz GPU 0.91x CPU, 4.5GHz GPU 0.88-0.90x, Auto correctly off at both; regions identical 100/100 both clocks. OpenCL ceiling for this device declared per 16.1-H. Cache/compat/shipping tasks done.`

Plain-language summary for the user: everything is saved in a local
checkpoint (commit + tag + bundle/tarball with checksums, outside the
tree) — nothing was pushed or posted, and your CPU is back on
power-saver (3.3 GHz cap) after the 4.5 GHz runs. We found why the
GPU kernel is slow: the outer `final_density` kernel wants more
registers than the iGPU has (256 maxed, ~2,990 values spilled to
slow scratch memory). Splitting the kernel at cache boundaries cuts
the spills a lot and helps big batches, but in the real one-chunk-
at-a-time flow it launches ~5× more kernels and ends up slower, so
it stays off by default. At both CPU speeds the GPU lane is still
~10% slower than CPU alone (392 vs 429 cps steady at 3.3 GHz;
450 vs 512 at 4.5 GHz), and Auto correctly keeps it off at both
clocks. Output is byte-identical to CPU at both clocks. The
per-GPU program cache now has proper SHA-256 keys, corruption
detection (verified: a damaged cache file rebuilds cleanly), and a
second run measuredly hits it where loading is enabled.

## 16.0 checkpoint

- Commit `522a8a6d296` in sunrise-latest (local only), annotated tag
  `checkpoint-phase15-2026-12-16`. Contents: `worldgen-ocl/` crates +
  kernels + patches 0001–0004, `docs/opencl-worldgen/` (reports,
  PROVENANCE.md, data small files), playtest kit + scripts,
  PLAN, LICENSE (MIT). Excluded (gitignored, present locally):
  `target/`, `__pycache__/`, `playtest/ab-out/`, and five oversized
  data artifacts (217 MB leaf dump, 110 MB seeds50 dump, 36 MB
  blended dump, 2.8 MB seeds0123 dump, 1.8 MB phase04 json) — listed
  in MANIFEST.md with SHA-256 sums. The pre-existing unrelated
  `CLAUDE.md` deletion in that repo was not staged.
- Scrub: repo-wide grep for `/home/<user>`, `/mnt/`, hostname, UUID
  patterns over committed paths — clean. Runnable scripts compute
  paths from `__file__`; historical patch scripts use
  `$REPO/$SCRATCH/$HORIZON_WT` tokens.
- Bundle `checkpoint-phase15-2026-12-16.bundle` (747 MB, full
  history) + `sunrise-opencl-phase15-2026-12-16.tar.gz` (52 MB) +
  `SHA256SUMS.txt` + `MANIFEST.md` in
  `../checkpoints/` (outside the tree, Projects mount).
- Verified: cloned the bundle to scratch, built `ocl-cert`
  (12 s), workspace tests pass, `--replay-batch` 0 mismatches.
  Clone deleted after verification; bundle remains.
- `docs/opencl-worldgen/PROVENANCE.md` states sources used (own
  code/oracles, Khronos spec, vendor driver behaviour measured
  locally) and what was not read/run (no other mod's code, incl.
  C2ME), plus the MIT/LGPL licence note from LICENSE-MEMO.md.

## 16.1 experiments (cumulative)

**C — kernel decomposition / registers (the big finding).** Fresh
cache-dir builds inspected with `llvm-readelf` (AMDGPU metadata):
the fused outer `eval_root` for final_density uses **vgpr_count=256
(device max), vgpr_spill_count≈2,990, private_segment=6,656 B,
sgpr=107**. Coarse segment kernels: vgpr 70/12, private 0. Fill
kernels: vgpr 25–34, private 0. One unrelated cached kernel (a
full-graph build) reaches 41,960 B private. So the device cost is
dominated by register-spill traffic in the fused outer kernel.
Profiling timestamps: `Queue::create` already tries the properties
form with `CL_QUEUE_PROFILING_ENABLE` first, then the 1.2 form,
then unprofiled — on this driver the unprofiled fallback is taken
(`device_ms=0` in tables), unchanged this phase; sync-timed
decomposition from replay: per-chunk segmented 2.6–3.9 ms wall,
batched N=64 2.1–3.1 ms, host enqueue 0.001–0.03 ms/chunk.

**Fission (env `WGOCL_FISSION=1`, cache-boundary cuts):** spills in
sub-kernels drop to 261–1,317 with private 1.0–4.9 KB; batched
N=64 improves 2.73→2.31 ms/chunk; but N=1 (production shape) worsens
2.97→4.11 ms (50 launches/chunk vs 11), and in the real flow
below it served fewer chunks (8,679 vs 18,445) and was slower
(403.7 vs 422.3 final). Default off; kept as an experiment knob.

**A — readiness/cancellation remainder.** Peek order fixed:
`Jobs::run` now sorts the BinaryHeap peek by the same Ord the heap
pops with (storage order before was arbitrary). Measured effect at
r2048 (best env): served 18,445 (Phase 15: 19,119), wasted 21,840
vs 20,223, steady 392 vs 402 — within noise / slightly negative;
the dominant waste is grace-1 ms timeouts of in-flight feeder
work (device completes after the worker already fell back to CPU),
not peek order. Cancellation before enqueue already exists at the
feeder submit check; in-flight device work cannot be cancelled in
OpenCL 1.2. Wasted-work target (<5%) **not met** (~30% of
prefetches); the structural fix (readiness-ordered pickup in the
job queue) is the remaining lever and was not taken this phase
(queue surgery risk vs measured grace policy).

**B — zero-copy.** `ocl-cert --copybench` (16 MiB, sync-timed):
pageable write 14.37 GB/s, pageable read 18.68 GB/s, mapped
(`CL_MEM_ALLOC_HOST_PTR`) write 17.73 GB/s, mapped read
**1,569.61 GB/s** (zero-copy on unified memory). Absolute saving
at 797 KB/chunk ≈0.03 ms/chunk (<2%) → mapped path not plumbed
into production; copy mode recorded in the verdict cache as
"pageable" (fallback retained). Driver env experiments (SDMA/active
wait) not pursued: gains would be within the same <2% band and
require unverified variable names.

**D — overlap/idle.** Dispatcher busy 76% at verdict (exec time
including event-poll waits); thread table shows no spinning
(Phase 15). ≥2–3 batches in flight is already the carried-collect
design. No second transfer queue implemented (<2% expected).

**E/F — threads.** Workers: 12 threads (SMT) on 6 physical cores,
`gpu_workers=12` now in every JSON/table with CPU freq. User's
8-worker runs at 65–75% utilisation correspond to our blocked
metrics: at grace 1 ms blocked ≈5–7% (fill waits), remainder is
non-density stages + SMT sibling contention (workers measure
~79% each in the thread table). CPU-only runs show the same
non-density idle pattern. No pinning implemented (expected <2%,
needs per-thread affinity FFI; documented as future knob).

**G — widen.** Climate roots: 75,424 requests each ×6 roots,
**0 served** (declined_other, CPU by config) in both verdict runs.
Ranking by CPU-ms-saved/device-ms cannot be positive today: the
device is 76–80% busy on final_density with ~30% waste; adding
climate work (six more volume roots) competes for the same
capacity and, per Phase 11.7's lesson, per-request overheads
dominate. Not implemented; revisit only after waste <5%.

**H — ceiling.** Device ≥75% busy, best further experiments
(fission, peek order) gained ≤0% in the real flow. **OpenCL
ceiling for this device (gfx1030 iGPU): ~0.9× same-session CPU at
both clocks.** Stop optimising the lane here; keep `force` as a
test opt-in.

## 16.2 compatibility, cache, shipping

- **Program cache hardened** (`exec.rs`): SHA-256 key over
  source-hash + options + kernel + device key (name|driver|vendor|
  device version|platform name|version|crate version); header
  (`WGOCLBIN1` + key) validated on load; corrupt/stale → rebuild;
  atomic publish (temp+rename) under a `create_new` lock file;
  prune by age (30 d) and size (512 MB). Unit tests: SHA-256
  vectors, header roundtrip/corrupt/stale, concurrent publish (4
  threads), verdict invalidation. Measured end-to-end (fresh cache
  dir): run 1 stores 14 binaries; run 2 with
  `WGOCL_PROGRAM_CACHE_LOAD=1` loads and runs clean (0 mismatches);
  corrupting one file rebuilds cleanly (0 mismatches). Load stays
  opt-in (`=1` enables, `=0`/unset disables) because a driver-level
  load crash cannot be caught in-process (Phase 12b AMD crash);
  validation (known-answer eval per session) gates trust.
  Banner/tables show `program_cache=hit/build/corrupt` (JSON:
  `gpu_program_cache`); on this machine with load off: builds=14,
  hits=0 per run.
- **Verdict cache**: `verdict-<hash>.txt` per device+driver in the
  cache dir (mode, copy mode, clock cap, workers, driver, crate
  version); invalidated by driver/crate/worker change or >20%
  clock-cap change. `ocl-cert --probe` prints hit/miss — second
  consecutive run prints `verdict cache: hit` for both eligible
  devices (verified). Clock uses `scaling_max_freq` (stable cap),
  not instantaneous freq.
- **Build-option policy / capability adaptation**: unchanged ladder
  (Phase 2b); device key v2 folds platform/driver/CL versions into
  every program key; options string is in the key. Work-group
  sizing already queries preferred multiple per kernel (no
  hard-coded wave size in the launch paths).
- **Device selection**: probe-certified only (existing);
  `ocl-cert --bundle` emits scrubbed certificates JSON (env values
  → keys only), `worldgen-ocl/playtest/validate-bundle.py`
  validates shape + identifier absence — verified OK on this
  machine (3 devices: rusticl ineligible, AMD gfx1030 eligible,
  PoCL CPU eligible).
- **`SHIPPING.md`** written: rollout (opt-in → certified-only
  default-auto), first-run behaviour, logging, failure fallbacks,
  evidence bar (two-vendor certificates, clean CI, soaks).

## Final verdict per clock (release build, 257×257 once per mode)

Profile was set explicitly by the runner and **reverted to
power-saver in a `finally` (verified `powerprofilesctl get` →
power-saver)**. GPU runs used the Phase 15 best env
(grace 1 ms, max_wait 5 ms, lookahead 256, feeders 6, cache
4096/1024 MB). 0 panics in all 7 runs. Regions: **100/100 identical
at both clocks**.

| clock cap | mode | steady cps | final cps | served | wasted |
|---|---|---|---|---|---|
| 3.3 GHz (power-saver) | CPU | 429.4 | 465.3 | – | – |
| 3.3 GHz | GPU force | 392.4 (**0.91×**) | 422.3 (0.91×) | 18,445/71,992 | 21,840 |
| 3.3 GHz | GPU fission | 390.3 | 403.7 | 8,679 | 19,245 |
| 3.3 GHz | Auto (r1024) | 365.4 | 439.0 | 392 (guard shed) | 1,019 |
| 4.5 GHz (performance) | CPU | 511.9 | 530.9 | – | – |
| 4.5 GHz | GPU force | 449.8 (**0.88×**) | 478.1 (0.90×) | 5,840/71,992 | 15,679 |
| 4.5 GHz | Auto (r1024) | 425.5 | 501.9 | 311 (guard shed) | 1,123 |

Auto decision: **correctly off at both clocks** (guard trips on
sustained EWMA > 1.0× the fixed 3.39 ms CPU reference). Caveat,
honest: that reference is a fixed constant, not clock-scaled — at
3.3 GHz the true CPU density cost is higher (~4.6 ms), so the
margin today (EWMA 4.66 ms) is thinner than the fast-clock margin
(7.61 ms). A clock-aware CPU-cost reference is future work; the
outcome (off) is right at both clocks because realized gains are
≤0.91×. The prompt's hypothesis (lane worth more on a slower CPU)
did not hold in the real flow: at 3.3 GHz the GPU ratio is 0.91×,
at 4.5 GHz 0.88–0.90× — directionally better on the slow clock by
~2 points, not the +4–18% hoped, because served fraction collapses
when workers outrun the feeder (26% → 8% from slow to fast clock).

D3 unchanged: <1.00× at both clocks → auto stays off, opt-in
threshold met nowhere. Absolute numbers are up vs Phase 15
(401.6 → 392–450 steady depending on clock) because CPU itself
scales with clock; CPU MHz in JSONs (instantaneous) ranged
0.4–4.1 GHz by sampling instant — the cap, not the sample, is the
recorded condition (power-saver vs performance).

## Reproduce

- Checkpoint: `../checkpoints/` (bundle/tarball/SHA256SUMS/MANIFEST).
- Verdict: `worldgen-ocl/playtest/scripts-archive/verdict16.py`
  (sets profiles itself, reverts to power-saver in `finally`).
- Cache: fresh `WGOCL_PROGRAM_CACHE=<dir>` replay ×2
  (second with `WGOCL_PROGRAM_CACHE_LOAD=1`), corrupt one `.bin`,
  rerun.
- Patches regenerated + verified in order on pristine
  `cbb08efd3ef`: 0001 (653), 0002 (1799), 0003 (223), 0004 (630) +
  protected-edit check. Client rebuilds this phase: **1**
  (8m08s). Suites green: worldgen-ocl workspace (21 lib incl. 4 new
  cache tests), horizon-world gpu_adapter tests.
- Nothing pushed or posted. Homes/logs under
  `horizon/.scratch/verdict16-homes/`; `/tmp` cleaned.
