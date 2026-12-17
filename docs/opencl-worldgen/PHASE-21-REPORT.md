# Phase 21 report — close the Phase 20 evidence gaps

Status line: `Phase 21: IN PROGRESS (Gate 21) — density attribution closed (pre-existing at base; harness is core-only so served=0 structurally); min/max fix already merged; 90 s flights re-run logged; feature flag verified both ways; suite ETA corrected to ~19 h. Nothing posted/opened.`

Plain-language summary: the old `density` mismatch is an upstream bug
that predates our patches and is fixed on current main; that harness
can never use the GPU lane at all (it links only the core crate), so
its "0 served" is structural, not a measurement gap. The min/max fix
the earlier instruction asked about is already merged. The client cost
sentence is now backed by a saved log. And I owe you a correction: the
full suite is a ~19 hour job on this machine, not 2–3 hours.

## Task 1 — did the lane serve anything in the 23 passing harnesses?

**NOT SHOWN (MEASURED: absent).** `parity-subset.log` contains no
`harness_counters` line, and the per-harness runner logs were already
cleaned. The probe prints counters to stderr only, which the harness
logs do not retain. A `WGOCL_COUNTERS_FILE` output was added to the
probe dispatch, but a clean probe rebuild still produced no file:
several harnesses (e.g. `density`) run dedicated core-only bins
(`horizon-density-parity`), not the `probe` example, and core cannot
link the world adapter that registers the provider (layer rule). So:
no served-volume evidence exists for the subset; "23 PASS" is
CPU-semantics exactness, not proof the lane served. A counter must be
added to each harness's own Rust bin before any further harness run.

## Task 2 — density with our patches on main

- `density` on the rebased tree (current main + 0001/0002): **PASS**
  (84 s first run, 57 s re-run after a clean probe rebuild) —
  MEASURED.
- Served volumes: **structurally 0** (MEASURED by reading
  `tools/test_density_parity.py`: it runs `horizon-density-parity`
  from `horizon-core/src/bin/`, which links only `horizon-core`; the
  provider is registered by the world adapter that core cannot
  depend on). So this harness can never be lane-active evidence.
- The failing case still exists on main: `git diff cbb08efd3ef
  origin/main -- tools/test_density_parity.py` shows only the build
  profile change (release → fast) and the matching binary path; every
  scenario is unchanged, so the line-1,203,340 case still runs
  (DOC/MEASURED by diff inspection).

## Task 3 — the 196-line min/max change

**Already merged (MEASURED).** `java_min`/`java_max` with Java
`Math.min/max` NaN and ±0 semantics exist in `horizon-core/src/density/arithmetic.rs`
on origin/main (lines 178/189) **and already at our base
`cbb08efd3ef`**. So the density failure is not that bug, and no slice
needs applying.

## Task 4 — 90 s flight evidence

Re-run with logging (`p7c.log` copied to
`docs/opencl-worldgen/data/evidence-phase20/`; 2 off/auto pairs, 90 s
flights, MEASURED):

| pair | mode | avg frame ms | generated chunks | worker CPU % |
|---|---|---|---|---|
| 0 | off | 11.608 | 10,412 | 605 |
| 0 | auto | 12.075 | 10,449 | 549 |
| 1 | off | 11.605 | 10,451 | 609 |
| 1 | auto | 11.988 | 10,155 | 416 |

Both pairs put auto's average frame time ~2.8–4.0% above off (the RFC's
"about 3%" holds), with the same chunk output and no extra worker CPU
(auto is lower). No benefit is claimed.

## Task 5 — checkpoint

MEASURED: commit `3665e9ad7f6f9237749f5f319b3c20f2efdfbaa4`, tag
`checkpoint-phase20-2026-12-16`, bundle
`/home/chael/Projects/horizon-fork/checkpoints/checkpoint-phase20-2026-12-16.bundle`
(747,556,880 bytes), sha256
`36bdc50b6349d1b6ca83fd2330fa118f7341b6c5036f851d9ab9ba386f4a8d44`;
tarball sha256 `99d09eb01ba6470360220e644834309daac4489c7b9d9075198719641ccd8667`.

## Task 6 — suite ETA (corrected)

- One-time probe build: ~10–15 min from scratch (MEASURED roughly).
- Per-harness: the 25-harness subset took ~75 min with 3 jobs
  (MEASURED), i.e. ~3 min/harness on average, dominated by the heavy
  sharded harnesses (decoration_region 1063 s, chunk_generation
  527 s, worldgen 126 s, finalize_spawn 127 s) and Java oracle time.
- Remaining ~375 harnesses → ~1,125 min ≈ **19 h**, plus the one-time
  build: **≈19–20 h total**, in ~15 batches of 25.
- The earlier "2.5–3.5 h" was wrong (bad extrapolation); corrected here.
- Disk now: **28 GB free** on `/home/chael/Projects` (MEASURED).
- Not started: waiting for the user's go.

## Task 7 — feature flag

- Confirmed failing before the fix: `cargo check -p horizon-client`
  with the feature off errored in
  `horizon-client-render/src/streaming.rs` (cannot find `gpu_adapter`)
  on tree `horizon/.scratch/horizon-wt` (MEASURED).
- Fix: compiled-out stub module in `horizon-world` (feature off): the
  same names the client calls, neutral values, no OpenCL surface at
  all (no ICD load, no child spawn).
- Verified (MEASURED): `cargo check -p horizon-world` and
  `cargo check -p horizon-client` pass with the feature **off**;
  `cargo check -p horizon-world --features opencl-worldgen` and
  `cargo check -p horizon-client --features horizon-world/opencl-worldgen`
  pass with it **on**; `cargo tree` shows **0** `worldgen-ocl`
  entries off vs **1** on.
- Until the RFC is posted, "compiled out by default" is still
  **proposed** in the RFC text (the feature exists in the scratch tree,
  not in main).

## Follow-ups (not done)

- Counters per harness's own Rust bin (Task 1).
- W1 (0003/0004 re-homing) and the nine PR slices with `pr_ready.py`
  (W2 remainder).
- The suite run (needs the user's go).
