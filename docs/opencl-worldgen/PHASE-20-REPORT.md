# Phase 20 report — pristine-tree density check, RFC wording fix, evidence preservation

Status line: `Phase 20: GATE 20 (drafts ready; nothing pushed or opened) — Task A: density mismatch is pre-existing at base cbb08efd3ef (pristine fails identically) and fixed on main; E3 wording corrected; evidence preserved in a new checkpoint; batch plan written (not started); decoration unverifiable (oracle 900 s timeout on pristine too); W2 first slice done (feature flag).`

Plain-language summary (interim): the `density` harness mismatch has
to be attributed before anyone dismisses it, so I am re-running it on
a completely unpatched copy of current Horizon main. The RFC sentence
about client cost was too generous and is corrected to the measured
numbers. The small logs behind the published numbers are copied into
the project and will be included in a new checkpoint, because some
experiment worlds were deleted to free disk.

## Task A — is the density mismatch ours?

- Pristine worktree: `horizon/.scratch/pristine-wt` at `origin/main`
  (`81adc99232c`), no patches. Tooling-only edits (documented, not
  part of the code under test): `tools/parity.py` and `tools/lab.py`
  accept `PARITY_LOCAL`/`PARITY_STATE_DIR` so the pristine tree uses
  the prepared vanilla data and the tmpfs runner (the Projects mount
  is NTFS3 and cannot make the runner's symlink).
- **Result: NOT OURS.** Evidence chain:
  1. Pristine `origin/main` (`81adc99232c`, no patches): **density
     PASS**, 59 s.
  2. The first pristine attempt compared against current main, which
     conflates our patches with 35k upstream commits. So the pristine
     tree was checked out at **our pinned base `cbb08efd3ef`** (no
     patches): **density FAILS identically** - same output line
     1,203,340, same values (`cell 0 2130706431` vanilla =
     `f32::MAX`, `cell 0 2143289344` Rust = NaN).
  3. Hypothesis bisect on the patched tree: removing the
     `ProviderSampler` wrapper entirely when no provider is configured
     did NOT change the failure - consistent with the base bug, not
     the wrapper. The edit was reverted afterwards.
- Conclusion: the mismatch is a **pre-existing upstream bug at
  `cbb08efd3ef`, fixed between that base and current main** (the range
  contains several interpolation/density commits, e.g. #22056,
  #20645, #20476). Our hunks are not implicated. No separate bug
  report is needed because current main already passes; the note goes
  to the user only.
- `decoration`: the Java oracle hits the harness's own 900 s timeout
  (no mismatch reported) on the patched tree (903-904 s) AND on the
  pristine tree (991 s) → environmental / unverifiable on this
  machine, independent of our change. Not claimed as passing.

## RFC final text after §3

`docs/opencl-worldgen/RFC-DRAFT.md`: the E3 line now reads:
"Client frame time was equal in 20 s flights and about 3% higher with
the lane in `auto` in 90 s flights (2 pairs); in force mode the lane
used about 2.5x the worker CPU for slightly fewer chunks; in `auto`
it used no more worker CPU than off for the same chunks. No benefit
is claimed; the default is off."
The same correction is applied to `BENCHMARKS.md`, `PHASE-18-REPORT.md`
and `PHASE-19-REPORT.md`.

## §4 Evidence inventory

Preserved in `docs/opencl-worldgen/data/evidence-phase20/`
(112 KB, all driver logs):
- `p7.log`, `p7b.log` (frame-time runs; p7c 90 s flights were printed
  to the session only — their numbers live in the reports),
- `w4.log` (every W4 row and ratio),
- `p8.log` (cold-start cases),
- `parity-subset.log`, `parity-decoration2.log`,
  `parity-worldgen2.log` (harness results, lane active),
- `check-rebased3.log` (rebased `horizon-world` check),
- `build15*.log`, `build16.log`, `build17*.log`, `build18*.log`
  (build times).
- Already committed earlier: `docs/opencl-worldgen/data/*.log`
  (129 harness logs from Phases 0–11).

Deleted on 2026-12-16 to free disk (results are in the phase reports):
- `horizon/.scratch/soak-homes` 7.7 GB (Phase 14/16 soak worlds;
  591,361-chunk soak, regions compared 100/100 identical),
- `horizon/.scratch/verdict16-homes` 3.2 GB, `verdict15-homes`
  2.1 GB, `exp15-homes` 2.2 GB, `p7` 542 MB, `p7b`, `w4-homes`,
  `report17-home`, `smoke17-home`, `off17-home`, `p8-*` homes
  (`autooff*`, `latch*`, `zero-devices*`, `setting-off*`, `two*`);
- parity artifacts: `horizon-wt/.local/parity-target` (11 GB at peak),
  `.local/rust-*-parity` and `*-parity` build dirs, `/tmp/parity-runner`.
- All inside `/home/chael/Projects/horizon-fork` or `/tmp`. Nothing
  outside this project was touched.
- `BENCHMARKS.md` now says the raw per-run JSON behind the oldest
  numbers was deleted and points at the phase reports instead of
  claiming file-level traceability.

## §5 Batch plan for the remaining harnesses (not started)

- One shared probe build (`.local/parity-target`), batches of ~25
  harnesses, `nice -n 19`, `PARITY_MACHINE_JOBS=3`, disk check
  (≥15 GB free) before each batch, artifacts of a batch deleted after
  it, progress in a resumable results file.
- ETA: the 25-harness subset took ~75 min with 3 jobs; the remaining
  ~375 harnesses are therefore roughly 2.5–3.5 h wall time across
  ~15 batches.
- Not started: the user decides when (an earlier long run was stopped
  because it loaded the machine).

## W1/W2 status

- **W1**: unchanged from Phase 19 (rebased core compiles, L3 passes; 0003/0004
  re-homing pending at the moved client entry).
- **W2 first slice DONE**: `opencl-worldgen` Cargo feature in `horizon-world`
  (`worldgen-ocl` is now an optional dependency, the `gpu_adapter` module and
  the `generator.rs` injection call are `cfg`-gated). Verified:
  - feature **off**: `cargo check -p horizon-world` passes and `cargo tree`
    has **0** `worldgen-ocl` entries (no new dependency in the default tree);
  - feature **on**: builds with 1 entry.
  Remaining W2: the client-side references (`main.rs`, `/ocl`, pregen tables,
  streaming hook) must be gated too before `horizon-client` builds with the
  feature off; then the nine slices, real sizes and per-slice `pr_ready.py`.
