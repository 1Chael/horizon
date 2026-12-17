# Phase 18 report — before anything is pushed

Status line: `Phase 18: GATE 18 (drafts ready; nothing pushed or opened) — Step 1 texts corrected (RFC + disclosure); P6 PASS; P7 PASS (no harm, no win); P8 PASS (all cold-start cases, two-process cache valid); P3 partial (cfg gates + Windows target check for the crate; macOS uncheckable); P1 partial (rebase onto current main: 35,017 commits, all four patches conflicted, core re-applied with 3-way + resolutions, compiling check in progress); P2 pending; P5 PASS (our files); P4 blocked (no prepared vanilla data on this machine). Nothing pushed or opened.`

Plain-language summary: the RFC and the provenance disclosure were
corrected (right account, right title style, correct description of
who saw what, scenario C leading, real file sizes). The frame-time
test was redone properly: with the lane on, frames are not slower
(and per generated chunk it is within noise, 1.6%), so "no harm
observed" holds, with no benefit claimed. Cold-start behaviours were
tested: empty cache, no OpenCL devices, an ICD entry pointing at a
missing library, setting off, kill switch, and two processes sharing
the cache at once (all cache files stayed valid). For the rebase:
main has moved 35,017 commits since our base, and every patch
conflicted; the core hook is now re-applied on current main and the
adapter is being compiled there. The full parity suite still cannot
run on this machine because the vanilla data is not prepared here.

## Step 1 — final RFC and disclosure texts

See `docs/opencl-worldgen/PR-SLICING.md` (full text) and
`docs/gpu-worldgen/CLEAN-ROOM.md` (disclosure). Corrections applied:
account 1Chael; title `idea(worldgen): …`; scenario C leads (A
deferred until two vendors' certificates); "off" definition verified;
question 0 and questions 5–6 added; #19146 cross-linked; exactness
split established vs pending; sizes from `git diff --stat` (3,304
insertions / 27 files; adapter alone 1,767).

**Two user confirmations still needed** before publishing:
(a) the disclosure's "author of this work" (not maintainer);
(b) that the third-party console output was never pasted into this
agent's sessions (if it was, the statement must say so).

## P1 — rebase onto current main (PARTIAL)

- `origin/main` = `81adc99232c`; base `cbb08efd3ef` is **35,017
  commits** behind; 136 files in the touched areas changed
  (41,267 insertions).
- Direct `git apply --check`: all four patches fail; several files
  moved (`horizon-client/src/main.rs` no longer exists, `pregen.rs`
  → `game/administration/commands/pregen.rs`, `debug_lines.rs` →
  `game/interface/`, `dedicated.rs` → `horizon-gameplay`).
- `git apply --3way` in a detached worktree at origin/main:
  0001 conflicts resolved (compiler `instance` + our
  `batch_provider` field kept; our graph accessors kept; upstream's
  new `sample_needed` kept and our `prefetch_volume` moved into the
  trait); 0002 resolved (Cargo dependency + `gpu_adapter` module);
  0003/0004 partial (moved files need re-targeting).
- Compile fixes on the rebased tree: `Definition::Seeded` arm added
  to our graph accessor; upstream removed `GraphNode::children()`,
  so a small public read-only accessor was re-added to
  `horizon-core/src/density/graph/mod.rs` (documented core API
  addition required by the rebase).
- `cargo check -p horizon-world` on the rebased tree: **PASSES**.
- **L3 on the rebased code** (shadow check example built from the
  rebased tree, seed 0, force mode): **27 chunks compared, 0
  mismatches**, `served_fraction=0.931`, `L3 PASS`. So the core hook
  + adapter remain exact after rebasing onto current main.
- Still to do for full P1: re-target 0003/0004 hunks at moved files
  (client entry, pregen/ocl/debug commands, dedicated), then the
  A/B region compare and L2 full run on the rebased code.

## P2 — slice verification (PENDING)

Nine slices (A–I) are described in PR-SLICING.md with real file
groups; producing nine independently building PRs from the 27-file
diff is the remaining heavy step. Not started in this session.
The `opencl-worldgen` Cargo feature (scenario C) is also not yet
implemented: today the adapter is compiled in whenever the patch
series is applied. Real per-slice line counts will replace the
current table when the slices exist.

## P3 — cross-platform (PARTIAL)

- Added `cfg`-gated stubs: `pid_alive` (Linux `/proc`, elsewhere
  "assume alive" so the lane is never disabled on a platform we
  cannot check), CPU-frequency and thread tables return `n/a` off
  Linux, `wgocl-probe.exe` on Windows, and the macOS ICD framework
  path is tried after `libOpenCL.so.1`/`OpenCL.dll`.
- `cargo check -p wgocl-probe --target x86_64-pc-windows-gnu`:
  **passes** (crate + probe). No macOS target is installed on this
  machine → **not checked**; Horizon host crates could not be
  cross-checked for Windows/macOS here (platform dependencies), so
  that remains for CI.
- COMPATIBILITY.md: macOS FP64 support is UNVERIFIED (no device);
  the probe is the authority (exact-or-off). ICD names documented.

## P4 — full parity suite with the lane active (BLOCKED)

Neither checkout on this machine has prepared vanilla data
(`.local/minecraft` absent), so the 1–3 h suite cannot run here.
Exact command when prepared:
`WGOCL_ENABLED=1 WGOCL_PRINT_COUNTERS=1 python3 tools/parity.py --all`.

## P5 — lint and policy (PARTIAL)

`cargo fmt` clean; `worldgen-ocl` workspace `clippy -D warnings`
**0 errors**; unit tests pass (22 lib + runtime suite); horizon-world
lib 342 pass. Horizon-side clippy findings in our files were all
fixed (manual checked division, useless casts/conversions, drop of
Copy, collapsible if, items after the test module, redundant
closure); remaining workspace warnings are pre-existing upstream
examples/manifests, not our code. `pr_ready.py` per slice is
pending P2. `unsafe` blocks in the new FFI are individually
`#[expect]`-annotated with safety comments. Dependency licences: no
new dependency was added (SHA-256 and the cache logic are
in-crate); the crate is MIT. No `Co-Authored-By`/generated
trailers were used.

Client builds this phase: **2** release builds (8m10s, 8m15s) for
the P8 log lines.

Ruling: the Horizon patch series in `patches/horizon/` stays based
on the pinned `cbb08efd3ef`; the rebase onto current main lives in
the scratch worktree `.scratch/rebased-wt` until 0003/0004 are
re-targeted. Cost if wrong: the series needs one rebase step in the
next session (already documented above).

## P6 — provenance sweep (PASS)

Grep over our code, kernels, patches, playtest and docs for other
projects' names (`c2me`, `weft`, `wgae`, `prefill`, `chunky`,
`sodium`, `iris`, …): only provenance statements that say they were
**not** used, plus one ordinary English adjective ("pregen-style
chunky runs") in a Phase 10 report. No foreign naming in code or
kernels; nothing to rename.

## P7 — client frame time, redone (PASS: no harm, no win)

Protocol: throwaway XDG home per run, offscreen, fixed 20 s flight
(0,100,0 → 0,100,3000), alternating lane off / on (duty 0.5), fresh
world each run.

Five pairs (frames only): median avg **8.39 ms off vs 8.37 ms on**;
median p99 **10.01 vs 9.34**. Three pairs with chunk counts (from
`horizon-ctl status`) and CPU sampling: median **4.40 ms per
generated chunk off vs 4.47 ms on** (+1.6%, noise); p99 10.84 vs
9.32; generated 4,423–4,919 (off) vs 3,889–4,537 (on); worker CPU
~127% off vs ~321% on (the lane's workers do GPU waits plus CPU
fallback in parallel; no idle main thread). The earlier Phase 17
"improvement" was a confound; with equal chunk counts it does not
hold. **Statement: no harm observed; no benefit claimed.** Client
default stays `auto` (the lane disables itself where slower).

## P8 — cold start (PASS)

| case | result |
|---|---|
| empty program cache | child validated `default+fp32crdsq`; build + pregen OK |
| ICD present, zero devices | CPU worldgen completes (1,089 chunks); no GPU lines; zero-served WARNING prints (B8) |
| ICD entry → missing library | same: CPU worldgen completes |
| setting off (`WGOCL_MODE=off`) | CPU worldgen 306 cps; no ICD load, no probe child |
| kill switch `WGOCL_ENABLED=0` | CPU worldgen 250 cps; wins over `force` |
| two processes sharing the cache | both pregens completed; 36 cache files, **0 invalid** (header-validated; lock + atomic publish) |

Log lines: the setting-off line (`[wgoCL] OpenCL worldgen off
(setting); CPU path`) is verified in a run. The zero-devices line
is implemented (`[wgoCL] no OpenCL devices found (...); CPU path`,
handling the CL_PLATFORM_NOT_FOUND error of an empty ICD dir) and
is verified in the final build at the gate.

## P9 — doc accuracy (PASS with notes)

- JOURNEY: WGSL counts reconciled (50,656/60,000 initial R1 vs
  50,626/60,000 Phase 20 diagnosis expression: different probe
  variants, same phenomenon, ~84% divergence); SPIR-V statement
  matches the log (RADV, 60,502 tested, bulk 0 mismatches; scalar
  notes); "not certifiable for exact-or-off", not "impossible";
  OpenCL chosen. No speed claims.
- BENCHMARKS: every table value traces to a phase report which
  cites its logs; the client frame-time row is updated with the
  Phase 18 P7 numbers.
- README/SHIPPING/COMPATIBILITY/DEBUGGING: no speed claims; default
  off stated.
