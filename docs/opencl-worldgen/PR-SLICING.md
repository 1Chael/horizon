# PR slicing + RFC (Phase 18 corrected draft — Gate 18, nothing opened yet)

Status: **drafts only**. Corrections from the Phase 18 brief applied.
Outbound actions happen only after explicit user approval; first
outbound step is the RFC issue alone.

## Facts checked (not guessed)

- Account opening the issue: **1Chael** (`gh api user`).
- Title convention: recent issues use a type prefix
  (`idea(worldgen): …` for #19146, `perf(mobs): …`, `mod API: …`).
  There is no issue template directory in this repo, so the title
  carries the type.
- Claim rules (CONTRIBUTING, "Claim before you start"): comment
  `/claim` on the issue; assignment is automatic; **8 open claims
  per account**; `tracker`/`proposal`/`not claimable` issues are not
  claimed whole. Currently **0 open issues assigned to 1Chael**
  (8 slots free).
- `skip-release` label exists in the repo; CONTRIBUTING says
  release labels are set by maintainers if a contributor cannot.
- #19146 (`idea(worldgen): exact-or-off GPU density tier …`) is a
  different API track, assigned to another contributor. Cross-linked
  below; nothing is claimed or said about their work.

## RFC issue (final text)

Title: `idea(worldgen): optional OpenCL density provider (exact-or-off, off by default)`

> 🤖 Opened by 1Chael's AI agent
>
> ## Summary
>
> Optional OpenCL density provider for worldgen. Proposed: Cargo feature
> `opencl-worldgen`, **compiled out by default**, setting **off by
> default** (scenario C). The current patch series compiles the adapter in
> unconditionally; the first slice adds the feature. Fallback if maintainers prefer it (scenario B): the
> external MIT crate `worldgen-ocl` plus this patch series. Scenario A
> (in-tree, setting default `auto` = probe + calibrate per device) is
> deferred until certificates exist from at least two vendors: on the
> only tested device (AMD gfx1030 iGPU) the lane measures **0.88–0.91×**
> same-session CPU at both 3.3 GHz and 4.5 GHz caps, so a default-on
> probe/compile/calibrate for every user would end with the lane off
> anyway.
>
> Honest positioning: exact-or-off infrastructure, measured **slower
> than CPU** on the only device tested, default effect **off**. Its value
> is certified exactness, safe failure, tooling, a documented method,
> and a path for devices where it may win (discrete GPU, weak CPU,
> headless servers). No speed claims are made.
>
> ## What "off" means
>
> With the setting off, nothing loads the OpenCL ICD loader and no probe
> child is spawned. Verified in code (`provider_for_data` returns before
> any runtime load) and by test (lane-off run: no `libOpenCL` mapping in
> `/proc/<pid>/maps`, no `wgocl-probe` child).
>
> ## Exactness: established vs pending
>
> Established (our own harnesses, bit-exact comparisons):
> overworld 50 seeds × 123 chunks and nether 50 seeds × 123 chunks,
> 0 mismatches, served fraction 1.000 (27,465 `final_density` volumes);
> end 10 seeds × 27 chunks, 0 mismatches (0 served: unsupported by
> design); L3 4 seeds × 27 chunks; 100/100 region files identical at both
> clock caps; batched replay bit-exact at every batch size.
>
> **Pending: the full parity-harness suite with the lane active** (it
> needs prepared vanilla data, not available on the test machine). Until
> it runs, "bit-identical" is claimed only for the runs above.
>
> ## Design
>
> `DensityBatchProvider` trait + `ProviderSampler` wrapper (CPU fallback
> on any decline); the adapter builds the vanilla density graph,
> certifies the device with a known-answer probe, segments at
> interpolation/world fields and evaluates bit-identically on GPU; child
> process for first contact; crash sentinel; sampled self-check in auto;
> feeder prefetch with bounded waits; governor comparing measured service
> time against measured CPU cost.
>
> ## Related issues
>
> #19146 is a different API track (the wgpu/SPIR-V exact-or-off density
> tier, now with another contributor). This proposal does not duplicate
> it and does not claim it; happy to coordinate on the shared certification
> idea.
>
> ## Provenance
>
> While planning, the author ran a third-party OpenCL-accelerated server
> mod as an ordinary user, for a benchmark comparison, and shared its
> console output (device warnings, program names, a compiler-option
> string) with an AI planning assistant. The implementing agent did not
> see that output. No source, bytecode, kernel text or dumps of that mod,
> or of any other, were read by anyone on this project. The planning
> assistant had seen the output before it wrote guidance on how to
> segment the density graph; that guidance rests on the vanilla
> density-function semantics (the interpolated and cache wrapper nodes of
> the vanilla data format) and on this project's own production code,
> which already implements those boundaries. The correctly rounded
> single-precision divide/sqrt build option is documented in the public
> OpenCL 1.2 specification, and our own probe independently showed the
> mismatch disappearing when it is set. We state this so reviewers can
> judge it, and we will follow whatever provenance process the project
> prefers.
>
> ## Questions
>
> 0. Is there appetite for this at all, given the measured negative result?
> 1. Dependency form for the crate: git dependency, vendored workspace
>    member, or feature-gated optional dependency?
> 2. Setting default: `off` until certified device families exist
>    (current proposal), or `auto` from the start?
> 3. The parity-critical per-pipeline injection edit in `generator.rs`
>    as its own labelled PR after this RFC?
> 4. Is a PoCL (CPU OpenCL) CI lane acceptable as the portable reference?
> 5. Is an MIT-licensed crate acceptable alongside LGPL host code?
> 6. The runtime `dlopen` of the system ICD loader (only when enabled):
>    acceptable surface?
>
> Series size on the old base `cbb08efd3ef`: 3,304 insertions across
> 27 Horizon files (`git diff --stat`; adapter alone 1,767). Rebased
> numbers follow once the rebased slices exist.

## Disclosure text (for CLEAN-ROOM.md / RFC) — USER TO CONFIRM

> During planning, the author of this work ran a third-party
> OpenCL-accelerated server mod as an end user for benchmark
> comparison and shared console output from it (device warnings,
> program names, a compiler option string) with the planning
> assistant. No source, bytecode, kernel text or dumps were read
> by anyone on this project. The correctly-rounded single-precision
> divide/sqrt build option is specified in the public Khronos
> OpenCL 1.2 specification and its effect was established
> independently by our own probe; our kernel structure,
> graph segmentation and caching design were derived from our own
> graph IR and measurements.

Two confirmations needed before publishing: (a) the author is not a
maintainer of Horizon or Sunrise ("author of this work" is the
accurate phrase); (b) the log was shared only with the planning
assistant and never pasted into this agent's sessions. If (b) is
false, the statement must say the agent saw it too.

## E3 addition (client cost, verified by W4)

Client frame time was equal in 20 s flights and about 3% higher with the lane in `auto` in 90 s flights (2 pairs); in force mode the lane used about 2.5x the worker CPU for slightly fewer chunks; in `auto` it used no more worker CPU than off for the same chunks. No benefit is claimed; the default is off.
