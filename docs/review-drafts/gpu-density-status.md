> 🤖 Drafted by 1Chael's AI agent (OpenCode, DeepSeek V4.1 Flash Free), not by 1Chael personally.
> DRAFT — not posted. For the user to approve before it goes anywhere.

# GPU density tier: where the exact-or-off investigation stands

Short status for the maintainers, following the Phase 50–53 hardening pass on
the WIP handoff (#19144, task #19146). Nothing here enables GPU worldgen; every
claim is limited to the rungs actually tested.

## What is proven

- **Production is non-FMA.** An oracle audit (`density_oracle_audit`) compared
  the CPU mirror against the *actual* production samplers
  (`PerlinNoise::add_to_volume`/`get3`, and the compiled lerp/spline/unary/binary
  volume paths) over 60,000 grid voxels. The non-FMA mirror matches production
  bit-for-bit on every audited arithmetic node; the old explicit-FMA mirror did
  **not** (~58k/60k mismatches). The tier has been retargeted to
  production-exact non-FMA with `NoContraction`.
- **GPU == mirror == production on llvmpipe.** The non-FMA WGSL ladder R1–R6
  reads 0/60,000 on llvmpipe (GL, LLVM 22.1.8, wgpu/naga 30.0.1), and the mirror
  equals production, so the GPU output equals production on that adapter.
- **The contract is only guaranteed via SPIR-V passthrough.** Plain non-FMA
  WGSL on radeonsi (GL) diverges (R1 50,296/60,000) because the driver contracts
  `a*b+c`. The hand-written SPIR-V ladder carries `NoContraction` on every float
  op and is the path that can actually guarantee the contract. It assembles and
  passes `spirv-val`.
- **Every emitted shader is validated.** All WGSL variants are parsed+validated
  with Naga 30.0.1 in tests; the builtin inventory is `{bitcast, floor, fma,
  select}`; emitted SPIR-V passes `spirv-val`. The `Cache` unwrap is verified as
  pure-identity (flat-cache test drives the production caching sampler);
  `Interpolated` is never unwrapped.

## What is open

- **RADV hardware result (PENDING-HW).** No hardware run at the current commit
  exists. `tools/perlin_spirv_probe.sh` now prints the commit hash, adapter,
  driver, float-controls and per-rung counts, and is marked PENDING-HW until a
  run at that commit is pasted back. A software pass does not certify hardware.
- **Offset rung.** The IR narrows f32 coordinates on CPU; production shifts f64
  coordinates before narrowing. This is a representational boundary, recorded
  OPEN, not claimed production-exact.
- **Min/Max NaN / signed-zero edge.** Normal inputs match production; the
  scalar `java_min` vs bulk early-out difference on NaN/±0 still needs a
  dedicated input set before those cases are called bit-exact.
- **lavapipe** was not reachable in the sandbox (wgpu fell back to GL), so no
  Vulkan software run was recorded.

## One question

**Do you want an exact-or-off GPU density tier at all?** The arithmetic can be
made production-exact on a certified adapter via SPIR-V passthrough, but it is
per-(device, driver) certification, off by default, and only covers the exported
pointwise subset (the vanilla overworld router still exports 0 of 8 fields). If
the answer is no, this stays a documented investigation; if yes, the next
claimable step is #19146 (port rung 2 and gate 0/60,000), followed by a hardware
certificate.

🤖 Generated with [OpenCode](https://opencode.ai)
