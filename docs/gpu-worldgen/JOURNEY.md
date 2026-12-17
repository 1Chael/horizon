# Journey — how we got to OpenCL (decision record)

Numbers below are taken from `docs/gpu-noise-parity-progress.md`
(the Phases 1–76 log on `wip/gpu-density-exact-tier`) and the
Phase 11–16 reports in `docs/opencl-worldgen/`. Where earlier notes
disagreed, both counts are stated and reconciled.

## Options considered

### A mod

The WASM mod API has no compute access, no render access and no
worldgen hook that can evaluate density graphs. A mod cannot host
this work. **Not taken.**

### A long-lived fork

A fork carrying GPU worldgen on top of Horizon would diverge from
upstream immediately and permanently; the maintenance cost buys
nothing an in-tree hook doesn't. **Not taken** as the shipping
form (the exact-tier work lived on a fork branch as research).

### wgpu / WGSL

Measured on RADV (AMD Radeon Graphics, REMBRANDT, Vulkan) with
WGPU/Naga: **50,656/60,000 Perlin and 48,157/60,000 Smeared-Perlin
mismatches** (`docs/gpu-noise-parity-progress.md` line 327, initial
R1 run; radeonsi GL: 50,296 and 47,709; lattice stages 0/60,000 on
both). The corrected strict-expression R1 comparison reported
**50,626/60,000** (same log, line 461), and the corrected
explicit-FMA R1 variant **8,986/60,000** (lines 549 and 575) — three
distinct probe variants, each verified in the log, not a
disagreement about the phenomenon: ~84% of samples diverge
because WGSL/Naga does not give the non-contraction, rounding and
denormal guarantees the production sampler has. WGSL therefore
cannot be exact on this hardware, and its contract is not
certifiable per device the way we require. **WGSL helper work was
stopped** (Phase 64: "WGSL cannot be exact on RADV … existing WGSL
stays research").

### Vulkan SPIR-V passthrough

Hand-written SPIR-V (Phase 44) and later emitter-generated SPIR-V
(Phase 64) with `NoContraction` on every float op, plus optional
`DenormPreserve` + `SignedZeroInfNanPreserve` execution modes
(`VK_KHR_shader_float_controls2`), executed via
`create_shader_module_passthrough`, reached **0 mismatches against
the production bulk sampler on RADV hardware (60,502 samples
tested, bulk mismatches 0; scalar-path notes differ where the
production scalar sampler short-circuits, which the bulk/volume
path — the one this feature uses — does not)**. llvmpipe also
passed, including accepting float-controls modes its feature bits
report as unsupported (Phase 44, OPEN).

So SPIR-V was **not shown to be impossible**. It was shown to be
*non-certifiable for an exact-or-off policy across vendors*: the
Vulkan specifications do not guarantee that a driver honours
`NoContraction`/float-controls semantics identically (Phase 44–47
record decorations present but inert-or-unverifiable on some
stacks, feature bits disagreeing with accepted execution modes),
and certification would rest on per-driver *behaviour* rather
than on a specification contract we can probe against. Economically
it was also unattractive: the measured ceiling for a free density
stage was ~1.03× (hybrid prototype, Phase 32/69) to ≤1.12× modelled,
with upload/dispatch/readback unmeasured on top.

### OpenCL

The OpenCL 1.2 specification offers the controls this needs
(correctly-rounded divide/sqrt build option, `-cl-fp32-correctly-rounded-divide-sqrt`
when advertised; no fast-math by default; `#pragma OPENCL
FP_CONTRACT OFF`), and — crucially — each device's behaviour is
verified by a known-answer probe before anything is enabled.
Devices that fail are rejected, exact-or-off. Chosen.

## Economics history (why the numbers are what they are)

- Hybrid prototype (CPU lattice + GPU fill): **1.03×** measured.
- Closed exact tier on the fork: correct but ≤1.12× modelled
  ceiling (Phase 69/75 closeout: OUTCOME B).
- Phases 6–8 (OpenCL programme): benchmarks were **vacuous** — an
  unsupported aquifer root fault-poisoned the session so the GPU
  path served ~0 volumes while reports claimed GPU timings. The
  Phase 11 audit found this; the fix (per-root classification
  pre-check) and the Phase 17 zero-served guard exist because of it.
- Phase 11.7: nothing ≥1.00× (best hybrid 0.92×).
- Phase 13: feeder/event-readback restructure → best 0.74×.
- Phase 14: batched launches bit-exact, host cost ~0, but device
  wall 1.83–2.11 ms/chunk → NO-GO.
- Phase 15: 401.6 cps steady at 257×257 absolute, 0.98× same-session.
- Phase 16: per-clock 0.91× (3.3 GHz) / 0.88–0.90× (4.5 GHz);
  fused-kernel register spilling identified (256 VGPR max, ~2,990
  spills); OpenCL ceiling declared for the tested iGPU.

## What would reopen the question

- A discrete GPU or a much weaker CPU in the test matrix where
  the ratio crosses ≥1.08× same-session (the calibrator already
  decides per machine; today it decides "off" here).
- A fused-kernel register diet (fission that wins at N=1 shape,
  or live-range shortening in codegen) cutting device time
  below ~1 ms/chunk.
- Vendor certificates arriving via `ocl-cert --bundle` showing
  exact+fast on other families (see COMPATIBILITY.md).
