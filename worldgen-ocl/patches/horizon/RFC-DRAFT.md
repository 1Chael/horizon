# RFC draft (🤖 agent draft — not posted): optional exact-or-off OpenCL density tier

> 🤖 Draft for maintainer review. Nothing here is posted or pushed.

## Proposal

An optional, separately-versioned crate (`worldgen-ocl`, standalone Cargo
workspace) that accelerates density evaluation through OpenCL, wired into
the host by two small patches (below). Default: **off**, unless a
per-device calibrator measures an end-to-end gain ≥1.08× on that machine.

## Design invariants

- **Exact-or-off**: a device is used only after passing the L0 conformance
  probe (59,280 semantic cases incl. correctly-rounded div/sqrt, NaN/±0
  min/max payloads, saturating conversions) in its recorded build mode
  (`default+fp32crdsq` where advertised, else opt-disable). Any failure
  at runtime disables the tier stickily for the session; CPU regenerates.
- **Faster-or-off**: enablement is per-device from an ABBA end-to-end
  benchmark of full proto chunks with all workers busy; opt-in `force`
  between 1.00× and 1.08×; never enabled below 1.00×.
- **Clean room**: kernels were written from the Khronos OpenCL spec and
  this project's own sampler semantics. No other mod's code was read.
- **No protected-file changes**: the hook is a wrapping sampler installed
  from unprotected files (`router.rs`, `aquifer/config.rs`); CPU remains
  the reference everywhere.

## Evidence today (this machine: Ryzen 5 6600H, Radeon iGPU)

- L0: PoCL + AMD APP exact in `default+fp32crdsq`; Mesa rusticl rejected
  (FP64 emulation not correctly rounded).
- L1 leaves: 0 / 1,048,576 per kind per device per mode vs production.
- L2 graphs: pointwise roots 0 mismatches (50 seeds); `final_density`
  segmented volumes 0 / 98,304 × 4 chunks.
- L3: voxel-identical proto chunks (4 seeds × 27 chunks, structures on),
  shadow mode available (`WGOCL_SHADOW=1`).
- Throughput verdicts (Phase 7, this machine): end-to-end proto chunks
  0.997x / 0.994x / 0.996x at 1/4/12 workers (ABBA, identity-checked) —
  i.e. certified-exact but not faster; the tier therefore ships
  default-off (`auto` never enables it here per the 1.08x bar).

## Patch series (against horizon `wip/gpu-density-exact-tier` @ cbb08efd3ef)

| Patch | Files | Insertions | Purpose |
|---|---|---|---|
| 0001-core-provider-hook | horizon-core density (`batch_provider.rs`, mod wiring, `WorldFields::has_dynamic_fields`, graph/spline accessors) | 147 | trait + wrapper sampler + registration + shadow mode |
| 0002-world-adapter | horizon-world (`gpu_adapter.rs`, router/aquifer wrapping, Cargo dep) | ~570 diff lines | live-graph dump builder + dispatcher provider registration |

Known limitations needing maintainer decisions:

1. Provider registration is process-global and single-settings/single-seed
   (v1). Per-pipeline injection (dimension-correct scoping) needs a small
   change in `worldgen/generator.rs` (protected in our working rules) —
   proposed separately, not included.
2. Entry-point auto-init (where startup registers the provider) is not in
   these patches; the example/shadow harness calls it explicitly.
3. `worldgen-ocl` crate licence: currently LGPL-3.0-or-later (matching
   Horizon); its dependencies are permissive (ISC/MIT/Apache-2.0), so
   MIT OR Apache-2.0 is also available as an option — maintainer choice.

🤖 Generated with [OpenCode](https://opencode.ai) (draft, unposted)
