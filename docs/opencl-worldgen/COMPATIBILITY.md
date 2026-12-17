# Compatibility matrix (generated from local certificates, 2026-12-15)

Devices are trusted only by passing the L0 probe in a recorded mode;
unknown devices are never trusted by default.

| Platform | Device | Driver (as reported) | FP64 | Single CRDSQ | Chosen mode | Verdict |
|---|---|---|---|---|---|---|
| Portable Computing Language (PoCL 7.2) | CPU (12 threads) | PoCL 7.2 LLVM 20.1.8 | config 0x3f | yes (0xbf) | default+fp32crdsq | eligible (CI/no-GPU) |
| AMD Accelerated Parallel Processing | gfx1030 (RDNA2 iGPU, 3 CU reported) | AMD-APP 3581.0 | config 0x3f | yes (0xbf) | default+fp32crdsq | eligible; e2e ~1.0× → auto-off (D3) |
| rusticl (Mesa) | Radeon Graphics (radeonsi, rembrandt), 6 CU | Mesa 26.2.3 | none by default (forced via `RUSTICL_FEATURES=fp64`) | no (0x6) | — | **blocklisted**: default ineligible; forced FP64 fails L0 (3,588 mismatches) both modes |

Blocklist (driver, device) entries:

- (`rusticl` any version tested here, `Radeon Graphics (radeonsi, rembrandt)`)
  with forced FP64: rejected — double div/sqrt not correctly rounded,
  f32 subnormal flush. Revisit only if the stack changes and the probe passes.
- Any device whose `CL_DEVICE_SINGLE_FP_CONFIG` lacks the
  correctly-rounded-divide-sqrt bit *and* whose f32 div/sqrt probe fails:
  rejected for graph tiers using f32 division (probe decides per device).

Environment notes: certificates record allowlisted overrides when present
(e.g. `HSA_OVERRIDE_GFX_VERSION=10.3.0` was set in this shell and is
recorded verbatim in certs; `RUSTICL_FEATURES=fp64` labels a device
non-standard). Results on a stock install may differ where overrides apply.

## Phase 11 addendum (2026-12-15)

- AMD gfx1030 verdict stands and strengthens: with the audit-fixed serving path
  and the pipelined mono/async provider (Phase 11 report §3–§4), every measured
  configuration is <1.00× end-to-end (best hybrid 0.92× @12 workers). D3: auto
  never enables on this device; opt-in threshold (≥1.00×) not met. The table
  row's "e2e ~1.0×" was the vacuous Phase 7 measurement; corrected values are
  in `PHASE-11-REPORT.md`.
- New provider surface (all exact-or-off, unchanged ladder/blocklist):
  async segmented tickets (fire-and-forget submit, bounded collect),
  EWMA governor with async shed, per-pipeline provider injection, entry hook
  `WGOCL_ENABLED=1` (also `WGOCL_COLLECT_GRACE_MS`, default 3).
- PoCL CPU device: exactness re-verified under the mono path (Tier 1b 0
  mismatches); the 11.7 worker-pattern protocol was not run on PoCL (shares
  host memory; turnaround profile differs).
