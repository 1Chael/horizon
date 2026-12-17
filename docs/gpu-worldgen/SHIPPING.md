# Shipping design — OpenCL worldgen (exact-or-off)

Updated for Phase 17 (B1 measured CPU cost + online windows, B2 child-process first contact + crash sentinel + validation-gated cache load, B3 render duty-cycle, B4 sampled self-check, B5 settings). See PHASE-17-REPORT.md.

Decision document. Nothing here is implemented as default-on until
the evidence bar at the bottom is met.

## Principle

Default ON must mean *on only where it is exact and faster*, never a
risk elsewhere. The provider is exact-or-off by construction:
certified devices + ladder modes that passed the known-answer probe,
bit-exact kernel arithmetic, CPU fallback on any doubt.

## Proposed rollout

1. **Opt-in first** (current): `WGOCL_ENABLED=1`, playtest kit,
   `WGOCL_MODE=force|auto|off`. Kill switches: `WGOCL_MODE=off`,
   `WGOCL_ENABLED=0`, `/ocl off` in-game, and the governor guard
   (`WGOCL_GUARD=shed `in auto).
2. **Default `auto` for certified device families only**, after the
   evidence bar below. `auto` = calibrator-gated (≥1.08 predicted
   gain) + sustained-excess latch with periodic re-test. CPU-class
   OpenCL devices are skipped in auto (they compete with workers)
   unless forced (`WGOCL_DEVICE=` override).
3. Never default-on for uncertified devices, unknown drivers, or
   when the probe cache is cold *and* calibration cannot complete.

## First-run behaviour (exact)

1. Worldgen starts on CPU immediately — nothing blocks on the GPU.
2. In the background: device enumeration + certificate probe
   (known-answer leaves/graph checks, contraction detection).
3. Program binaries compile in the background (dispatcher idle gaps,
   `not_ready` declines to CPU meanwhile); disk cache
   (SHA-256 keyed by source+options+platform+device+driver+CL
   version+crate version) is consulted after a per-session
   known-answer validation; corrupt/stale entries rebuild.
4. Calibrator measures service time; verdict (mode, copy mode,
   clock, workers) cached per device+driver in the verdict cache.
   Invalidation: driver change, crate version change, worker-count
   change, or >20% CPU clock-cap change → background recalibration,
   never blocking worldgen.
5. Lane enables only if predicted gain ≥1.08× (D3); otherwise stays
   off and logs why. In `auto`, a shed lane re-tests periodically.

## What is logged

- Banner: device, driver, chosen ladder options, fp64, compute
  units, memory, mode, guard, env overrides present (names+values of
  OpenCL-related vars only).
- Periodic (30 s / pregen summary): per-root served/declined,
  per-kernel launches/points/enqueue (device_ms when profiling
  timestamps exist), cache misses/bytes/wasted, program-cache
  hit/build/corrupt counters, CPU freq + worker count, thread CPU
  table, guard warnings with numbers.
- No device UUIDs, hostnames, usernames, or absolute home paths in
  committed logs or cache keys (keys are hashes).

## Failure modes and fallbacks

| Failure | Behaviour |
|---|---|
| No OpenCL runtime / no eligible device | CPU path, one banner line |
| Probe mismatch (contraction etc.) | Device rejected for that ladder mode; next mode tried; all fail → device skipped |
| Build failure (bad option/device limits) | Ladder steps down; persistent failure → lane off |
| Program cache corrupt/stale/concurrent | Header+hash validation fails → rebuild from source, atomic publish under lock file |
| Driver crash on binary load (observed historically on AMD) | Load is validation-gated; `WGOCL_PROGRAM_CACHE_LOAD=0` disables loading (store still happens) |
| Kernel/driver hang or timeout | Bounded sync waits (`max_wait`), soft declines to CPU; fault latch disables lane |
| Provider panic (any thread) | `catch_unwind` → lane disabled, CPU continues (Phase 14) |
| Shared GPU (another app) | Timing meaningless; banner warns; calibrator may say off |
| iGPU thermal/power coupling | Calibrator at both clocks required (Phase 16 verdict); verdict cache invalidates on clock-cap change |

## Build-option policy

The Phase 2b ladder stays (`default+fp32crdsq` → `opt-disable+fp32crdsq`
→ reject). Only probe-passed options are used per device; banned
fast-math stays banned; no vendor-specific flags ship. The full
option string is part of every cache key. Extra user options are
accepted only via env in dev mode, re-run the probe, and are never
persisted as an auto verdict.

## Capability adaptation

Buffer sizes and batch bounds derive from queried limits
(`CL_DEVICE_MAX_WORK_GROUP_SIZE`, preferred multiple/wave size,
local memory, max alloc, global memory, address bits, FP configs,
queue properties). No hard-coded wave size. CI lane uses PoCL (CPU
device) as the portable reference; local AMD device tested in both
modes during development.

## Dedicated server / headless notes

- Same provider path; `WGOCL_MODE` env controls behaviour.
  Dedicated servers typically run `auto` candidates only after
  certification; worldgen never blocks on GPU readiness.
- Headless pregen: `/pregen` JSON includes freq, workers, cache
  counters, per-root/kernel tables for reproducibility.
- Program/verdict caches live in the OS cache dir
  (`$XDG_CACHE_HOME/worldgen-ocl` or `~/.cache/worldgen-ocl`),
  overridable with `WGOCL_PROGRAM_CACHE` / `WGOCL_CACHE_DIR`;
  size-capped (512 MB programmes, pruned by age/size).

## Remaining risks

- Driver miscompiles beyond probe coverage (mitigated by per-session
  known-answer validation + bit-exact harnesses, not eliminated).
- Shared-GPU contention invalidating calibration.
- iGPU thermal/power coupling making gains clock-dependent
  (measured: lane relatively better on slower CPUs — calibrator
  must decide per clock).
- Kernel register spilling on the fused outer kernel limits
  headroom on small iGPUs (Phase 16.1-C: ~2990 VGPR spills measured;
  fission at cache boundaries helps large batches, hurts the
  per-chunk shape — not shipped as default).

## Evidence required before default-on

- Certificates from at least two vendors (e.g. AMD + NVIDIA or
  Intel) via `ocl-cert --bundle` + validator, recorded in
  COMPATIBILITY.md.
- Clean CI lane (PoCL) + local-device runs at two CPU clocks
  showing ≥1.08× same-session gain and identical output.
- Soak runs (≥30 min) with zero panics and fault-injection suite
  green.
- Maintainer decision on the Horizon licence question
  (LICENSE-MEMO.md) before any upstream default change.
