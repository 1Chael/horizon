# GPU world generation (OpenCL, experimental)

Exact-or-off OpenCL acceleration for the density pipeline
(`final_density` volumes), built as an optional external crate
(`worldgen-ocl`, MIT) plus a Horizon patch series. **It is measured
slower than CPU on the only device tested so far, and its default
effect is off.** There are no speed claims in this document.

## What it is

- A `DensityBatchProvider` implementation that evaluates density
  graph segments on an OpenCL device with bit-identical arithmetic
  to the CPU path, declining to CPU whenever anything is uncertain
  (unsupported nodes, unready programs, timeouts, faults).
- Certified per device: a known-answer probe (contraction
  detection, correctly-rounded divide/sqrt checks) decides which
  build options may be used on which device. Failure = rejection =
  CPU path, always.
- Safe first contact (Phase 17): elevation, probe builds and
  binary-cache loads first run in a `wgocl-probe` child process;
  a crash/hang there marks the device+driver key unsafe and the
  lane never retries it automatically. A crash sentinel disables
  the lane after an unclean exit. In `auto` mode, 1 in N served
  volumes is recomputed on CPU and compared (tripwire, not proof).

## What it is not

- Not faster on the tested hardware (AMD gfx1030 iGPU, Ryzen 5
  6600H): 0.88–0.91× same-session CPU at both 3.3 GHz and 4.5 GHz
  caps (Phase 16). See BENCHMARKS.md.
- Not "any GPU works": any device that *passes the probe* works
  exactly; every other device is rejected by design. See
  COMPATIBILITY.md.
- Not a mod-API feature today: no compute/worldgen access exists
  in the mod API, so this ships as a crate + patches (see
  JOURNEY.md).

## Default behaviour

- Setting default (where shipped behind the proposed setting) is
  **auto**: probe + calibrate once per device+driver, enable only
  where exact *and* measured faster (≥1.08× predicted); otherwise
  stay off. On the test machine auto stays off at both clocks.
- `force` is a dev-only value (requires `WGOCL_DEV=1`); it never
  sheds for speed (guard warns), but bounded waits, soft declines
  and panic containment always apply.
- Kill switch that beats everything: setting `Off`,
  `WGOCL_ENABLED=0`, or `/ocl off`.

## How to enable (dev builds today)

```
WGOCL_ENABLED=1 WGOCL_MODE=force <game>   # dev-only force
WGOCL_ENABLED=1 WGOCL_MODE=auto  <game>   # calibrator-gated
--wgocl-mode=auto                          # client CLI flag
gpuWorldgenMode=auto                       # options.txt key
wgocl-mode=auto                            # server.properties (dedicated)
```

Settings are read once at startup (restart required). The
Advanced-page button is a proposed edit (see PHASE-17-REPORT.md).

## How to debug

See DEBUGGING.md (`/ocl status|report|reset|off`, F3 lines, env
knobs, log tables, `ocl-cert`).

## Documents

- JOURNEY.md — decision record (mod / fork / WGSL / SPIR-V / OpenCL).
- CLEAN-ROOM.md — provenance procedure + disclosure draft.
- COMPATIBILITY.md — per-family labels + how to volunteer a bundle.
- BENCHMARKS.md — protocols and every table, including negatives.
- DEBUGGING.md — commands, env vars, log lines.
- SHIPPING.md — rollout design and evidence bar for default-on.
