# Compatibility

"Any GPU" means: any device that passes the probe works exactly;
every other device is rejected by design and the game runs on CPU.
We cannot test every vendor. Labels below are per device family +
driver stack, from `ocl-cert` certificates and probe reports.

| Family | Label | Evidence |
|---|---|---|
| AMD gfx1030 iGPU (ROCm OpenCL, `gfx1030`) | TESTED-PASS (exact, slower) | Full programme Phases 1–16: certificates, probe pass in `default+fp32crdsq`, bit-exact harnesses, 0.88–0.91× vs CPU |
| PoCL CPU device (`cpu-haswell-*`) | TESTED-PASS (CI lane) | Eligible, probe passes; used as the portable CI reference. Skipped in `auto` (competes with workers) |
| Mesa rusticl (RADV via rusticl) | TESTED-REJECTED | No native FP64 default; forced-FP64 mode produced thousands of L0 mismatches (Phase 2b). Rejected by capability + probe |
| NVIDIA (any) | UNTESTED | No device available; volunteer bundles welcome |
| Intel (any) | UNTESTED | No device available; volunteer bundles welcome |
| Other AMD discrete (`gfx1100` etc.) | UNTESTED | No device available; volunteer bundles welcome |

## Capability matrix (simulated limits)

Capability gating is unit-tested with simulated configurations
(`Capability::evaluate`): missing rounding/denormals/inf-NaN,
missing compiler, big-endian, and missing FP64 advertisement each
produce rejection reasons and `eligible=false`; only a complete
config passes. Work-group/local-memory/max-alloc limits are
recorded verbatim in certificates (see bundle below) and launch
geometry is sized from the queried preferred work-group multiple
— no hard-coded wave size. PoCL runs the L1/L2 subsets in CI
(draft workflow in PR slicing docs); local AMD runs both ladder
modes in development.

## Volunteering a bundle

```
ocl-cert --bundle > bundle.json
python3 worldgen-ocl/playtest/validate-bundle.py bundle.json
```

The bundle contains certificates only (platform/device/driver
versions, capability bits, eligibility) with env override *values*
scrubbed to keys. No device UUIDs, hostnames, usernames or paths.
Paste the JSON into the tracking issue; maintainers update this
file from validated bundles.

## Driver-behaviour verification

Claims about driver behaviour in this project come from
measurement (probe results, crash reproduction, copybench,
register metadata via `llvm-readelf` on our own compiled
binaries) or from public Khronos/vendor documentation. Anything
not verified that way is labelled UNVERIFIED in the phase reports
rather than asserted from memory.
