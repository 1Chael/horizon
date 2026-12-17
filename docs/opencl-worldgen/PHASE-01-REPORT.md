# Phase 1 report — OpenCL bring-up, loader, device inventory

Result line: `Phase 1: GATE G1a PASS`

## 1. What was done

- Standalone workspace `worldgen-ocl/` (project root): crates `worldgen-ocl`
  (lib) and `ocl-cert` (bin). Hardened lints (`[workspace.lints]`, deny
  warnings/unwrap/indexing/`as`/arithmetic side-effects; `#[expect]` with
  reasons only), `overflow-checks = true` all profiles.
- Runtime loader (D5): system ICD loader loaded at runtime via `libloading`
  (ISC-licensed; `serde`/`serde_json` MIT|Apache-2.0 — permissive, recorded in
  crate manifest). Hand-written FFI for the 4 Phase-1 entry points
  (`clGetPlatformIDs/Info`, `clGetDeviceIDs/Info`); all driver data validated
  (null handles, exact-width scalars, UTF-8, bool bit-patterns ∈ {0,1},
  two-call size checks).
- OpenCL constants verified against `/usr/include/CL/cl.h` — this caught 7
  wrong values in my first draft (e.g. `CL_DEVICE_ENDIAN_LITTLE` is 0x1026,
  not 0x1033; `CL_DEVICE_MAX_CLOCK_FREQUENCY` 0x100C). Remaining values
  machine-checked against the header in-session.
- `capability gate`: fp64 advertised (extension or OpenCL 3.x + config),
  `CL_FP_ROUND_TO_NEAREST|DENORM|INF_NAN` bits, compiler available, little-endian.
- `ocl-cert` prints certificates as JSON; no serials/UUIDs/hostnames queried.

Commands / evidence (`MEASURED`):
`cargo fmt --all` clean; `cargo clippy --workspace --all-targets -- -D warnings`
clean; `cargo test --workspace` 6/6 pass (info parsing, bool bit-patterns,
capability verdict, forced-absent-runtime). Raw cert: `data/phase01-cert.json`.

## 2. Devices reached (MEASURED, 2026-12-15)

| Platform | Device | CU | FP64 config | Gate |
|---|---|---|---|---|
| rusticl | AMD Radeon Graphics (radeonsi, rembrandt) GPU | 6 | 0x0, no `cl_khr_fp64` | **ineligible** |
| AMD APP (3581.0) | (ROCm OpenCL GPU) | 3 | 0x3f, `cl_khr_fp64` | eligible |
| PoCL 7.2 | CPU | 12 thr | 0x3f, `cl_khr_fp64` | eligible |

Absent-runtime behaviour (`MEASURED`): `WGOCL_FORCE_NO_RUNTIME=1 cargo run -p ocl-cert`
→ stderr `worldgen-ocl: OpenCL runtime not found; GPU worldgen disabled`, exit 0. ✔

## 3. Deviations / notes

- `CL_DEVICE_DOUBLE_FP_CONFIG=0x3f` on eligible devices does **not** include
  the correctly-rounded-divide-sqrt bit (0x80); per plan the probe is the
  authority, bit is recorded as a claim only.
- rusticl warning about unpatched libclc printed by the driver to stderr
  (not ours); rusticl fp64 may be enableable via `RUSTICL_FEATURES=fp64` —
  untested this phase, Phase 2 will retry cert with it if needed.
- No packages installed: PoCL/ROCm/Rusticl already present (`MEASURED`).

## 4. Not tested

Probe (Phase 2), context/queue/program execution, GPU-vs-CPU exactness.

## 5. Next step

Phase 2: context/queue/program/kernel/buffer FFI, `jsem.cl`, L0 probe.
