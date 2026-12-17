# Phase 2b report — mode ladder, f32 inventory, cert hygiene

Result line: `Phase 2b: GATE G1c PASS` (under amended G1b wording, plan §5 as amended)

Decision applied: continue, option A modified (no software f32 div/sqrt, no stop).
Hypothesis from spec **confirmed** (see §2).

## 1. What was done

- **Mode ladder** (`probe::ladder_modes`): `default[+fp32crdsq]` then
  `opt-disable[+fp32crdsq]`; flag `-cl-fp32-correctly-rounded-divide-sqrt`
  included **only** when `CL_FP_CORRECTLY_ROUNDED_DIVIDE_SQRT` is set in
  `CL_DEVICE_SINGLE_FP_CONFIG`. All modes keep `#pragma OPENCL FP_CONTRACT OFF`
  and `-cl-std=CL1.2`; banlist unit test updated (flag required-not-banned;
  ladder unit test asserts flag presence/absence by config bit).
  Chosen mode recorded per report (`mode`) and in cached verdict key (options).
- **Kernel launches** pad global size to the kernel's preferred work-group
  multiple with an in-kernel `count` bounds guard (probe.cl arg 5).
  In-order queue remains the default (`Queue::create`); hints optional.
- **Cert additions**: `single_fp_config`, `correctly_rounded_single`,
  `host_unified_memory`, `queue_properties`, `fp64_native` (heuristic label:
  false only for the Mesa rusticl stack — probe remains the authority),
  `env_overrides` (allowlisted `RUSTICL_FEATURES`, `RUSTICL_ENABLE`,
  `HSA_OVERRIDE_GFX_VERSION` name=value when present; no identifiers).
- Fixed along the way: `clGetProgramBuildInfo`/`clGetKernelWorkGroupInfo` are
  6-argument calls — the shared 5-arg shape misqueried them (empty build log,
  likely rusticl segfault). Proper types now; build logs propagate.
- Fixed Phase 1 `CL_FP_*` bit constants (off by one; verdicts unchanged).

Commands: `cargo fmt --all`; `cargo clippy --workspace --all-targets -- -D warnings`
(clean); `cargo test --workspace` (10/10). Raw:
`data/phase02b-probe.json`, `data/phase02b-probe-rusticl-fp64.json` → `phase02b-probe-rusticl.json`.

## 2. Results (MEASURED, mismatches/values; 59,280 values per run)

| Device | Mode | f64 arith | f32 div/sqrt | f32 other | conversions | int/shift/wrap | min/max | contract | abs bits |
|---|---|---|---|---|---|---|---|---|---|
| AMD APP gfx1030 | default+fp32crdsq | 0/13183 | 0/4162 | 0/6261 | 0/8300 | 0/12984 | 0/9728 | 0/512 | 0/4150 |
| AMD APP gfx1030 | opt-disable+fp32crdsq | 0/13183 | 0/4162 | 0/6261 | 0/8300 | 0/12984 | 0/9728 | 0/512 | 0/4150 |
| PoCL CPU | default+fp32crdsq | 0/13183 | 0/4162 | 0/6261 | 0/8300 | 0/12984 | 0/9728 | 0/512 | 0/4150 |
| PoCL CPU | opt-disable+fp32crdsq | 0/13183 | 0/4162 | 0/6261 | 0/8300 | 0/12984 | 0/9728 | 0/512 | 0/4150 |
| rusticl GPU (fp64 forced) | default | 3226/13183 | 332/4162 | 30/6261 | 0/8300 | 0/12984 | 0/9728 | 0/512 | 0/4150 |
| rusticl GPU (fp64 forced) | opt-disable | 3226/13183 | 332/4162 | 30/6261 | 0/8300 | 0/12984 | 0/9728 | 0/512 | 0/4150 |

- **f64 ops pass in the default build on AMD** (explicitly: div_d/sqrt_d and
  all f64 arith 0 mismatches in both modes; Phase 2 already showed this).
- AMD eligible mode: **`default+fp32crdsq`** (chosen; first passing ladder rung).
  Both exact modes recorded for Phase 7 calibration; probe elapsed times are
  not speed evidence (AMD 193 ms vs 164 ms warm probe incl. launch overhead).
- Mad-detection: still 0 everywhere (banlist unit test is the enforcement, per amended G1b).
- Device facts MEASURED via certs: AMD + PoCL `single_fp_config=0xbf`
  (CRDSQ bit set), `host_unified_memory=true`; rusticl `0x6` (no CRDSQ, no fp64
  by default), `fp64_native=false`, env `RUSTICL_FEATURES=fp64` recorded;
  queue props recorded per cert (AMD 0x2 = profiling only, no out-of-order).

Rusticl breakdown (both modes identical): `div_d` 2181/2777, `sqrt_d` 1045/2075,
`div_f` 225/2087, `sqrt_f` 107/2075, `mul_f` 26/2087, `add_f` 4/2087 (subnormal
flush). Everything else passes. **Rejected; no debugging spent (per decision).**

## 3. f32 usage inventory (production path, DOC)

Blocking f32 **division** sites (must match exactly; div_f probe is blocking):
`BinaryOp::Divide` scalar+bulk (`density/arithmetic.rs:272,301`),
`DivideInto` (:117), `UnaryOp:: Reciprocal` `1.0/value` (:95),
`Round` apply `input / multiple` (`rounding.rs:44`), `Spline` alpha
`(input - location) / width` (`spline.rs:99`), `Squeeze` `v/2 - v³/24`
(`program.rs:655`). All are plain f32 `/` → correctly-rounded f32 div required.

f32 **sqrt**: none directly — `UnaryOp::Sqrt` is `(value as f64).sqrt() as f32`
(`arithmetic.rs:91`). Kernel route: double sqrt (probe-passing) + cast =
bit-identical. `sqrt_f` probe: **non-blocking hygiene** provided kernels use
the double route for Sqrt nodes; recorded as a kernel-design constraint.

Leaf internals are f64 (`noise/perlin.rs:337` f64 division, wrap in
`noise/mod.rs:117` f64) → double div/sqrt probing covers them.

## 4. Not tested

Leaf/graph kernels (Phases 3–4); AMD mode *speed* (Phase 7 protocol only);
out-of-order/multi-queue (not offered/needed: in-order default stands).

## 5. Next step

Phase 3 (Tier 0 leaves, L1) with the ladder in place; record both AMD modes
in diagnostics. No user decision needed (G1c passes under amended wording).
