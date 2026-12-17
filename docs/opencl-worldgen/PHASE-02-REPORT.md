# Phase 2 report — Conformance kit (L0)

Result line: `Phase 2: GATE G1b FAIL` (device-scoped; see §3 — stop per plan §12, needs user decision)

## 1. What was done

- Execution FFI + wrappers (`exec.rs`): context, queue (props symbol preferred,
  1.2 fallback), program+build-log, kernel, buffers, N-D range, blocking
  read/write, finish. Handles released in `Drop` via stored release pointers.
- `kernels/jsem.cl`: Java-semantics helpers mirroring production
  (`java_min/max` f32/f64 with NaN-operand return and ±0 bit rules,
  saturating casts, `Math.round` bit trick, masked shifts, wrapping int ops,
  `floorMod` incl. the `INT_MIN % -1 == 0` Java case — found by the probe
  panicking the Rust reference first, then fixed in both).
- `kernels/probe.cl` + `src/probe.rs`: 28 op categories, edge sets
  (±0, ±inf, NaN payloads, subnormals, binade boundaries) + deterministic
  random cases; 59,280 values/device/run. Arithmetic NaN *payload* diffs are
  counted separately (`nan_payload_diffs`) and do not fail a category: IEEE
  does not pin arithmetic NaN payloads and neither do the production audits
  (payload-pinned cases are min/max operand returns, tested strict).
- Every kernel starts `#pragma OPENCL FP_CONTRACT OFF`; exact builds use only
  `-cl-std=CL1.2` (banlist unit test). Verdicts cached on disk keyed by
  device label + options + source hash (`ocl-cert --probe[ -fresh]`).

Commands: `cargo fmt --all`; `cargo clippy --workspace --all-targets -- -D warnings`
(clean); `cargo test --workspace` (9/9 pass). Raw: `data/phase02-probe.json`,
`data/phase02-probe-rusticl-fp64.json`.

## 2. Numbers (MEASURED, 2026-12-15)

| Device | Build | Result | Time |
|---|---|---|---|
| PoCL CPU | exact (default) | **0 / 59,280 mismatches PASS** (12 NaN-payload diffs) | 47–49 ms |
| AMD APP gfx1030 GPU | exact (default) | **FAIL**: `div_f` 177/2,087, `sqrt_f` 103/2,075 (1-ulp, e.g. `x/x → 0x3f7fffff`) | 57 ms |
| AMD APP gfx1030 GPU | `-cl-opt-disable` (§5 retry) | **0 / 59,280 PASS** | 33 ms |
| rusticl GPU (`RUSTICL_FEATURES=fp64`) | exact + opt-disable | **FAIL both**: 3,588 mismatches (`div_d` 2,181, `sqrt_d` 1,045, `div_f` 225, `sqrt_f` 103, subnormal `add_f` flush) | 128/28 ms |
| rusticl GPU (default env) | cert | ineligible (no fp64, config 0x0) — Phase 1 | — |

Contraction detection (`-cl-mad-enable` build): **0 detected on every device**
(default builds also unfused). G1b's detection criterion is unmet; per plan
fallback, the banlist is enforced by unit test (`exact_options_contain_no_banned_flags`).

## 3. Gate assessment

G1b as written ("0 mismatches on every available device") **FAILS**: AMD APP
default build and rusticl (both builds). Per §5 protocol the outcomes are
device-scoped rather than global:

- PoCL: trusted in default mode.
- AMD APP: "optimizer bug on this driver" (default build rewrites float
  div/sqrt approximately; opt-disable is exact). Eligible **only** in
  opt-disable mode; its speed there is unmeasured (Phase 7 calibrator decides).
- rusticl GPU: rejected (fp64 emulation is not correctly rounded).

Also corrected in passing: `CL_FP_*` bit constants were off by one bit in
Phase 1 (fixed from `cl.h`); Phase 1 verdicts unchanged on these devices
(configs 0x3f/0x0). Cache caveat: key excludes driver feature env
(`RUSTICL_FEATURES`), so a stale rusticl verdict can be served across env
changes — recorded, to fix in Phase 5 cache keying (include driver version).

## 4. Deviations

- NaN-payload-insensitive comparison for arithmetic ops only (justified above;
  payload diffs still counted and reported).
- Probe remained under the 100 ms warm target on PoCL/AMD (33–57 ms);
  rusticl cold 128 ms.

## 5. Not tested

Leaves/graph (Phases 3–4), runtime faults (Phase 5), any speed claim.
AMD opt-disable *throughput* unknown — may fail D3 economics even where exact.

## 6. Decision needed (stop per §12)

- **A (recommended):** proceed with per-device eligibility — PoCL default-mode,
  AMD opt-disable-only, rusticl rejected. Phase 3 (double-based leaves) is
  viable on AMD even in opt-disable if calibrator later finds it worthwhile.
- **B:** stop the programme here (deliver Phases 0–2 as certified-exact PoCL tier only).
- **C:** implement software correctly-rounded float div/sqrt for AMD default
  build (complexity + perf risk; opt-disable already gives an exact mode).
