# Phase 10 report — Community kit and handover package (final)

Result line: `Phase 10: GATE PASS (handover complete)` — programme stops here (S8).

## Deliverables

- `ocl-cert` final: certificate JSON (no identifiers, env overrides
  recorded), `--probe` ladder verdicts with file cache, `--leaves`,
  `--graph`, `--graph1b`, `--segbench`, `--soak`, `--bench-cpuoff`.
- Compatibility matrix + blocklist: `docs/opencl-worldgen/COMPATIBILITY.md`.
- CI draft (not pushed): `worldgen-ocl/patches/horizon/ci-draft/`
  (PoCL lane script + workflow draft).
- Patch series: `worldgen-ocl/patches/horizon/0001-core-provider-hook.patch`
  (206 diff lines), `0002-world-adapter.patch` (574 diff lines; dep path
  rewritten to the documented relative sibling layout), dev-tools with
  regen commands + Horizon commit record.
- RFC draft (unposted, 🤖 marked): `patches/horizon/RFC-DRAFT.md`.
- Licence memo: `docs/opencl-worldgen/LICENSE-MEMO.md` (recommendation:
  MIT OR Apache-2.0; decision left to user — **open question 1**).

## W1–W5 verdicts

| # | Property | Verdict | Evidence |
|---|---|---|---|
| W1 | Exact | **PASS** | L0 0/59,280 (PoCL, AMD in chosen modes); L1 0/1,048,576 ×5 kinds ×2 devices ×2 modes; L2 Tier1a 0/36,000 (50 seeds), Tier1b volumes 0/98,304 ×4 chunks; cross-device identical (same oracle) |
| W2 | Robust | **PASS** | Fault suite 4/4 (bad-source sticky, timeout, disable/flip, shutdown); 30-min soak 709,207 batches 0 mismatches RSS flat; one real bug found+fixed (preferred_multiple stack overwrite) |
| W3 | Faster where enabled | **FAIL (honest negative)** | E2E 0.994–0.997× @1/4/12 workers (ABBA, identity-checked); D3: auto never enables on the measured device; tier ships certified-exact default-off |
| W4 | No regression when off | **PASS (proxy)** | In-process CPU-off proxy 65.9 vs 66.0 ms median (~0.2%, within noise); absent runtime = one log line, exit 0. Host-binary A/B is future work with entry hook |
| W5 | Community-ready | **PASS** | ocl-cert + matrix + blocklist + CI draft (PoCL, no GPU needed) + RFC/patch drafts |

## D3 verdicts per device

- AMD APP gfx1030: e2e 0.994–0.997× → **auto-never** (below 1.00× band floor);
  `force` opt-in available for experimentation.
- PoCL CPU: exact in `default+fp32crdsq`; not e2e-benched (shares cores
  with workers by construction) → auto-never by the same logic (INFERRED).
- rusticl: rejected at probe (see COMPATIBILITY.md blocklist).

## Cloud-run guide (criteria only; no instance names verified)

Choose an instance whose GPU advertises OpenCL 1.2+ with `cl_khr_fp64`
(Tier 1 graph kernels) or a correct f32 divide/sqrt config bit (Tier 0),
by *measured* FP64/FP32 throughput from the vendor's OpenCL device query
(`ocl-cert` prints compute units/clock/extensions), not marketing names;
confirm an ICD loader is installable headless, then paste the `ocl-cert
--probe` JSON into an issue. Nothing here was verified against a live
cloud offering.

## Open questions for the user

1. Crate licence: adopt the recommended MIT OR Apache-2.0 (currently
   LGPL-3.0-or-later in manifests)?
2. Per-pipeline provider injection (protected `generator.rs` patch) —
   wanted as a follow-up proposal, or keep single-settings v1?
3. Entry-point auto-init hook (unprotected client entry) — wanted in the
   patch series before any upstreaming attempt?
4. Async look-ahead submission (the Phase 8 headroom hypothesis) —
   worth a dedicated follow-up plan, or close the tier as exact-but-even?

## Retest conditions (when to remeasure W3)

Discrete FP64 GPU with measured round-trip; async overlap implemented;
worker counts ≥ physical cores with dispatcher batching across chunks;
or a workload shift (pregen-style chunky runs are the most favourable
shape: throughput-bound, latency-insensitive — untested here).
