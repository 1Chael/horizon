# Phase 0 report — Recon

Result line: `Phase 0: GATE G0 PASS`

## 1. Environment (MEASURED, 2026-12-15)

- Host: AMD Ryzen 5 6600H (6c/12T), 14 GiB RAM, `/dev/dri/renderD128` present.
- Rust: rustc/cargo 1.100.1.
- OpenCL ICDs in `/etc/OpenCL/vendors/`: `amdocl64.icd`, `pocl.icd`, `rusticl.icd`;
  loader `/usr/lib/libOpenCL.so.1`; `clinfo` from `/opt/rocm/bin`.
- Devices (`clinfo`, MEASURED): rusticl GPU 6 CU OpenCL C 1.2; AMD APP GPU
  (`cl_khr_fp64` listed) OpenCL C 2.0; PoCL CPU 12 threads (`cl_khr_fp64` listed).
  Full certs: Phase 1 (`ocl-cert`).

## 2. Asset inventory (DOC, horizon checkout `wip/gpu-density-exact-tier` @ `cbb08efd3ef`)

| Asset | Path | Notes |
|---|---|---|
| Production sampler (oracle) | `crates/horizon-core/src/density/mod.rs` `DensitySampler` | `sample_volume` default = per-point `sample_value` |
| Graph IR | `crates/horizon-core/src/density/graph/mod.rs:64` `GraphNode` | acyclic FunctionId graph |
| SPIR-V emitter front-end | `crates/horizon-core/src/density/{program.rs,spirv.rs}` + example `density_spirv_emitter_probe` (in `horizon-client-lib`) | reuse walk/typing for OpenCL C backend (plan §3) |
| Leaf probes | `crates/horizon-client/examples/gpu_leaves_*.rs`, `perlin_spirv_probe.rs` | WGSL-era; coordinate reduction validated Phase 65 |
| Min/max audit | `crates/horizon-core/examples/density_minmax_audit.rs` | vs Java 26 (0/392 after fix, Phase 56/59) |
| Baseline benches | `crates/horizon-world/examples/chunkgen_baseline.rs`, `chunkgen_bench.rs`, `hybrid_leaf_probe.rs` | need exported worldgen bundle dir arg |
| Harness suite | `tools/test_*density*`, `test_*worldgen*`, `test_*noise*` … | L3 gate (Phase 6) |
| Closeout docs | `docs/gpu-density-closeout.md`, `docs/gpu-noise-parity-progress.md`, `docs/density-ir-design.md`, `docs/session-handoff.md` | economics + reopen bar |

Buildability: `cargo check -p horizon-world --example chunkgen_baseline --example chunkgen_bench -p horizon-core --example density_minmax_audit -p horizon-client-lib --example density_spirv_emitter_probe -p horizon-client --example gpu_leaves_hybrid` — **PASS** (59.17 s, `MEASURED` 2026-12-15; first attempt used wrong package for the emitter probe, corrected).

## 3. Production path and hook design (DOC, code read 2026-12-15)

- Chunk density: `worldgen/terrain.rs:675` (protected `fill_noise_inner`)
  calls `final_density.sample_volume(context, density, volume)` with the full
  block volume (16×sy×16, step 1; verified at terrain.rs:651-675).
- Samplers built in unprotected `worldgen/router.rs` (`NoiseRouter::compile`
  → `RouterSamplers` of `Arc<dyn DensitySampler>`); trait lives in
  `horizon-core/src/density/mod.rs` (unprotected).
- **Hook (no protected edit):** a wrapper `DensitySampler` (new file in
  `horizon-core/src/density/`, host-adapter patch) delegates `sample_volume`
  to a `DensityBatchProvider` (§4 of plan) and falls back to the inner sampler
  on `Declined`. Wired in `NoiseRouter::compile` (unprotected `router.rs`).
- Scope staging: pointwise roots (climate, aquifer, veins) batch directly.
  `final_density` contains `Interpolated` nodes: production `sample_volume`
  does coarse-lattice + trilinear fill internally, so a pointwise provider
  must replicate fill order exactly (production order in protected
  `density/interpolation.rs`, read-only mirror) — Tier 1b, gated by L2.
  If corner-replication cannot match bulk order bit-for-bit, stop per plan
  rule 3 (proposed protected patch) — not expected to be needed for 1a.

## 4. Node coverage matrix (DOC, from `GraphNode`/`GraphUnary`/`GraphBinary` enums)

Roots: 8 router fields (`temperature, vegetation, continents, erosion, depth,
ridges, chunk_surface_level, final_density`, router.rs:19-27) + 6 aquifer roots
(`barrier, fluid_level_floodedness, fluid_level_spread, lava, exclusion,
surface_level`, aquifer/config.rs) + ore-vein density functions (same registry
compiler; names in `horizon-port-pack` noise_settings upgrade).

| Node (GraphNode) | Params | Needs exact transcendental? | GPU-feasible (exact)? |
|---|---|---|---|
| Constant | f32 bits | no | yes (raw bits) |
| Noise (shifted Perlin) | NoiseId, xz/y scale f64, shift fns | no (fade = poly) | yes (Tier 0, CPU reduction) |
| OffsetNoise | NoiseId, ShiftNoiseKind | no | yes |
| BlendedNoise (old_blended) | 2 large Perlin + warp | no | yes |
| EndIslands | seed fn | no (poly + floor) | yes w/ jsem floor/casts |
| WorldField (BlendAlpha/Offset/Beardifier) | external field | no | only as uploaded per-point input; else graph Unsupported |
| BlendDensity | input fn | no | yes pointwise |
| Reference | input + holder | no | value-transparent (holder identity must not affect value) |
| Gradient | axis/tiling/from/to/low/high | no | yes (integer + lerp order) |
| Unary Abs/Square/Cube/HalfNeg/QuarterNeg/Negate/Reciprocal/Squeeze/Sign | input | no (`Reciprocal` = correctly-rounded div, probe-verified) | yes |
| Unary Log | input | **yes — f64 libm → f32; OpenCL log not correctly rounded** | **no → graph Unsupported** |
| Unary Sqrt | input | sqrt double correctly rounded (spec; probe verifies) | yes if probe passes (double sqrt then cast, mirror production) |
| Binary Add/Sub/Mul/Div/Min/Max | left/right | no (mul/div correct rounding probe-verified; min/max = jsem) | yes |
| Round (Floor/Round/Ceil/Truncate) | input, multiple | no | yes w/ jsem (Java Math.round bit trick) |
| Power | base, exponent | **yes — powf/pow not correctly rounded** | **no → graph Unsupported** |
| Clamp | input, min, max | no | yes (order: production clamp impl) |
| Choice | input, min, max, inside, outside | no | yes (branch selects evaluated value; evaluate both? semantics = lazy, values pure → same result) |
| Lerp | alpha, first, second | no | yes (production lerp order) |
| Slice | axis, coordinate, input | no | yes |
| Cache | input | no | value-transparent if cache is memo-only (verify L2) |
| Interpolated | input, xz, y cells | no | Tier 1b only (fill-order replication); else Unsupported |
| Surface | density, upper, lower, height | no | yes pointwise (pure fns of inputs) |
| IntervalSelect | input, thresholds, branches | no | yes |
| DistanceToPoint | point, metric | no (sqrt in euclidean metric?) | yes iff metric needs no banned transcendentals; verify per metric |

Coverage verdict (INFERRED): every vanilla preset root is expected supported
except graphs containing `Log`/`Power`/`WorldField`-dependence/`Interpolated`
(Tier 1b). L2 must prove per-preset support empirically (Phase 4 gate).

## 5. Baselines

Re-run 2026-12-15, release, seed 0, 64 chunks, bundle `.local/horizon-client/26.3/worldgen`
(raw: `data/phase00-baseline-seed0.txt`, `data/phase00-hybrid-seed0.txt`):

- `final_density.sample_volume` block: **3.387–3.392 ms/chunk** (`MEASURED`)
- Coarse lattice (5×49×5=1225) full graph: **2.737–2.739 ms/chunk** (`MEASURED`)
- Interpolation fill (block−coarse): **0.650–0.653 ms/chunk** (`MEASURED`)
- Leaves sum (37 leaves × 1225): **1.03 ms/chunk**, of which
  `old_blended_noise` **0.554 ms**; graph-with-leaves-constant **0.20 ms** (`MEASURED`)
- Coordinate reduction 0.014 ms; table 1225×28 B = **34,300 B/chunk** (`MEASURED`)

Consistent with Phase 68/69 session (block 3.16–3.28, coarse 2.50–2.60,
interp 0.66–0.68, leaves 0.96–0.97 incl. old_blended 0.51): session variance
only, no contradiction. Stage shares beyond density (surface/carvers/etc.)
not re-run this phase — Phase 37 table stands as prior `MEASURED`.

## 6. Deviations / not tested

- Deviation (recorded per D8): mul/div Phase-74 status — log shows it was
  **verified** vs vanilla 26.3 bytecode and the patch withdrawn; plan §2.4
  calls it unverified. We build on neither claim: L0/L2 tests re-derive
  scalar/bulk mul/div semantics from the production sampler directly.
- Not tested yet: preset node census from exported data (bundle exists;
  per-preset census is a Phase 4 L2 deliverable), OpenCL device certs (Phase 1).

## 7. Recommended next step

Complete §5 baselines, then Phase 1 (loader + cert) — no user decision needed.
