# Phase 6 report — Host integration and end-to-end exactness (L3)

Result line: `Phase 6: GATE G4 PARTIAL PASS` (voxel identity proven; full harness suite with GPU forced not run — see §3)

## 1. What was done

- Scratch worktree of horizon `wip/gpu-density-exact-tier` (detached HEAD
  `cbb08efd3ef`, under `horizon/.scratch/horizon-wt`, removed after patch
  extraction) + patch series in `worldgen-ocl/patches/horizon/`:
  - `0001-core-provider-hook.patch` (206 lines): `DensityBatchProvider`
    trait + `ProviderSampler` wrapper + process-global registration +
    shadow mode (`WGOCL_SHADOW=1`, debug hard-fail, release falls back to
    CPU result) in horizon-core; `WorldFields::has_dynamic_fields()`
    decline gate (blender non-empty or any bound field sampler);
    `FunctionId`/`NoiseId::index()`, `DensityGraph::noise_definition()`,
    `MultipointSpline::coordinate()/points()` accessors.
  - `0002-world-adapter.patch` (574 lines): router/aquifer sampler wrapping
    (unprotected files only), `worldgen/gpu_adapter.rs` (live-graph
    `GraphDump` builder with replicated noise/blended tables, dispatcher
    provider start, `DensityBatchProvider` impl), Cargo path dependency
    (recorded relative `../../worldgen-ocl/...` for a sibling checkout;
    scratch used an absolute path, rewritten in the saved patch).
- No protected file touched (`perlin.rs`, `interpolation.rs`, `generator.rs`,
  `terrain.rs` unchanged; verified by patch file list). The per-pipeline
  injection point (dimension-correct provider scoping) would need a
  `generator.rs` change → recorded as proposed work in the Phase 10 RFC,
  not applied (plan rule 3 / stop S2 avoided by scoping v1 to one
  settings preset per process).
- Dev tools archived in `patches/horizon/dev-tools/` with regen commands
  and the Horizon commit they were built against.

## 2. Numbers (MEASURED)

- L3 voxel identity (`opencl_shadow_check`, full overworld proto chunks
  incl. structures/decoration, section+heightmap+postprocessing dump):
  **27 chunks identical, seeds 0,1,2,3** (one seed per process — provider
  registration is process-global per-seed in v1) + **shadow mode seed 0
  PASS** (in-wrapper dual-compute compares on every filled volume).
- Regression reruns (standalone): L0 probe chosen modes unchanged;
  L1 leaves **0 / 20,971,520**; Tier 1a/1b as Phase 4.

## 3. Deviations / not tested

- Full differential-harness suite (300+) with GPU forced: **not run**.
  Harnesses spawn fresh probe processes that never call
  `gpu_adapter::init_from_bundle`, so the wrapper is inert there (CPU
  path). Exercising them with GPU active needs the entry-point init hook
  (proposed patch, Phase 10 RFC). L3 evidence instead comes from the
  shadow-check example over real pipelines (structures on).
- Multi-seed/multi-dimension providers in one process: unsupported in v1
  (single-settings, single-seed registration); documented limitation.
- CPU-off regression at host level: Phase 5 in-process proxy measured
  65.9 vs 66.0 ms median (~0.2%, within noise); host-level A/B is
  Phase 7's protocol.

## 4. Next step

Phase 7 measurement protocol (`ocl_bench` in scratch + standalone numbers)
after the Phase 5 soak completes (contention-free runs), then S7 checkpoint.
