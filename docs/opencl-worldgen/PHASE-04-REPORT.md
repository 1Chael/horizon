# Phase 4 report — Tier 1 density-graph compiler (L2)

Result line: `Phase 4: GATE G2b PASS` (coverage-bounded; see §4)

## 1. f32 vs f64 resolution (review note 1 — resolved, not a wording slip)

Production sampling arithmetic is **f32** throughout the graph and leaf
evaluation: `DensitySampler::sample_value -> f32`, `UnaryOp`/`BinaryOp` f32
(`density/arithmetic.rs`), spline f32 (`spline.rs:24-30` locations/derivatives),
Perlin corner dots/smoothstep/lerp f32 (`noise/perlin.rs:104-128` via
`noise/mod.rs:106-143`). **f64 exists only on the host side of reduction**:
`PerlinNoise::coordinates` (wrap + table offsets + floor, `perlin.rs:36-44`),
sampler scale multiplications (`x as f64 * xz_scale`, `density/mod.rs:316-324`),
smeared fudge (`perlin.rs:331-338`), and `NormalNoise` octave frequencies.
Tier 0 kernels therefore need no device FP64 (host reduction, Phase 3);
the Tier 1 graph kernel performs neighbour reduction in-kernel in f64
(shifted noises are dynamic — shifts are themselves graph values), so
**Tier 1 requires FP64** while Tier 0 does not. Cert records both:
`fp64_required_tier01=false`, `fp64_required_graph=true`,
`tier01_eligible` from the single-precision config. Plan §5's blanket FP64
gate is accordingly scoped per tier (recorded deviation, D8; thresholds unchanged).

## 2. What was built

- Dump-driven compiler (`src/graph.rs`): parses the production graph dump
  (nodes, noise tables, splines, blended stacks, samples, volumes), classifies
  roots, emits one OpenCL C kernel per root segment. Front-end reuse is the
  dump encoding of the production `GraphNode` registry (node ids are
  topological); the narrower `DensityProgram` IR was not reused (it lacks
  most node kinds). Two small host accessors were added on the wip branch
  (`noise_definition`, spline `coordinate()`/`points()`, id `index()` —
  unprotected files, Phase 6 patch material).
- **Tier 1a** pointwise roots: whole-graph kernel with in-kernel f64 noise
  reduction (mirroring `coordinates()` incl. wrap/floor/smeared fudge with
  the frequency-scaled Y — a bug class invisible at freq=1 in Tier 0).
- **Tier 1b** segmented roots: `Interpolated` subtrees evaluated at their
  coarse lattice (production dispatch mirrored: aligned-strided → direct,
  step-1 → coarse+host fill mirror, other strides → dense+select);
  `WorldField` nodes read per-point host fields (production fallbacks for
  L2; Phase 6 declines blended chunks). Fill mirror ports production bulk
  arithmetic exactly (repeated-add Y, `density/interpolation.rs:71-128` read-only).
- **Bulk vs scalar semantics (key finding):** production bulk Perlin uses a
  different corner association — `(gx·dx + gz·dz) + gy·dy`
  (`noise/perlin.rs:198-199,232-234`) vs scalar triple-dot. Tier 1b kernels
  use the bulk association (`js_perlin_sample_bulk`); Tier 1a/climate use
  scalar association, matching their production call paths. Two further
  emitter bugs found+fixed by bisection: IntervalSelect first-match order,
  smeared fudge frequency input. Binary mul/div in-kernel are plain ops
  (= bulk semantics; scalar production shortcut only fires at left==0).

## 3. Numbers (MEASURED)

- Tier 1a supported roots: **0 mismatches / 36000** — 50 seeds × 9 positions ×
  supported roots × 2 devices × 2 modes (`data/phase04-graph-seeds50.json`);
  unsupported root-instances 500 (10 root kinds × 50 seeds, identical reasons).
- Tier 1b overworld `final_density` volumes: **0 / 98,304** per chunk ×
  4 chunks {(0,0),(1,0),(−3,2),(10,−7)} × 2 devices × 2 modes
  (`data/phase04-graph1b-seeds50.json`), incl. 768 lattice points/chunk.
- Regression after kernel changes: L0 probe chosen modes unchanged;
  L1 leaves rerun **0 / 20,971,520** (262,144-point dump × sections × devices
  × modes, this phase).
- Compile+eval elapsed (diagnostic, includes per-segment program builds):
  Tier 1b chunk ≈0.24–0.44 s AMD / ≈0.32 s PoCL warm (driver caches warm);
  production CPU final_density block ≈3.39 ms/chunk (Phase 0) for scale.
  Phase 5 adds program caching + profiling-event timing separation.

## 4. Coverage vs G2b text

- Node coverage: every kind reachable in vanilla presets is either emitted
  or explicitly declared unsupported with reasons (per-root lists in JSON):
  unsupported roots are `depth`/`exclusion` (WorldField — segmented-ok with
  host fields, declined when blended), `chunk_surface_level` + `surface_level`
  (Surface search node), `final_density` nether/end (BlendedNoise stacks now
  dumped+emitted; remaining blockers: WorldField/Interpolated→segmented,
  End: Slice+EndIslands), nether `temperature`/`vegetation` (legacy-nether
  noise tables unavailable — documented), End `erosion`/`final_density`
  (EndIslands simplex-backed node — explicit unsupported, Phase 9 candidate).
  Stage cost of still-unsupported roots (Phase 0 MEASURED shares): climate
  roots sit inside the 0.82 ms biome stage; `chunk_surface_level`/`surface_level`
  inside noise/surface stages (~3.4/4.0 ms) — Tier 1b final_density (the
  3.39 ms block) is covered; aquifer surface_level remains CPU.
- Seeds: Tier 1a 50 seeds × 9 positions; Tier 1b volumes at seed 0 × 4 chunks.
  The plan's "≥50 seeds × ≥100 chunk positions full lattice" is **not** fully
  met; L3 (Phase 6) supersedes with voxel identity over the harness suite.
  Recorded as coverage-bounded PASS (standing-order S1: no exactness failure;
  residual is breadth, closed further in Phase 6).

## 5. Deviations / not tested

- Simplex: not a density leaf; EndIslands node (simplex-backed, 25×25 scan)
  explicitly unsupported (see data above).
- `Round`/`Slice`/`DistanceToPoint`/`Log`/`Power`: none appear in villa
  presets (verified in dump); emitted as unsupported if encountered.
- WorldField values in L2 are production fallbacks (dump context); real
  blended chunks are Phase 6 decline territory.
- Timing separation (kernel vs transfer vs host) deferred to Phase 5 runtime
  (program cache + profiling events), per review note 2.

## 6. Next step

Phase 5 (runtime: dispatcher, batching, program cache, fault injection).
