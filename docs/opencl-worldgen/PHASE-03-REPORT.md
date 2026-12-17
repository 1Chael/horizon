# Phase 3 report — Tier 0 noise leaves (L1)

Result line: `Phase 3: GATE G2a PASS`

## 1. What was done

- `kernels/leaves.cl`: `perlin_stack` kernel mirroring production
  `PerlinNoise::sample` op-for-op in f32 (gradient selection chain, corner
  dots left-associative, smoothstep form, lerp3 nesting), octave loop with
  f32 accumulation in layer order. Flat-buffer layouts (no vector alignment).
- `src/leaves.rs`: host f64 reduction mirroring production `coordinates()`
  (wrap, table offsets, `floor_i32`, per-layer frequency applied *after*
  sampler scaling, smeared `compute_fudge_y`), Rust reference evaluator.
- Oracle: production dump tool (`opencl_leaf_dump` example in the Horizon
  checkout, untracked/local) sampling the real production samplers over a
  1,048,576-point domain (random band, ±2^24/2^25 wrap edges, negatives,
  zero, Y extremes) — `data/leaf-dump.txt` (+`.blended`).
  Manual replication of `create_blended_fbm` stacks verified bit-equal to
  production stacks in the tool (`MANUAL_MATCH`).
- `ocl-cert --leaves <dump>`: per section × device × ladder mode mismatch
  counts + timings; Rust-reference mismatch count per section (validates
  reduction independently of any device).

Leaf kinds: `perlin_single`, `perlin_single_scaled` (xz/y = 0.25),
`perlin_stack4`, `smeared_single`, `old_blended` (min/main/max smeared
stacks at vanilla-style scales 684.412·(1, 1, 1/80, 1/160), production
clamp+lerp compose on host). Simplex is not a density leaf in production
(only biome-temperature use) — deferred with Phase 9 climate work.

## 2. Numbers (MEASURED, `data/phase03-leaves.json`)

**0 mismatches / 1,048,576 values** for every leaf kind × {AMD APP gfx1030,
PoCL CPU} × {default+fp32crdsq, opt-disable+fp32crdsq}; Rust reference also
0 everywhere vs the production oracle. Cross-device outputs therefore
bit-identical (both equal the oracle). Diagnostics (includes host reduction,
buffer upload per 64k batch, and per-call program build — **not** the Phase 7
decision numbers): single octave ≈0.68–0.79 s/1M evals both devices;
4-octave stack ≈2.1–2.3 s/1M; old_blended (16+16+8 smeared octaves, 3 launches)
≈20–22 s/1M points. Opt-disable vs default within noise at this scale.

## 3. Deviations / not tested

- old_blended compose (clamp+lerp) runs on host in this phase; Phase 4 graph
  compilation subsumes it. Kernel-only leaf throughput not isolated.
- Noisy-domain beyond listed categories; production *bulk* volume paths
  (add_to_volume lane layouts) not used as oracle — scalar `get3`/
  `sample_value` paths are (per-point accumulation order is identical, §Phase 0).
- Seeded production noise tables for real vanilla settings come in Phase 4
  via the graph front-end; here tables are dump-supplied production tables.

## 4. Next step

Phase 4 (Tier 1 graph compiler, L2). Front-end reuse: `DensityProgram`
lowering in `density_spirv_emitter_probe` (graph walk + node typing).
Unsupported-by-design nodes carried from Phase 0 matrix: `Log`, `Power`,
`WorldField` (unless uploaded as input field), `Interpolated` (Tier 1b).
