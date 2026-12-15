# GPU density exact tier — close-out (OUTCOME B)

**Status: documented negative with method. NOTHING enables GPU worldgen.
Production stays CPU exact.** Parent `7bcb744cb7`. Append-only log
`docs/gpu-noise-parity-progress.md`; Phases 1–74. No `git push`; no PR/issue
comment; outward only `docs/review-drafts/`; no `.local`; no protected; no new
IR; no WGSL; no new GPU code (Phase 74+).

## Outcome

**OUTCOME B.** Correctness is complete for tested rungs/adapters/inputs;
**economics NOT justified.** `G69` NOT met; `G32` historically failed. No
GPU tier enabled; no rungs 2–7 added; no `old_blended` lowered (Phase 70
skipped); no hybrid GPU run (Phase 71 skipped).

## Working method (what actually works)

- **exact-or-off.** production worldgen **non-FMA** `sample_volume`/scalar.
- **SPIR-V passthrough**, not WGSL. `DensityProgram::spirv` emitter output;
  `spirv-as --target-env vulkan1.3`; `spirv-val`; wgpu Vulkan
  `create_shader_module_passthrough`; `PASSTHROUGH_SHADERS`; `LocalSize 64
  1 1`; no naga; no fast-math. **(not `perlin_ladder.spvasm` hand-written;
  not `DensityProgram::evaluate` mirror.)**
- **`NoContraction` on every `OpFAdd/FSub/FMul/FDiv`; NO FMA.** negative
  control `--allow-contraction` diverges. 
- **`SPV_KHR_float_controls2` `DenormPreserve` 32 + `SignedZeroInfNanPreserve`
  32** where adapter `VK_KHR_shader_float_controls2`; **subnormal edge rows**;
  `float_key`/`zero_key` integer compare. 
- **production `DensitySampler` oracle** (and **Java 26.0.2** `Math.*`/vanilla
  26.3 `DensityFunctions`/`BinaryFunction` bytecode + called class). production
  scalar **AND** bulk. **not mirror.** 
- **CPU-precomputed per-point reduced coordinate (f64 CPU→narrowed f32
  `PerlinSample`; shifted reconstruction; Phase 65)** == production; CPU `wq`/
  `wrap`/table offset/floor. **NOT `DensityProgram::Offset`.** 
- **CPU reduction + upload; GPU perlin/old_blended…; readback; CPU rest.** 
- `minecraft:min`/`max` Java-exact scalar+bulk; production `BinaryOp::Multiply`/
  `Divide if left==0→+0` scalar short-circuit == vanilla `MulSampler`/
  `DivSampler.sampleValue`; bulk no short-circuit; **Phase-72 patch WITHDRAWN
  (Phase 74).** `minecraft:div x,c→x*(1/c)`. 

## Economics

- **`1.03x` measured** (Phase 32 `G32`, saved hybrid `docs/gpu-noise-parity/`,
  `1.03x` vs `1.08x` bar). **INFERRED historical.**
- **`<= 1.12x` modelled upper bound** (Phase 69; `S=total/(total-off+overhead)`;
  case (a) ~1.05; case (b) ~1.10–1.12 at 4w; **not robustly `>=1.10x` after
  overhead; `G69 NOT met`.**). 
- **`table build 0.014 ms/chunk`, `34,300 B/chunk`, `0.033 MiB`** measured;
  upload/dispatch/readback/sync **not measured**; reduction/interpolation
  CPU. 
- Phase 45 ceiling `noise free 1.30–1.52x`, `density-leaf-free 1.40x`;
  `old_blended` not on tier. 
- **`cargo test -p horizon-core -p horizon-world` + warning-free; not
  throughput.** 

## Reopen conditions

Reopen ONLY if (all): measured end-to-end `chunkgen_bench` `>=1.08x` at
4 workers, `0` voxel flips full height seed 0 (G71 form) **OR** `G69`
modelled+measured `>=1.10x` 4w case(a)/(b) after `table build + upload +
dispatch + readback + sync`; `old_blended_noise` + `minecraft:noise`
`NoiseKind` + shifted `NoiseKind` exact-SPIRV lowered (Phase 70) on **every
visible adapter** 0/60,000; `DenormPreserve`+`SignedZeroInfNanPreserve`;
`NoContraction`; no FMA; production oracle; **and** no production regression;
clean-tree hardware cert (`PENDING-HW`). NOT reopened by WGSL (frozen), new
IR (none), rungs 2–7, `Sqrt`/`Log`/`Power`, `DensityProgram::Offset`,
`minecraft:div` fold vs `ConstDivSampler`, `BlendDensity`/`beardifier`, other
drivers without evidence. **Phase-72 patch WITHDRAWN.** 

## Artifact index (paths)

**log:** `docs/gpu-noise-parity-progress.md`, `docs/gpu-noise-parity.md`,
this `docs/gpu-density-closeout.md`, `docs/gpu-noise-parity/`. 
**examples:** `crates/horizon-world/examples/density_subnormal_census.rs`(63),
`crates/horizon-world/examples/density_shifted_leaf_probe.rs`(65),
`crates/horizon-world/examples/chunkgen_baseline.rs`(68),
`crates/horizon-world/examples/hybrid_leaf_probe.rs`,`chunkgen_bench.rs`,
`crates/horizon-client/examples/density_spirv_emitter_probe.rs`(64),
`crates/horizon-client/examples/perlin_spirv_probe.rs`,`gpu_leaves_*.rs`,
`crates/horizon-core/examples/density_compare_audit.rs`,`density_minmax_
audit.rs`,`density_offset_audit.rs`,`density_oracle_audit.rs`,`density_
program_probe`. 
**scripts:** `tools/density_spirv_emitter_probe.sh`,`tools/perlin_spirv_
probe.sh`,`tools/chunkgen_baseline.sh`. 
**saved prototype:** `docs/gpu-noise-parity/001-hybrid-density-modify.patch`,
`002-hybrid-density-new.patch`,`README.md`. 
**drafts (NOT applied):** `docs/review-drafts/phase66/minmax-java-exact-
resliced.patch`+`PR.md`, `docs/review-drafts/phase72/WITHDRAWN.md`(+withdrawn
patch), `docs/review-drafts/phase72/`, `docs/review-drafts/phase63/`,
`docs/review-drafts/minmax-pr/`, `docs/review-drafts/pr-split/`,
`docs/review-drafts/gpu-density-fma-claim-corrections.md`. 
**Phase-72 patch:** WITHDRAWN (Phase 74). 

## VERIFIED / INFERRED / OPEN legend

Every number in `docs/gpu-noise-parity-progress.md` tagged adapter/backend/
driver/commit/tree-state/oracle(mirror|production|Java-26|vanilla-26.3)/
threads/profile. `VERIFIED` measured/inspected; `INFERRED` modelled/historical
/from-code; `OPEN` unproven. Sandbox: no `/dev/dri`; no `.local/minecraft/
26.3`; NTFS3 symlink; Rust 1.97.1<CI1.100; `manual_range_contains`; vanilla
26.3 jar `<local-path>/server-26.3.jar`. `DensityFunctions$Ap2` not in 26.3
(`BinaryFunction$*`). 

**Nothing here enables GPU worldgen. No claim beyond tested rungs, driver,
inputs, commit, tree, oracle, workers, profile.**
