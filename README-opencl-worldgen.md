# opencl-worldgen branch README

This branch (`opencl-worldgen/base-cbb08efd`) contains the OpenCL density
provider work on top of Horizon base `cbb08efd3ef`.

## What is here

- The OpenCL density provider patch series applied to the tree
  (`worldgen-ocl` crate inside this branch at `worldgen-ocl/`, with a
  relative path dependency).
- The standalone crate: kernels, tests, `ocl-cert` tooling, playtest
  scripts and patches for reference.
- `docs/opencl-worldgen/`: phase reports, STATUS, PROVENANCE, the RFC
  text and the preserved evidence logs.
- `docs/gpu-worldgen/`: the user-facing docs (README, JOURNEY,
  CLEAN-ROOM, COMPATIBILITY, BENCHMARKS, DEBUGGING, SHIPPING).

## What is incomplete

- The per-pipeline injection edit in `crates/horizon-world/src/worldgen/generator.rs`
  is **not applied** here: that file is parity-critical and stays
  unmodified on this branch. Without it the provider is not wired into
  the generator, so the lane serves nothing.
- The Advanced Settings button (device picker, cache actions) is not
  implemented; only the startup setting key, CLI flag and
  `server.properties` value exist.
- The full parity-harness suite has not been run with the lane active.
- Measured performance is **slower than CPU** on the only device tested
  (AMD gfx1030 iGPU): 0.88-0.91x at both clock caps. The default is off.
- The feature is experimental and gated `opencl-worldgen` (off by
  default).

## How to apply the protected patch

From the root of this branch:

```sh
git apply docs/opencl-worldgen/proposed-protected-edits/generator.rs.patch
```

## Build

```sh
cargo check -p horizon-world
cargo check -p horizon-world --features opencl-worldgen
cargo check -p horizon-client --features horizon-world/opencl-worldgen
```

The feature-off build has no `worldgen-ocl` dependency at all
(`cargo tree` shows zero entries) and no OpenCL surface.
