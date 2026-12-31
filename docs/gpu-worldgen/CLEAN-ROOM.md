# Provenance and licensing

## Sources

The provider and kernels were developed from this project's density graph,
world generation code, its own parity tools, and the public Khronos OpenCL
specification. Vanilla behaviour was checked with Horizon's existing reference
tools. No third-party mod source, bytecode, kernels, or dumps were used to
implement this change.

During planning, the author disclosed that they had run a third-party OpenCL
worldgen mod and shared its console output with a planning assistant. The
implementing agent did not receive that output and did not inspect the mod's
source or binaries. This disclosure is included so reviewers can assess the
provenance directly.

## Licenses

The standalone `worldgen-ocl` workspace member and its kernels are licensed
under MIT; the license is retained at [`worldgen-ocl/LICENSE`](../../worldgen-ocl/LICENSE).
The Horizon-side provider contract and adapter remain under Horizon's
repository license. Direct crate dependencies are listed in the standalone
Cargo manifests.

No Minecraft jars, assets, generated game files, or third-party mod files are
included.
