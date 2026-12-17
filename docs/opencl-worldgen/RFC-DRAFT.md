# idea(worldgen): optional OpenCL density provider (exact-or-off, off by default)

I am the author of this work, built with AI assistance. I'd like to know if you want it before I open any PR.

## Proposal
An optional OpenCL tier for worldgen density. It must match CPU output exactly or it turns itself off. It would be compiled out by default, and the setting would also be off by default. The kernel crate is MIT.

## It is not faster on my hardware
On a Ryzen 5 6600H with a Radeon 660M, end-to-end throughput with the GPU lane was 0.88–0.91x of CPU-only (257x257, CPU caps 3.3 and 4.5 GHz). In two pairs of 90 s client flights, average frame time in `auto` was about 3–4% higher than off. No speed benefit is claimed.

## Exactness so far (older base `cbb08efd3ef`)
- Leaf kernels: 0 mismatches over 1,048,576 values x 5 kinds x 2 devices x 2 modes.
- Overworld and nether: 0 mismatches over 50 seeds x 123 chunks each.

On current main only a small shadow check has run (27 chunks, 0 mismatches). The full parity suite has not been run with the lane, and I don't count the partial harness run as GPU evidence.

Tested only on that AMD GPU and on PoCL (CPU OpenCL). NVIDIA, Intel and other AMD GPUs are untested.

## State of the code
The patch series was written against the older base. The core part is re-applied on current main; the client and server parts still need re-homing. The feature flag is not upstream.

## Provenance
C2ME has an OpenCL module under All Rights Reserved terms. I showed its console output to an AI planning assistant and asked for a clean-room analysis. That assistant then wrote guidance for the implementing agent about splitting density functions at interpolation boundaries, based on vanilla density-function behaviour. The console output was not given to the implementing agent. I have read a little of that mod's source. I did not describe how it works to either AI. The implementing agent never opened or read that mod's source.

## Questions
1. Is an optional, off-by-default OpenCL tier something you would accept?
2. If yes, would you prefer small PRs behind a Cargo feature, or an external crate plus a patch series?
3. Is the provenance above acceptable to you?
