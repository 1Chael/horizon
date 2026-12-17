#!/bin/sh
# Draft CI lane (not pushed): L0 probe + L1 leaves subsets on PoCL (no GPU).
# Run from the worldgen-ocl workspace root.
set -eu
cargo test --release -p worldgen-ocl --lib --tests
cargo run --release -q -p ocl-cert -- --probe-fresh
cargo run --release -q -p ocl-cert -- --leaves ../docs/opencl-worldgen/data/leaf-dump.txt
cargo run --release -q -p ocl-cert -- --graph ../docs/opencl-worldgen/data/graph-dump-seeds50.txt
cargo run --release -q -p ocl-cert -- --graph1b ../docs/opencl-worldgen/data/graph-dump-seed0.txt
