#!/bin/sh
# Phase 68: one script, one machine state. Baseline economics for the exact
# density tier. seed 0 and 1234; 1 and 4 workers; RELEASE profile.
# Reports final_density.sample_volume ms/chunk split + reduced-coordinate
# table build cost and byte size + chunkgen proto throughput. Nothing enabled.
set -u
cd "$(dirname "$0")/.." || exit 1

echo "== commit =="; git rev-parse HEAD 2>/dev/null || echo unknown
git status --porcelain 2>/dev/null | grep -q . && echo "WARNING: dirty tree" || echo "clean tree"
echo "== host =="; uname -srm; nproc 2>/dev/null || true
echo "== rust =="; rustc -V; cargo -V

RES=.local/horizon-client/26.3
WG=$RES/worldgen
PROFILE=release
OUT=${TMPDIR:-/tmp/opencode}/chunkgen-baseline; mkdir -p "$OUT"

echo "== build (release) =="
cargo build --profile "$PROFILE" -p horizon-world --example chunkgen_baseline --example hybrid_leaf_probe || exit 1
cargo build --profile "$PROFILE" -p horizon-world --example chunkgen_bench || exit 1

BIN=target/$PROFILE/examples
for SEED in 0 1234; do
  echo
  echo "== seed $SEED : chunkgen_baseline =="
  "$BIN/chunkgen_baseline" "$WG" --seed "$SEED" --chunks 64 2>/dev/null | grep -E 'PHASE68|settings|reduced-coordinate|CPU build'
  echo "== seed $SEED : hybrid_leaf_probe (old_blended + leaves + ablation + interp) =="
  "$BIN/hybrid_leaf_probe" "$WG" --seed "$SEED" --chunks 64 2>/dev/null | grep -E 'chunk final_density|old_blended|separable|unique noise'
  for T in 1 4; do
    echo "== seed $SEED : chunkgen_bench workers=$T =="
    "$BIN/chunkgen_bench" "$RES" --seed "$SEED" --size 16 --threads "$T" --no-map 2>/dev/null \
      | grep -E 'chunks/s|per chunk|cpu time' | head -4
  done
done
