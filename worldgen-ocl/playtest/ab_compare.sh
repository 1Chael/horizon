#!/bin/bash
# Phase 12a automated A/B compare: generate the same fixed area with the
# CPU path and with the OpenCL path (same binary, env-switched), in two
# throwaway output directories, then compare chunk dumps file by file.
# Proto-chunk dumps contain no timestamps or inhabited-time fields, so a
# plain byte comparison is the exactness check. Any difference is a
# stop-and-report event (include seed + coordinates).
#
# Usage: ab_compare.sh <client-resources-dir> [seed] [grid-side]
# Env overrides: WORK (scratch tree), WGOCL_SHADOW=1 adds dual-compute
# comparison inside the GPU run (slower).
set -euo pipefail

KIT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
WORK=${WORK:-$KIT/work/horizon-wt}
RES=${1:?usage: ab_compare.sh <client-resources-dir> [seed] [grid-side]}
SEED=${2:-0}
GRID=${3:-5}
BIN=$WORK/target/release/examples/gen_area
OUT=$KIT/ab-out

if [ ! -x "$BIN" ]; then
  echo "gen_area binary not found at $BIN — run playtest.sh first" >&2
  exit 2
fi

rm -rf "$OUT/cpu" "$OUT/gpu"
mkdir -p "$OUT/cpu" "$OUT/gpu"

echo "== CPU run (WGOCL_ENABLED=0)"
WGOCL_ENABLED=0 "$BIN" "$RES" "$SEED" "$OUT/cpu" "$GRID" > "$OUT/cpu.log" 2>&1
cat "$OUT/cpu.log"

echo "== GPU run (WGOCL_ENABLED=1)"
# Without the protected per-pipeline edit, gen_area must register the
# global provider itself (playtest.sh writes .wgo-protected when the
# edit is applied; then per-pipeline providers take over).
GEN_GLOBAL_ENV=""
if [ ! -f "$WORK/.wgo-protected" ]; then
  GEN_GLOBAL_ENV="WGOCL_GEN_GLOBAL=1"
fi
env WGOCL_ENABLED=1 $GEN_GLOBAL_ENV "$BIN" "$RES" "$SEED" "$OUT/gpu" "$GRID" > "$OUT/gpu.log" 2>&1
cat "$OUT/gpu.log"

identical=0
different=0
for f in "$OUT"/cpu/*.txt; do
  name=$(basename "$f")
  if cmp -s "$f" "$OUT/gpu/$name"; then
    identical=$((identical + 1))
  else
    different=$((different + 1))
    echo "DIFFERENT: $name"
  fi
done

echo "A/B result: identical=$identical different=$different (seed=$SEED grid=${GRID}x${GRID})"
if [ "$different" -ne 0 ]; then
  echo "MISMATCH FOUND — stop and report seed=$SEED with the DIFFERENT chunk coordinates above." >&2
  exit 1
fi
echo "A/B PASS: all compared chunks byte-identical."
