#!/bin/bash
# Phase 12a play-test kit builder.
#
# Creates a scratch worktree of the pinned Horizon commit, applies the
# OpenCL patches (0001 core hook, 0002 adapter, 0003 entry hook; the
# protected generator.rs edit only with --protected), builds the client
# and the A/B area generator in release, and prints exact run commands.
# The main Horizon checkout is never modified (worktree add is read-only
# for it; all edits/builds happen in the scratch tree).
#
# Usage: playtest.sh [--protected] [--clean]
#   --protected  also apply proposed-protected-edits/generator.rs.patch
#                (per-pipeline provider injection; off by default)
#   --clean      remove the scratch worktree first, then rebuild fresh
#
# Env overrides: HORIZON_REPO (default below), WORK (scratch tree path).
set -euo pipefail

KIT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SUNRISE=$(cd "$KIT/../.." && pwd)
HORIZON=${HORIZON_REPO:-$HOME_USER/Projects/horizon-fork/horizon}
PIN=cbb08efd3ef
WORK=${WORK:-$KIT/work/horizon-wt}
PATCHES=$SUNRISE/worldgen-ocl/patches/horizon
PROTECTED=$SUNRISE/docs/opencl-worldgen/proposed-protected-edits/generator.rs.patch

PROTECTED_FLAG=0
for arg in "$@"; do
  case "$arg" in
    --protected) PROTECTED_FLAG=1 ;;
    --clean)
      if [ -d "$WORK" ]; then
        git -C "$HORIZON" worktree remove --force "$WORK"
        echo "removed old scratch worktree"
      fi
      ;;
    *) echo "unknown argument: $arg" >&2; exit 2 ;;
  esac
done

if [ ! -d "$WORK" ]; then
  git -C "$HORIZON" worktree add --detach "$WORK" "$PIN"
fi

apply_patch() {
  local patch=$1
  if git -C "$WORK" apply --check "$patch" 2>/dev/null; then
    git -C "$WORK" apply "$patch"
    echo "applied: $(basename "$patch")"
  else
    echo "skip (already applied or superseded): $(basename "$patch")"
  fi
}

apply_patch "$PATCHES/0001-core-provider-hook.patch"
apply_patch "$PATCHES/0002-world-adapter.patch"
apply_patch "$PATCHES/0003-entry-hook.patch"
if [ "$PROTECTED_FLAG" = 1 ]; then
  apply_patch "$PROTECTED"
  touch "$WORK/.wgo-protected"
  echo "protected generator.rs edit applied (per-pipeline injection on)"
else
  rm -f "$WORK/.wgo-protected"
  echo "protected generator.rs edit NOT applied (single global provider seed per process)"
fi

# Local scratch wiring: absolute path to this worldgen-ocl checkout.
sed -i "s|path = \"../../worldgen-ocl/crates/worldgen-ocl\"|path = \"$SUNRISE/worldgen-ocl/crates/worldgen-ocl\"|" \
  "$WORK/crates/horizon-world/Cargo.toml"

# A/B area generator example used by ab_compare.sh.
cp "$KIT/gen_area.rs" "$WORK/crates/horizon-world/examples/gen_area.rs"

# Prepared client resources for running gen_area / the client area checks.
if [ ! -d "$WORK/.local/horizon-client" ] && [ -d "$HORIZON/.local/horizon-client" ]; then
  mkdir -p "$WORK/.local"
  cp -al "$HORIZON/.local/horizon-client" "$WORK/.local/horizon-client" 2>/dev/null \
    || cp -r "$HORIZON/.local/horizon-client" "$WORK/.local/horizon-client"
  echo "linked prepared resources into scratch .local"
fi

echo "building client + gen_area (release) — this can take a while…"
cargo build --release --manifest-path "$WORK/Cargo.toml" \
  -p horizon-client -p horizon-world --example gen_area

cat <<EOF

Build done. Scratch tree: $WORK
Client binary:         $WORK/target/release/horizon-client
A/B generator binary:  $WORK/target/release/examples/gen_area

Run commands (use a throwaway world; pick your usual launch flags):

  # CPU baseline (identical binary, GPU tier off):
  WGOCL_ENABLED=0 $WORK/target/release/horizon-client

  # OpenCL worldgen (experimental; slower than CPU on the test machine):
  WGOCL_ENABLED=1 $WORK/target/release/horizon-client

  # OpenCL with shadow dual-compute compare (slower still; in release a
  # mismatch falls back to the CPU result and is counted, not fatal):
  WGOCL_ENABLED=1 WGOCL_SHADOW=1 $WORK/target/release/horizon-client

Automated A/B compare (fixed seed/area, CPU vs GPU, chunk-for-chunk):
  $KIT/ab_compare.sh <client-resources-dir> <seed> <grid-side>
EOF
