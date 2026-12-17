#!/bin/bash
# Phase 12b: /pregen A/B benchmark — same seed/center/radius, throwaway
# dedicated-server worlds, CPU mode vs OpenCL mode, then region-data
# comparison. Requires the playtest build (playtest.sh) with patch 0004
# (enables /pregen + /ocl via WGOCL_PREGEN=1) and — for the GPU mode to
# serve in a dedicated server — the protected per-pipeline edit
# (playtest.sh --protected) or WGOCL_GEN_GLOBAL-style global
# registration is NOT used here; dedicated servers rely on the
# per-pipeline path, so build with --protected for a meaningful GPU run.
#
# Usage: pregen_ab.sh <client-resources-dir> [radius-blocks] [port]
#   radius-blocks default 128 (8 chunks -> 289 chunks); 256 -> 1089.
# Env: WORK (scratch tree), WGOCL_PREGEN_PORT override below.
set -euo pipefail

KIT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
WORK=${WORK:-$KIT/work/horizon-wt}
RES=${1:?usage: pregen_ab.sh <client-resources-dir> [radius-blocks] [port]}
RADIUS=${2:-128}
PORT=${3:-25599}
BIN=$WORK/target/release/horizon-client
OUT=$KIT/pregen-out

if [ ! -x "$BIN" ]; then
  echo "client binary not found at $BIN — run playtest.sh first" >&2
  exit 2
fi

run_mode() {
  local mode=$1 home=$2
  rm -rf "$home"
  mkdir -p "$home"
  printf 'eula=true\n' > "$home/eula.txt"
  cat > "$home/server.properties" <<'PROPS'
level-name=world
level-seed=0
online-mode=false
gamemode=creative
difficulty=peaceful
spawn-protection=0
view-distance=4
simulation-distance=4
PROPS
  local enabled=0
  [ "$mode" = gpu ] && enabled=1
  echo "== pregen $mode (radius $RADIUS blocks, port $PORT)"
  (
    cd "$home"
    # Feed the console: start pregen once the server is up, then stop
    # after the Done line appears in the log.
    ( sleep 25; echo "pregen start $RADIUS" ) |
      WGOCL_ENABLED=$enabled WGOCL_PREGEN=1 WGOCL_LOG_DIR="$home/wgo-logs" \
      timeout 1200 "$BIN" --resources "$RES" --dedicated --nogui --port "$PORT" \
        > run.log 2>&1 &
    pid=$!
    for _ in $(seq 1 240); do
      if grep -q "Done\. Pregenerating" run.log 2>/dev/null; then
        break
      fi
      sleep 5
      if ! kill -0 $pid 2>/dev/null; then
        break
      fi
    done
    grep -E "Pregenerating|Done\.|pregen log" run.log | tail -4 || true
    # Graceful stop via a second stdin is not available post-hoc; the
    # timeout wrapper configured the run length below. Kill cleanly:
    kill $pid 2>/dev/null || true
    wait $pid 2>/dev/null || true
  )
}

run_mode cpu "$OUT/cpu"
run_mode gpu "$OUT/gpu"

echo "== region compare (volatile fields filtered)"
python3 "$KIT/pregen_compare.py" "$OUT/cpu" "$OUT/gpu" "$WORK"

echo "== pregen logs (JSON summaries)"
for mode in cpu gpu; do
  f=$(ls "$OUT/$mode"/wgo-logs/*.json 2>/dev/null | head -1)
  if [ -n "$f" ]; then
    python3 -c "
import json,sys
d=json.load(open(sys.argv[1]))
print(sys.argv[2], 'chunks_s=%.1f'%d['chunks_s'], 'final %d/%d'%(d['gpu_final_served'],d['gpu_final_calls']), 'fault', d['gpu_fault_disabled'])
" "$f" "$mode"
  fi
done
