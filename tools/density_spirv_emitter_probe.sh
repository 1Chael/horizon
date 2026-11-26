#!/bin/sh
# Phase 64: execute DensityProgram::spirv (emitter output SPIR-V, NOT the
# hand-written examples/spv/perlin_ladder.spvasm) on a Vulkan adapter through
# wgpu SPIRV_SHADER_PASSTHROUGH and compare bit-for-bit to the PRODUCTION
# horizon_core::density samplers. One command, one report.
#
#   tools/density_spirv_emitter_probe.sh
#   WGPU_BACKEND=vulkan VK_ICD_FILENAMES=... tools/density_spirv_emitter_probe.sh
#
# Two passes: base (NoContraction only) and --float-controls
# (SPV_KHR_float_controls2 DenormPreserve + SignedZeroInfNanPreserve 32).
# Subnormal-heavy edge rows are included; under base RADV flushes subnormals.
# NaN-payload-only differences (both-NaN) are reported separately, not as
# failures; production-scalar-vs-bulk short-circuits are reported separately.
#
# Needs `spirv-as` + `spirv-val` (spirv-tools) on PATH, `cargo`, a Vulkan ICD.
# Exit status is the --float-controls pass's non-NaN bulk-mismatch status.
set -u

cd "$(dirname "$0")/.." || exit 1

echo "== commit =="
git rev-parse HEAD 2>/dev/null || echo "unknown (not a git checkout)"
if git status --porcelain 2>/dev/null | grep -q .; then
    echo "WARNING: working tree is dirty; the hash above may not match the built probe (PENDING-HW for a clean paste)"
else
    echo "clean tree"
fi

echo
echo "== host =="
uname -srm

echo
echo "== adapter =="
if command -v vulkaninfo >/dev/null 2>&1; then
    vulkaninfo --summary 2>&1 | sed -n '/^Devices:/,$p' | grep -E \
        '^\s*(apiVersion|driverVersion|deviceType|deviceName|driverID|driverName|driverInfo|conformanceVersion)\s*=' || true
    vulkaninfo 2>/dev/null | grep -q 'VK_KHR_shader_float_controls2' \
        && echo "VK_KHR_shader_float_controls2 = present" \
        || echo "VK_KHR_shader_float_controls2 = absent (float-controls pass may fail)"
else
    echo "vulkaninfo not found; adapter comes from the probe"
fi

echo
echo "== spirv-tools =="
command -v spirv-as || echo "spirv-as MISSING"
command -v spirv-val || echo "spirv-val MISSING"

echo
echo "== build =="
cargo build --profile fast -p horizon-client-lib --example density_spirv_emitter_probe || exit 1

BIN=target/fast/examples/density_spirv_emitter_probe
export WGPU_BACKEND=vulkan

echo
echo "== base (NoContraction only) =="
"$BIN"
base_status=$?

echo
echo "== float-controls (DenormPreserve + SignedZeroInfNanPreserve) =="
"$BIN" --float-controls
fc_status=$?

echo
echo "RESULT base_status=$base_status float_controls_status=$fc_status (certificate = float-controls; PENDING-HW until pasted from a clean tree at a named commit)"
exit "$fc_status"
