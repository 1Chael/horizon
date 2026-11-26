#!/bin/sh
# Perlin density ladder R1-R6, hand-written SPIR-V through wgpu's SPIR-V
# passthrough. One command, one report: adapter, driver, the Vulkan float
# controls properties that decide whether the contract can be honoured, and
# the bit-mismatch count per rung for three module variants.
#
#   tools/perlin_spirv_probe.sh              # current $DISPLAY/$VK_ICD_FILENAMES
#   VK_ICD_FILENAMES=... tools/perlin_spirv_probe.sh
#
# Variants:
#   base              every float op decorated NoContraction
#   --float-controls  base + DenormPreserve + SignedZeroInfNanPreserve
#                     (SPV_KHR_float_controls2)
#   --allow-contraction  base with the NoContraction decorations removed
#                     (negative control: is the driver already exact?)
#
# Every rung must read 0/60,000 for the run to pass. Needs `spirv-as` and
# `vulkaninfo`; the probe itself needs `spirv-as` on PATH at runtime.
set -u

cd "$(dirname "$0")/.." || exit 1

echo "== commit =="
# The certificate is only valid for the exact commit that produced it. Paste
# this whole report (including the hash) back to mark the rung gate verified.
git rev-parse HEAD 2>/dev/null || echo "unknown (not a git checkout)"
git status --porcelain 2>/dev/null | grep -q . \
    && echo "WARNING: working tree is dirty; the hash above may not match the built probe"

echo
echo "== host =="
uname -srm

echo
echo "== adapter =="
if command -v vulkaninfo >/dev/null 2>&1; then
    vulkaninfo --summary 2>&1 | sed -n '/^Devices:/,$p' | grep -E \
        '^\s*(apiVersion|driverVersion|deviceType|deviceName|driverID|driverName|driverInfo|conformanceVersion)\s*='
else
    echo "vulkaninfo not found; adapter comes from the probe instead"
fi

echo
echo "== float controls =="
if command -v vulkaninfo >/dev/null 2>&1; then
    # First physical device only: the second block belongs to the next GPU.
    vulkaninfo --show-promoted-structs 2>/dev/null | awk '
        /VkPhysicalDeviceFloatControlsProperties:/ { inblock = 1; next }
        inblock && /^[A-Za-z_]+Features:|^VkPhysicalDevice.*Properties:/ { exit }
        inblock && /denormBehaviorIndependence|roundingModeIndependence|shader[A-Za-z0-9]*Float32/ {
            print
        }
    ' | sort -u
    vulkaninfo 2>/dev/null | grep -q 'VK_KHR_shader_float_controls2' \
        && echo "VK_KHR_shader_float_controls2 = present" \
        || echo "VK_KHR_shader_float_controls2 = absent"
else
    echo "unavailable (no vulkaninfo)"
fi

echo
echo "== subnormal policy =="
echo "compare (min/max, clamp, sign, blend endpoints): integer-key compare;"
echo "  immune to a driver's denormal flush by construction (float_key/zero_key)."
echo "arithmetic (lerp, spline, add/mul): driver-dependent; WGSL permits flushing"
echo "  denormal results. The base vs --float-controls tables and the WGSL"
echo "  subnormal checks below are the measurement, not a promise."

echo
echo "== build =="
cargo build -q --profile fast -p horizon-client-lib \
    --example perlin_spirv_probe \
    --example wgpu_compare_probe \
    --example density_program_probe || exit 1
probe=target/fast/examples/perlin_spirv_probe

status=0
for mode in base --float-controls --allow-contraction; do
    echo
    echo "== $mode =="
    if [ "$mode" = base ]; then
        "$probe"
    else
        "$probe" "$mode"
    fi
    rc=$?
    if [ $rc -ne 0 ]; then
        echo "FAILED ($rc)"
        status=$rc
    fi
done

echo
echo "== compare subnormal check (WGSL, informational) =="
# The compare nodes are only in the WGSL emitter, not in the SPIR-V ladder.
# This is where the report records the observed compare-node flush. It does not
# feed the SPIR-V certificate's exit status.
if [ -x target/fast/examples/wgpu_compare_probe ]; then
    target/fast/examples/wgpu_compare_probe 2>&1 | grep -E \
        '^(sign|clamp_m1|clamp_0|half|quarter|squeeze|blend|summary):|^blend endpoint decision:' \
        || echo "probe produced no recognisable summary"
else
    echo "wgpu_compare_probe not built; run:"
    echo "  cargo build --profile fast -p horizon-client-lib --example wgpu_compare_probe"
fi

echo
echo "== arithmetic subnormal check (WGSL, informational) =="
# The normal R1-R6 ladder and the subnormal section of density_program_probe.
# On a driver that contracts by default (RADV) the normal rows diverge for the
# Phase 50 reason; that is not the SPIR-V ladder and does not set the status.
if [ -x target/fast/examples/density_program_probe ]; then
    target/fast/examples/density_program_probe 2>&1 | grep -E \
        'subnormal|^R[1-6] ' \
        || echo "probe produced no recognisable summary"
else
    echo "density_program_probe not built; run:"
    echo "  cargo build --profile fast -p horizon-client-lib --example density_program_probe"
fi

echo
if [ $status -eq 0 ]; then
    echo "RESULT: all three variants bit-exact on every rung"
else
    echo "RESULT: at least one variant diverged (see tables above)"
fi
echo
echo "STATUS: PENDING-HW until this report (at the commit hash above) is pasted"
echo "back for the record. A software-backend pass does not certify a hardware"
echo "adapter; run on the target GPU and keep the per-rung counts and the"
echo "compare/arithmetic subnormal checks."
exit $status
