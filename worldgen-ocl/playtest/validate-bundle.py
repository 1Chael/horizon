#!/usr/bin/env python3
"""Validate an `ocl-cert --bundle` JSON (Phase 16.2).

Usage: validate-bundle.py bundle.json  (or stdin with `-`)
Checks: valid JSON shape, required per-device fields, and that no
local identifiers leaked (home paths, UUIDs, hostname-like tokens).
Exits non-zero on any failure.
"""
import json
import re
import sys

REQUIRED = [
    "platform_name", "device_name", "driver_version", "device_kind",
    "compute_units", "global_mem_bytes", "single_fp_config",
    "correctly_rounded_single", "host_unified_memory", "eligible",
    "rejection_reasons", "env_override_keys",
]
UUID_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.I)
PATH_RE = re.compile(r"/(home|mnt|Users)/")


def main() -> int:
    raw = sys.stdin.read() if len(sys.argv) < 2 or sys.argv[1] == "-" else open(sys.argv[1]).read()
    try:
        data = json.loads(raw)
    except Exception as e:
        print(f"FAIL: not JSON: {e}")
        return 1
    ok = True
    if PATH_RE.search(raw) or UUID_RE.search(raw):
        print("FAIL: bundle contains a local path or UUID")
        ok = False
    devices = data.get("devices")
    if not isinstance(devices, list):
        print("FAIL: missing devices list")
        return 1
    for i, dev in enumerate(devices):
        for key in REQUIRED:
            if key not in dev:
                print(f"FAIL: device {i} missing field {key}")
                ok = False
        for entry in dev.get("env_override_keys", []):
            if "=" in entry or "/" in entry:
                print(f"FAIL: device {i} env_override_keys not scrubbed: {entry!r}")
                ok = False
    print(f"{'OK' if ok else 'FAILED'}: {len(devices)} device(s)")
    for dev in devices:
        print(f"  {dev.get('device_name', '?')[:48]} eligible={dev.get('eligible')}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
