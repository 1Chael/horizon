#!/usr/bin/env python3
"""Compare two pregenerated worlds' region data (Phase 12b).

Usage: pregen_compare.py <cpu-home> <gpu-home> [worktree-root]

Dumps every region file in both worlds with tools/anvil_dump.py,
filters volatile fields (timestamps, inhabitant time, entity UUIDs),
and reports IDENTICAL/DIFFERENT per region file. The horizon
worktree root (for tools/anvil_dump.py) is taken from the third
argument, else the WORK env var, else ../../horizon-wt relative to
this script's kit layout (playtest/work/horizon-wt).
"""

import os
import pathlib
import subprocess
import sys

VOLATILE = [
    "LastUpdate",
    "InhabitedTime",
    "UUID",
    "GameTime",
    "DayTime",
    '"Time"',
    "LastUpdateTime",
]


def dump(path, root):
    out = subprocess.run(
        [sys.executable, "tools/anvil_dump.py", str(path)],
        cwd=root,
        capture_output=True,
        text=True,
    )
    if out.returncode != 0:
        return f"<dump failed rc={out.returncode} {out.stderr[-300:]}>"
    lines = [
        ln for ln in out.stdout.splitlines() if not any(k in ln for k in VOLATILE)
    ]
    return "\n".join(lines)


def main():
    cpu_home, gpu_home = sys.argv[1], sys.argv[2]
    kit = pathlib.Path(__file__).resolve().parent
    root = (
        sys.argv[3]
        if len(sys.argv) > 3
        else os.environ.get("WORK", str(kit / "work/horizon-wt"))
    )
    region_rel = "world/dimensions/minecraft/overworld/region"
    cpu = pathlib.Path(cpu_home) / region_rel
    gpu = pathlib.Path(gpu_home) / region_rel
    files = sorted(p.name for p in cpu.glob("*.mca"))
    identical = different = 0
    for name in files:
        a = dump(cpu / name, root)
        b = dump(gpu / name, root)
        if a == b:
            identical += 1
            print(f"IDENTICAL {name}")
        else:
            different += 1
            print(f"DIFFERENT {name}")
            al, bl = a.splitlines(), b.splitlines()
            for i, (x, y) in enumerate(zip(al, bl)):
                if x != y:
                    print(f"  first diff line {i}: cpu={x[:160]} | gpu={y[:160]}")
                    break
            else:
                print(f"  line counts cpu={len(al)} gpu={len(bl)}")
    print(f"region compare: identical={identical} different={different}")
    return 0 if different == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
