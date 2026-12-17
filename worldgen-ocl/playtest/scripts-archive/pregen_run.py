import os, shutil, subprocess, sys, time

import pathlib as _pl
_SCRATCH = _pl.Path(__file__).resolve().parents[4] / "horizon" / ".scratch" / "horizon-wt"
BIN = str(_SCRATCH / "target/release/horizon-client")
RES = str(_SCRATCH / ".local/horizon-client/26.3")

def prepare(home):
    shutil.rmtree(home, ignore_errors=True)
    os.makedirs(home)
    open(os.path.join(home, "eula.txt"), "w").write("eula=true\n")
    open(os.path.join(home, "server.properties"), "w").write(
        "level-name=world\nlevel-seed=0\nonline-mode=false\ngamemode=creative\n"
        "difficulty=peaceful\nspawn-protection=0\nview-distance=4\nsimulation-distance=4\n"
    )

def run(mode, home, radius_blocks, timeout_s=900):
    prepare(home)
    env = dict(os.environ)
    env["WGOCL_ENABLED"] = "1" if mode == "gpu" else "0"
    env["WGOCL_PREGEN"] = "1"
    env["WGOCL_LOG_DIR"] = os.path.join(home, "wgo-logs")
    t0 = time.time()
    proc = subprocess.Popen(
        [BIN, "--resources", RES, "--dedicated", "--nogui", "--port", "25599"],
        cwd=home, env=env,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, bufsize=1,
    )
    log_path = os.path.join(home, "run.log")
    log = open(log_path, "w")
    sent = False
    done = False
    try:
        while time.time() - t0 < timeout_s:
            line = proc.stdout.readline()
            if not line:
                if proc.poll() is not None:
                    break
                continue
            dt = (time.time() - t0) * 1000
            log.write(line); log.flush()
            if "[wgoCL]" in line or "Pregenerat" in line or "Done." in line or "pregen" in line.lower():
                print(f"[{mode} +{dt:8.0f}ms] {line.rstrip()[:200]}", flush=True)
            if not sent and ("Done loading" in line or "Starting minecraft server" in line or "prepared spawn" in line.lower() or "Loading level" in line):
                proc.stdin.write(f"pregen start {radius_blocks}\n"); proc.stdin.flush()
                sent = True
                print(f"[{mode}] sent pregen start {radius_blocks}", flush=True)
            if "Done." in line and "Pregenerat" in line:
                done = True
                break
            if not sent and time.time() - t0 > 60:
                proc.stdin.write(f"pregen start {radius_blocks}\n"); proc.stdin.flush()
                sent = True
                print(f"[{mode}] sent pregen start (fallback) {radius_blocks}", flush=True)
    finally:
        try:
            proc.stdin.write("stop\n"); proc.stdin.flush()
        except Exception:
            pass
        try:
            proc.wait(timeout=30)
        except Exception:
            proc.kill()
        log.close()
    print(f"[{mode}] done={done} wall_s={time.time()-t0:.1f} exit={proc.returncode} log={log_path}", flush=True)
    return done

if __name__ == "__main__":
    mode = sys.argv[1]
    home = sys.argv[2]
    radius = int(sys.argv[3]) if len(sys.argv) > 3 else 128
    sys.exit(0 if run(mode, home, radius) else 1)
