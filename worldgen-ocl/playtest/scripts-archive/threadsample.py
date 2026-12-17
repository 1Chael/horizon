import pathlib as _pl
import importlib.util, os, subprocess, sys, threading, time

spec = importlib.util.spec_from_file_location(
    "pregen_run",
    str(_pl.Path(__file__).resolve().parent / "pregen_run.py"),
)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

home = str(_pl.Path(__file__).resolve().parents[4] / "horizon" / ".scratch" / "exp15-homes" / "threadsample")
os.environ.update({
    "WGOCL_COLLECT_GRACE_MS": "1", "WGOCL_MAX_WAIT_MS": "5",
    "WGOCL_LOOKAHEAD": "256", "WGOCL_FEEDERS": "6",
    "WGOCL_CACHE_ENTRIES": "4096", "WGOCL_CACHE_MB": "1024",
})

stop = threading.Event()
samples = []

def find_pid():
    out = subprocess.run(["pgrep", "-f", "horizon-client.*dedicated"], capture_output=True, text=True).stdout.split()
    return int(out[0]) if out else None

def snapshot(pid):
    rows = {}
    base = f"/proc/{pid}/task"
    try:
        tids = os.listdir(base)
    except OSError:
        return rows
    for tid in tids:
        try:
            stat = open(os.path.join(base, tid, "stat")).read()
        except OSError:
            continue
        comm = stat.split("(")[1].split(")")[0]
        rest = stat[stat.rfind(")") + 1:].split()
        try:
            ticks = int(rest[11]) + int(rest[12])
        except (IndexError, ValueError):
            continue
        rows[int(tid)] = (comm, ticks)
    return rows

def sampler():
    prev = None
    prev_t = None
    while not stop.is_set():
        pid = find_pid()
        if pid is None:
            time.sleep(0.5)
            continue
        cur = snapshot(pid)
        now = time.time()
        if prev is not None and cur and prev_t is not None:
            dt = now - prev_t
            if dt > 0.5:
                agg = {}
                for tid, (comm, ticks) in cur.items():
                    if tid in prev:
                        dcpu = (ticks - prev[tid][1]) / 100.0
                        agg.setdefault(comm, 0.0)
                        agg[comm] += dcpu / dt * 100.0
                samples.append((now, agg, len(cur)))
        prev, prev_t = cur, now
        time.sleep(5.0)

th = threading.Thread(target=sampler, daemon=True)
th.start()
ok = mod.run("gpu", home, 1024, timeout_s=600)
stop.set()
th.join(timeout=10)
print("THREADSAMPLE done=", ok, flush=True)
# median per-comm % over the middle samples
if samples:
    comms = set()
    for _, agg, _ in samples:
        comms.update(agg.keys())
    for comm in sorted(comms):
        vals = sorted(agg.get(comm, 0.0) for _, agg, _ in samples[2:-2]) if len(samples) > 4 else [agg.get(comm, 0.0) for _, agg, _ in samples]
        if vals:
            print(f"THREADCPU {comm}: median_pct={vals[len(vals)//2]:.0f} max_pct={vals[-1]:.0f}", flush=True)
    print(f"THREADCPU samples={len(samples)} tasks~{samples[-1][2]}", flush=True)
