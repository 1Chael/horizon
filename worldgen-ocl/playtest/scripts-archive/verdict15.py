import pathlib as _pl
import importlib.util, json, os, re, statistics, glob

spec = importlib.util.spec_from_file_location(
    "pregen_run",
    str(_pl.Path(__file__).resolve().parent / "pregen_run.py"),
)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

HOMES = str(_pl.Path(__file__).resolve().parents[4] / "horizon" / ".scratch" / "verdict15-homes")
os.makedirs(HOMES, exist_ok=True)

BEST = {
    "WGOCL_COLLECT_GRACE_MS": "1", "WGOCL_MAX_WAIT_MS": "5",
    "WGOCL_LOOKAHEAD": "256", "WGOCL_FEEDERS": "6",
    "WGOCL_CACHE_ENTRIES": "4096", "WGOCL_CACHE_MB": "1024",
}

def steady(home):
    rates = []
    try:
        lines = open(os.path.join(home, "run.log"), errors="ignore")
    except OSError:
        return float("nan")
    for line in lines:
        m = re.search(r"(\d+) of (\d+) chunks \(([\d.]+)%\), ([\d.]+) chunks/s", line)
        if m and 20 <= float(m.group(3)) <= 40:
            rates.append(float(m.group(4)))
    return statistics.median(rates) if rates else float("nan")

def summary(home):
    try:
        files = sorted(glob.glob(os.path.join(home, "wgo-logs/*.json")))
        return json.load(open(files[0])) if files else {}
    except Exception:
        return {}

def panics(home):
    try:
        return sum(1 for ln in open(os.path.join(home, "run.log"), errors="ignore") if "panicked at" in ln)
    except OSError:
        return -1

def do(label, mode, radius, extra=None):
    home = os.path.join(HOMES, label)
    old = {k: os.environ.get(k) for k in (extra or {})}
    if extra:
        os.environ.update(extra)
    try:
        ok = mod.run(mode, home, radius, timeout_s=1800)
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    d = summary(home)
    row = {
        "label": label, "done": ok, "radius": radius,
        "steady_cps": steady(home), "final_cps": d.get("chunks_s"),
        "served": d.get("gpu_final_served"), "calls": d.get("gpu_final_calls"),
        "wasted": d.get("gpu_cache_wasted"), "blocked": d.get("gpu_blocked_worker_pct_approx"),
        "panics": panics(home), "thread_cpu": d.get("gpu_thread_cpu"),
    }
    print("VERDICTRESULT " + json.dumps(row), flush=True)
    return row

results = []
for i in range(3):
    results.append(do(f"v-cpu{i}", "cpu", 1024))
    results.append(do(f"v-gpu{i}", "gpu", 1024, BEST))
results.append(do("v-cpu-r2048", "cpu", 2048))
results.append(do("v-gpu-r2048", "gpu", 2048, BEST))
print("VERDICT DONE", flush=True)
for r in results:
    print("FINALROW", r["label"], "steady=%.1f" % r["steady_cps"], "final=%.1f" % (r["final_cps"] or 0), "panics=", r["panics"], flush=True)
