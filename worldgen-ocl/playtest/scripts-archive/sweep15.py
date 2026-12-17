import pathlib as _pl
import importlib.util, json, os, re, statistics, glob, sys

spec = importlib.util.spec_from_file_location(
    "pregen_run",
    str(_pl.Path(__file__).resolve().parent / "pregen_run.py"),
)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

HOMES = str(_pl.Path(__file__).resolve().parents[4] / "horizon" / ".scratch" / "exp15-homes")
os.makedirs(HOMES, exist_ok=True)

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

def last_thread_line(home):
    try:
        lines = open(os.path.join(home, "run.log"), errors="ignore").readlines()
    except OSError:
        return ""
    hits = [ln.strip() for ln in lines if ln.strip().startswith("threads:")]
    return hits[-1] if hits else ""

CONFIGS = [
    ("gpu-g2-f12", "gpu", {"WGOCL_COLLECT_GRACE_MS": "2", "WGOCL_MAX_WAIT_MS": "10",
                              "WGOCL_LOOKAHEAD": "256", "WGOCL_FEEDERS": "12",
                              "WGOCL_CACHE_ENTRIES": "4096", "WGOCL_CACHE_MB": "1024"}),
    ("gpu-g1-f12-mw15", "gpu", {"WGOCL_COLLECT_GRACE_MS": "1", "WGOCL_MAX_WAIT_MS": "15",
                              "WGOCL_LOOKAHEAD": "256", "WGOCL_FEEDERS": "12",
                              "WGOCL_CACHE_ENTRIES": "4096", "WGOCL_CACHE_MB": "1024"}),
    ("gpu-grace8-big", "gpu", {"WGOCL_COLLECT_GRACE_MS": "8", "WGOCL_MAX_WAIT_MS": "10",
                              "WGOCL_LOOKAHEAD": "256", "WGOCL_FEEDERS": "6",
                              "WGOCL_CACHE_ENTRIES": "4096", "WGOCL_CACHE_MB": "1024"}),
    ("gpu-grace15-big", "gpu", {"WGOCL_COLLECT_GRACE_MS": "15", "WGOCL_MAX_WAIT_MS": "10",
                              "WGOCL_LOOKAHEAD": "256", "WGOCL_FEEDERS": "6",
                              "WGOCL_CACHE_ENTRIES": "4096", "WGOCL_CACHE_MB": "1024"}),
    ("gpu-grace3-small", "gpu", {"WGOCL_COLLECT_GRACE_MS": "3", "WGOCL_MAX_WAIT_MS": "10",
                              "WGOCL_LOOKAHEAD": "32", "WGOCL_FEEDERS": "2"}),
    ("gpu-grace8-small", "gpu", {"WGOCL_COLLECT_GRACE_MS": "8", "WGOCL_MAX_WAIT_MS": "10",
                              "WGOCL_LOOKAHEAD": "32", "WGOCL_FEEDERS": "2"}),
    ("cpu-off2", "cpu", {}),

    ("cpu-off", "cpu", {}),
    ("gpu-default", "gpu", {}),
    ("gpu-grace0", "gpu", {"WGOCL_COLLECT_GRACE_MS": "0", "WGOCL_MAX_WAIT_MS": "5"}),
    ("gpu-grace1", "gpu", {"WGOCL_COLLECT_GRACE_MS": "1", "WGOCL_MAX_WAIT_MS": "5"}),
    ("gpu-grace1-big", "gpu", {"WGOCL_COLLECT_GRACE_MS": "1", "WGOCL_MAX_WAIT_MS": "5",
                              "WGOCL_LOOKAHEAD": "256", "WGOCL_FEEDERS": "6",
                              "WGOCL_CACHE_ENTRIES": "4096", "WGOCL_CACHE_MB": "1024"}),
    ("gpu-grace3", "gpu", {"WGOCL_COLLECT_GRACE_MS": "3", "WGOCL_MAX_WAIT_MS": "10"}),
]

radius = int(sys.argv[1]) if len(sys.argv) > 1 else 1024
only = sys.argv[2] if len(sys.argv) > 2 else None
for label, mode, extra in CONFIGS:
    if only and only not in label:
        continue
    home = os.path.join(HOMES, label)
    extra = dict(extra)
    if mode == "gpu" and "WGOCL_MODE" not in extra:
        extra["WGOCL_MODE"] = "force"
    old = {k: os.environ.get(k) for k in extra}
    os.environ.update(extra)
    try:
        ok = mod.run(mode, home, radius, timeout_s=600)
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    d = summary(home)
    row = {
        "label": label, "done": ok,
        "steady_cps": steady(home), "final_cps": d.get("chunks_s"),
        "served": d.get("gpu_final_served"), "calls": d.get("gpu_final_calls"),
        "wasted": d.get("gpu_cache_wasted"),
        "blocked": d.get("gpu_blocked_worker_pct_approx"),
        "threads": last_thread_line(home),
    }
    print("SWEEPRESULT " + json.dumps(row), flush=True)
print("SWEEP DONE", flush=True)
