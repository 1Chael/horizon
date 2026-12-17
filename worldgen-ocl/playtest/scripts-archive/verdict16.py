import importlib.util, json, os, re, statistics, glob, subprocess, pathlib

_pl = pathlib.Path(__file__).resolve()
spec = importlib.util.spec_from_file_location(
    "pregen_run", str(_pl.parent / "pregen_run.py"))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

HOMES = str(_pl.parents[4] / "horizon" / ".scratch" / "verdict16-homes")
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

def guard_lines(home):
    try:
        return [ln.strip() for ln in open(os.path.join(home, "run.log"), errors="ignore")
                if "governor guard" in ln or "auto-calibration" in ln][:3]
    except OSError:
        return []

def do(label, mode, radius, extra=None):
    home = os.path.join(HOMES, label)
    merged = dict(extra or {})
    if mode == "gpu" and "WGOCL_MODE" not in merged:
        merged["WGOCL_MODE"] = "force"
    old = {k: os.environ.get(k) for k in merged}
    if merged:
        os.environ.update(merged)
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
        "freq": d.get("gpu_cpu_freq"), "workers": d.get("gpu_workers"),
        "prog_cache": d.get("gpu_program_cache"),
        "served": d.get("gpu_final_served"), "calls": d.get("gpu_final_calls"),
        "wasted": d.get("gpu_cache_wasted"), "blocked": d.get("gpu_blocked_worker_pct_approx"),
        "panics": panics(home), "guard": guard_lines(home),
    }
    print("VERDICT16 " + json.dumps(row), flush=True)
    return row

def profile():
    return subprocess.run(["powerprofilesctl", "get"], capture_output=True, text=True).stdout.strip()

def set_profile(p):
    subprocess.run(["powerprofilesctl", "set", p], check=False,
                   capture_output=True, text=True)
    print(f"PROFILE set={p} get={profile()}", flush=True)

print(f"PROFILE initial={profile()}", flush=True)
try:
    set_profile("power-saver")
    do("a-cpu-r2048", "cpu", 2048)
    do("a-gpu-r2048", "gpu", 2048, BEST)
    do("a-auto-r1024", "gpu", 1024, {"WGOCL_MODE": "auto"})
    do("a-gpu-fission-r2048", "gpu", 2048, {**BEST, "WGOCL_FISSION": "1"})
    set_profile("performance")
    do("b-cpu-r2048", "cpu", 2048)
    do("b-gpu-r2048", "gpu", 2048, BEST)
    do("b-auto-r1024", "gpu", 1024, {"WGOCL_MODE": "auto"})
finally:
    set_profile("power-saver")
print("VERDICT16 DONE", flush=True)
