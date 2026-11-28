"""
run_all.py - Runs all the cases of the PEM paper (Garver and RTS-24) one after the other, on the same
computer and with the same solver, so that the CPU times of PEM and Monte Carlo can be compared.

Usage (from the pem/ folder):
    python run_all.py                      # main cases, except the exact optimum of Garver
    python run_all.py --with-exact         # adds the exact optimum of Garver, r = 0 (~2.5 h)
    python run_all.py --sensitivity        # sensitivity analysis: r = +-0.75 and zero-price wind (r = -0.5)
    python run_all.py --list               # shows the steps and their status, without running anything
    python run_all.py --only garver        # only Garver (or: --only rts24)

The run can be resumed: if it is interrupted, launching it again skips the steps already completed
(recorded in results/<TAG>/status.json). Each step writes its own files
bilevel_<case>_r<r>_<TAG>_<step>.json/.csv in results/, so previous runs are not overwritten.
TAG is "main" for the main cases and "sens" for the sensitivity analysis (environment variable PEM_TAG).
"""
import argparse, json, os, platform, subprocess, sys, time
from datetime import datetime
from pathlib import Path

SOLVER = os.environ.get("PEM_SOLVER", "gurobi")   # can be changed with the environment variable PEM_SOLVER
HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"


def main_steps(tag, with_exact):
    P = []
    def add(case, r, name, extra):
        P.append({"id": f"{case}_r{r:+.2f}_{name}", "case": case, "r": r,
                  "args": ["--case", case, "--r", str(r), "--solver", SOLVER,
                           "--suffix", f"_{tag}_{name}"] + extra})
    R = [-0.5, 0.0, 0.5]
    # ---------------- Garver (fast: all in ~1-2 h) ----------------
    for r in R:
        add("garver", r, "pem", ["--N"])                               # base + PEM 2m and 2m+1 + exact evaluation
    for N in (5, 10, 25, 50, 100):
        for r in R:
            add("garver", r, f"mc{N}", ["--N", str(N), "--rep", "10", "--no-pem"])
    for N in (200, 500):                                               # only r = 0
        add("garver", 0.0, f"mc{N}", ["--N", str(N), "--rep", "5", "--no-pem"])
    # ---------------- RTS-24 ----------------
    for r in R:
        add("rts24", r, "pem", ["--N"])                                # r = 0 includes the MPEC (S2), ~1-2 h
    for N in (5, 10, 25):
        for r in R:
            add("rts24", r, f"mc{N}", ["--N", str(N), "--rep", "10", "--no-pem"])
    for r in R:
        add("rts24", r, "mc50", ["--N", "50", "--rep", "10", "--no-pem"])   # longest step (~3-4 h for each r)
    add("rts24", 0.5, "mc100", ["--N", "100", "--rep", "5", "--no-pem"])     # r = +0.5 does not stabilize with 150
    # ---------------- Optional ----------------
    if with_exact:
        add("garver", 0.0, "exact", ["--N", "--no-pem", "--exact"])
    return P


def sensitivity_steps(tag):
    """Sensitivity: correlation r = +-0.75 (test of the admissibility theory) and zero-price wind (r = -0.5)."""
    P = []
    def add(case, r, name, extra):
        P.append({"id": f"{case}_r{r:+.2f}_{name}", "case": case, "r": r,
                  "args": ["--case", case, "--r", str(r), "--solver", SOLVER,
                           "--suffix", f"_{tag}_{name}"] + extra})
    LIM = ["--time-limit", "10800"]      # 3 h per MILP: the MPEC with very negative weights may not finish
    for case in ("garver", "rts24"):
        for r in (-0.75, 0.75):
            add(case, r, "pem", ["--N"] + (LIM if case == "rts24" else []))
            for N in (5, 10, 25, 50):
                add(case, r, f"mc{N}", ["--N", str(N), "--rep", "10", "--no-pem"])
        # zero price: one admissible case per system
        add(case, -0.5, "zp_pem", ["--N", "--zero-price"] + (LIM if case == "rts24" else []))
        for N in (5, 10, 25, 50):
            add(case, -0.5, f"zp_mc{N}", ["--N", str(N), "--rep", "10", "--no-pem", "--zero-price"])
    return P


def computer():
    info = {"date": datetime.now().isoformat(timespec="seconds"), "computer": platform.node(),
            "system": platform.platform(), "python": sys.version.split()[0],
            "processor": platform.processor(), "logical_cores": os.cpu_count()}
    try:
        if platform.system() == "Windows":
            out = subprocess.run(["powershell", "-NoProfile", "-Command",
                                  "(Get-CimInstance Win32_Processor).Name; "
                                  "[math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB,1)"],
                                 capture_output=True, text=True, timeout=30).stdout.split("\n")
            info["cpu"] = out[0].strip(); info["ram_GB"] = out[1].strip()
        elif platform.system() == "Darwin":
            info["cpu"] = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
            info["ram_GB"] = round(int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout) / 2**30, 1)
        else:
            info["cpu"] = next(l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
    except Exception as e:
        info["cpu_error"] = str(e)
    try:
        import gurobipy
        info["gurobi"] = ".".join(map(str, gurobipy.gurobi.version()))
    except Exception as e:
        info["gurobi"] = f"not available ({e})"
    for m in ("pyomo", "highspy", "numpy", "scipy"):
        try:
            mod = __import__(m); info[m] = getattr(mod, "__version__", "?")
        except Exception:
            pass
    return info


def hms(s):
    s = int(s); return f"{s // 3600}h{(s % 3600) // 60:02d}m{s % 60:02d}s"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sensitivity", action="store_true", help="run the sensitivity analysis instead of the main cases")
    ap.add_argument("--with-exact", action="store_true", help="add the exact optimum of Garver, r = 0")
    ap.add_argument("--list", action="store_true", help="list the steps and their status")
    ap.add_argument("--only", choices=["garver", "rts24"])
    a = ap.parse_args()

    tag = os.environ.get("PEM_TAG", "sens" if a.sensitivity else "main")   # appended to all file names
    folder = RES / tag
    status_file, log_file = folder / "status.json", folder / "run.log"

    def log(msg):
        line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
        print(line, flush=True)
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    missing = [f for f in (HERE / "bilevel_row.py", HERE / "cases.py", HERE / "uncertainty.py",
                           HERE.parent / "code" / "bilevel_data.py") if not f.exists()]
    if missing:
        print("ERROR: missing files; unzip the complete package (code/, data/, pem/):")
        for f in missing: print("   ", f)
        sys.exit(1)
    folder.mkdir(parents=True, exist_ok=True)
    status = json.loads(status_file.read_text(encoding="utf-8")) if status_file.exists() else {}
    steps = sensitivity_steps(tag) if a.sensitivity else main_steps(tag, a.with_exact)
    P = [p for p in steps if a.only in (None, p["case"])]

    if a.list:
        for i, p in enumerate(P, 1):
            e = status.get(p["id"], {})
            print(f"{i:2d}. {p['id']:<28} {e.get('status', 'pending'):<10} {hms(e['t']) if 't' in e else ''}")
        return

    (folder / "computer.json").write_text(json.dumps(computer(), indent=1, ensure_ascii=False), encoding="utf-8")
    log(f"Start: {len(P)} steps; computer described in {folder / 'computer.json'}")
    t0 = time.time()
    for i, p in enumerate(P, 1):
        if status.get(p["id"], {}).get("status") == "ok":
            log(f"({i}/{len(P)}) {p['id']}: already completed, skipped")
            continue
        cmd = [sys.executable, "-u", str(HERE / "bilevel_row.py")] + p["args"]
        log(f"({i}/{len(P)}) {p['id']}: {' '.join(cmd[2:])}")
        ti = time.time()
        with open(folder / f"{p['id']}.log", "w", encoding="utf-8") as f:
            proc = subprocess.Popen(cmd, cwd=HERE, env=dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1"),
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, encoding="utf-8", errors="replace")
            for line in proc.stdout:
                print("    " + line, end="", flush=True); f.write(line)
            proc.wait()
        dt = time.time() - ti
        status[p["id"]] = {"status": "ok" if proc.returncode == 0 else f"error {proc.returncode}",
                           "t": round(dt, 1), "end": datetime.now().isoformat(timespec="seconds")}
        status_file.write_text(json.dumps(status, indent=1), encoding="utf-8")
        log(f"({i}/{len(P)}) {p['id']}: {status[p['id']]['status']} in {hms(dt)} (total {hms(time.time() - t0)})")
    bad = [k for k, v in status.items() if v["status"] != "ok"]
    log("Finished. " + ("All steps OK." if not bad else f"Steps with errors (launch again to retry): {bad}"))


if __name__ == "__main__":
    main()
