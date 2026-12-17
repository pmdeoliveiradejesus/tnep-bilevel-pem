"""
run_all.py - Runs all the cases of the PEM paper (Garver and RTS-24) one after the other, on the same
computer and with the same solver, so that the CPU times of PEM and Monte Carlo can be compared.

Usage (from the pem/ folder):
    python run_all.py                      # main cases, except the exact optimum of Garver
    python run_all.py --with-exact         # adds the exact optimum of Garver, r = 0 (~2.5 h)
    python run_all.py --sensitivity        # sensitivity analysis: r = +-0.75, r = 1 (Garver) and zero-price wind (r = -0.5)
    python run_all.py --revision           # revision v2.0: exact moments, Gauss-Hermite, more MC runs, local search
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
    """Sensitivity: correlation r = +-0.75 (test of the admissibility theory), fully correlated plants (r = 1, Garver)
    and zero-price wind (r = -0.5)."""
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
        if case == "garver":             # fully correlated plants, as in the source of the wind data
            add(case, 1.0, "pem", ["--N"])
            for N in (5, 10, 25, 50):
                add(case, 1.0, f"mc{N}", ["--N", str(N), "--rep", "10", "--no-pem"])
            add(case, 1.0, "exact", ["--N", "--no-pem", "--exact"])
        # zero price: one admissible case per system
        add(case, -0.5, "zp_pem", ["--N", "--zero-price"] + (LIM if case == "rts24" else []))
        for N in (5, 10, 25, 50):
            add(case, -0.5, f"zp_mc{N}", ["--N", str(N), "--rep", "10", "--no-pem", "--zero-price"])
    return P


def revision_steps(tag):
    """Revision (v2.0): exact moments of the decorrelated variables, Gauss-Hermite 3x3 and 5x5, extra Monte Carlo
    replications, local search around the best plans, and exact optima of Garver for r = +-0.5."""
    P = []
    def add(case, r, name, extra, script="bilevel_row.py"):
        args = ["--case", case, "--r", str(r)] + (["--solver", SOLVER] if script == "bilevel_row.py" else []) + \
               ["--suffix", f"_{tag}_{name}"] + extra
        P.append({"id": f"{case}_r{r:+.2f}_{name}", "case": case, "r": r, "script": script, "args": args})
    LIM = ["--time-limit", "10800"]      # 3 h per MILP (MPEC with negative weights)
    # ---------------- Garver: PEM (exact moments) + Gauss-Hermite, all correlations ----------------
    for r in (-0.75, -0.5, 0.0, 0.5, 0.75, 1.0):
        add("garver", r, "pem", ["--N"])
    add("garver", -0.5, "zp_pem", ["--N", "--zero-price"])
    for N in (5, 10, 25):                # 20 more replications (30 in total) for the small samples
        for r in (-0.5, 0.0, 0.5):
            add("garver", r, f"mc{N}x", ["--N", str(N), "--rep", "20", "--rep-start", "10", "--no-pem"])
    # ---------------- RTS-24 ----------------
    for r in (-0.75, -0.5, 0.0, 0.5, 0.75):
        add("rts24", r, "pem", ["--N"] + LIM)
    add("rts24", -0.5, "zp_pem", ["--N", "--zero-price"] + LIM)
    for N, rep in ((5, 20), (10, 20), (25, 10)):
        for r in (-0.5, 0.0, 0.5):
            add("rts24", r, f"mc{N}x", ["--N", str(N), "--rep", str(rep), "--rep-start", "10", "--no-pem"])
    # ---------------- Local search (after all the plans are available) ----------------
    for case, rs in (("garver", (-0.75, -0.5, 0.0, 0.5, 0.75, 1.0)), ("rts24", (-0.75, -0.5, 0.0, 0.5, 0.75))):
        for r in rs:
            add(case, r, "ls", [], script="local_search.py")
        add(case, -0.5, "zp_ls", ["--zero-price"], script="local_search.py")
    # ---------------- Exact optima of Garver (about 2.5 h each) ----------------
    for r in (-0.5, 0.5):
        add("garver", r, "exact", ["--N", "--no-pem", "--exact"])
    return P


def revision2_steps(tag):
    """Second revision (v2.1): Hong's sets in the normal space (Nataf-type) and scenario reduction of the joint
    distribution in all 13 cases; a lower load-shedding price (10x instead of 100x the bid of the first block)
    with all the generators, Monte Carlo and local search; more Monte Carlo runs with 150 market clearings;
    and an attempt at the exact optimum of the RTS-24 with r = -0.5 (12 h limit)."""
    P = []
    def add(case, r, name, extra, script="bilevel_row.py"):
        args = ["--case", case, "--r", str(r)] + (["--solver", SOLVER] if script == "bilevel_row.py" else []) + \
               (["--suffix", f"_{tag}_{name}"] if script == "bilevel_row.py" else []) + extra
        P.append({"id": f"{case}_r{r:+.2f}_{name}", "case": case, "r": r, "script": script, "args": args})
    LIM = ["--time-limit", "10800"]
    NEW = ["--N", "--no-hong", "--gh", "--nataf", "--reduce", "5", "9", "25"]
    for case, rs in (("garver", (-0.75, -0.5, 0.0, 0.5, 0.75, 1.0)), ("rts24", (-0.75, -0.5, 0.0, 0.5, 0.75))):
        for r in rs:
            add(case, r, "new", NEW + LIM)
        add(case, -0.5, "zp_new", NEW + LIM + ["--zero-price"])
    V = ["--shed-mult", "10"]
    for case in ("garver", "rts24"):                  # lower VOLL: every generator + 10 MC runs with N = 5 and 50
        for r in (-0.5, 0.0, 0.5):
            add(case, r, "voll10_pem", ["--N", "--gh", "3", "--nataf", "--reduce", "9"] + V + ["--time-limit", "3600"])
            add(case, r, "voll10_mc", ["--N", "5", "--rep", "10", "--no-pem"] + V)
            if case == "garver":
                add(case, r, "voll10_mc50", ["--N", "50", "--rep", "5", "--no-pem"] + V)
    for case, rs in (("garver", (-0.75, -0.5, 0.0, 0.5, 0.75, 1.0)), ("rts24", (-0.75, -0.5, 0.0, 0.5, 0.75))):
        for r in rs:                                    # local search again, with the plans of the new generators
            add(case, r, "ls", ["--suffix", f"_{tag}_ls"], script="local_search.py")
        add(case, -0.5, "zp_ls", ["--zero-price", "--suffix", f"_{tag}_ls"], script="local_search.py")
    for case in ("garver", "rts24"):
        for r in (-0.5, 0.0, 0.5):
            add(case, r, "voll10_ls", V + ["--vtag", "_voll10", "--suffix", f"_{tag}_ls"], script="local_search.py")
    for case, rs in (("garver", (-0.75, -0.5, 0.0, 0.5, 0.75, 1.0)), ("rts24", (-0.75, -0.5, 0.0, 0.5, 0.75))):
        for r in rs:                                    # ablation: deterministic plan + local search only
            add(case, r, "lsdet", ["--from-det", "--suffix", f"_{tag}_lsdet"], script="local_search.py")
        add(case, -0.5, "zp_lsdet", ["--zero-price", "--from-det", "--suffix", f"_{tag}_lsdet"], script="local_search.py")
    for r in (0.0, 0.5):                                # 10 more runs with 150 market clearings (20 in total)
        add("rts24", r, "mc50x", ["--N", "50", "--rep", "10", "--rep-start", "10", "--no-pem"])
    add("rts24", -0.5, "exact", ["--N", "--no-pem", "--exact", "--time-limit", "43200"])
    return P


def revision3_steps(tag):
    """Third revision (v2.2): Cholesky ordering reversed for Hong's sets (13 cases), lower shedding price in the
    remaining 7 cases, exact optima of Garver for r = -0.75, +0.75 and zero prices, and a 3-h bound for the RTS-24."""
    P = []
    def add(case, r, name, extra, script="bilevel_row.py"):
        args = ["--case", case, "--r", str(r)] + (["--solver", SOLVER] if script == "bilevel_row.py" else []) + \
               (["--suffix", f"_{tag}_{name}"] if script == "bilevel_row.py" else []) + extra
        P.append({"id": f"{case}_r{r:+.2f}_{name}", "case": case, "r": r, "script": script, "args": args})
    for case, rs in (("garver", (-0.75, -0.5, 0.0, 0.5, 0.75)), ("rts24", (-0.75, -0.5, 0.0, 0.5, 0.75))):
        for r in rs:
            add(case, r, "swap", ["--N", "--gh", "--nataf", "--swap", "--time-limit", "3600"])
        add(case, -0.5, "zp_swap", ["--N", "--gh", "--nataf", "--swap", "--time-limit", "3600", "--zero-price"])
    V = ["--shed-mult", "10"]
    for case, rs, zp in (("garver", (-0.75, 0.75, 1.0), False), ("rts24", (-0.75, 0.75), False), ("garver", (-0.5,), True), ("rts24", (-0.5,), True)):
        for r in rs:
            z = ["--zero-price"] if zp else []
            n = "zp_" if zp else ""
            add(case, r, f"{n}voll10_pem", ["--N", "--gh", "3", "--nataf", "--reduce", "9"] + V + z + ["--time-limit", "3600"])
            add(case, r, f"{n}voll10_ls", V + z + ["--vtag", "_voll10", "--suffix", f"_{tag}_ls"], script="local_search.py")
    for r, z in ((-0.75, []), (0.75, []), (-0.5, ["--zero-price"])):
        add("garver", r, ("zp_" if z else "") + "exact", ["--N", "--no-pem", "--exact", "--time-limit", "21600"] + z)
    add("rts24", -0.5, "bound", ["--N", "--no-pem", "--exact", "--time-limit", "10800"])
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
    ap.add_argument("--revision3", action="store_true", help="third revision (v2.2): Cholesky ordering, VOLL, exact Garver, RTS bound")
    ap.add_argument("--revision2", action="store_true", help="second revision (v2.1): normal-space Hong, scenario "
                    "reduction, lower VOLL, more MC runs, exact RTS-24 attempt")
    ap.add_argument("--revision", action="store_true", help="run the revision (v2.0): exact moments, Gauss-Hermite, "
                    "extra Monte Carlo replications, local search, exact optima of Garver")
    ap.add_argument("--with-exact", action="store_true", help="add the exact optimum of Garver, r = 0")
    ap.add_argument("--list", action="store_true", help="list the steps and their status")
    ap.add_argument("--only", choices=["garver", "rts24"])
    a = ap.parse_args()

    tag = os.environ.get("PEM_TAG", "rev3" if a.revision3 else "rev2" if a.revision2 else "rev" if a.revision else "sens" if a.sensitivity else "main")   # appended to all file names
    folder = RES / tag
    status_file, log_file = folder / "status.json", folder / "run.log"

    def log(msg):
        line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
        print(line, flush=True)
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    missing = [f for f in (HERE / "bilevel_row.py", HERE / "cases.py", HERE / "uncertainty.py",
                           HERE / "fast_eval.py", HERE / "local_search.py",
                           HERE.parent / "code" / "bilevel_data.py") if not f.exists()]
    if missing:
        print("ERROR: missing files; unzip the complete package (code/, data/, pem/):")
        for f in missing: print("   ", f)
        sys.exit(1)
    folder.mkdir(parents=True, exist_ok=True)
    status = json.loads(status_file.read_text(encoding="utf-8")) if status_file.exists() else {}
    steps = (revision3_steps(tag) if a.revision3 else revision2_steps(tag) if a.revision2 else revision_steps(tag) if a.revision else sensitivity_steps(tag) if a.sensitivity
             else main_steps(tag, a.with_exact))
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
        cmd = [sys.executable, "-u", str(HERE / p.get("script", "bilevel_row.py"))] + p["args"]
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
