"""
bilevel_row.py - Bilevel row with wind uncertainty: Garver (Table IV) or RTS-24 (Table VIII) of Garces (2009)
=============================================================================================================
Plans: base (xi = 1), PEM 2m and 2m+1 with the strategy required by admissibility, Monte Carlo
(N x replications), and exact evaluation of each plan over the discrete reference distribution
(Garver: empirical distribution of Heydari, 29 x 29 combinations; RTS-24: maximum entropy on a 10 MW
grid, 21 x 21).

PEM strategies:
  S1 = single level (valid if A1: weights >= 0)
  S2 = MPEC (required if A1 fails)
  If A2 fails (points outside the support), the points are clipped to the support keeping the weights
  ("clip"), because a negative availability makes the market infeasible;
  S3 = clipping + negative weights set to zero and renormalized.

Usage (from pem/):
  python bilevel_row.py --case rts24 --r 0 --base-only --solver gurobi
  python bilevel_row.py --case rts24 --r 0.5 --N --suffix _pem --solver gurobi
  python bilevel_row.py --case rts24 --r 0.5 --N 5 10 25 50 100 --rep 10 --no-pem --suffix _mc --solver gurobi
  python bilevel_row.py --case rts24 --r 0 --N --no-pem --exact --suffix _exact --solver gurobi   (heavy)
  python bilevel_row.py --case garver --r -0.5 --N --zero-price --suffix _zp --solver gurobi      (sensitivity: zero-price wind)
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from cases import build_system, deterministic
import tnep_bilevel as T
from uncertainty import case, hong, admissibility, samples, exact_joint, gauss_hermite, hong_normal, reduce_joint
from fast_eval import evaluate

RES = Path(__file__).resolve().parent.parent / "results"
RES.mkdir(exist_ok=True)


def run(label, s, mode, **kw):
    t = time.time()
    r = T.solve_bilevel(s, mode=mode, tie_break=kw.pop("tie_break", True), **kw)
    r["t"] = time.time() - t
    print(f"{label:28s} {mode:6s} n={len(s.scen):5d} plan={r['plan_text']:40s} inv={r['investment_M']:8.3f} "
          f"SW={r['sw_mean_M']:10.3f} obj={r['objective']:10.3f} {r['status']} t={r['t']:8.1f}s", flush=True)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="garver", choices=["garver", "rts24"])
    ap.add_argument("--r", type=float, default=0.0, help="correlation between the two wind power plants")
    ap.add_argument("--N", type=int, nargs="*", default=[50], help="Monte Carlo sample sizes (none: no Monte Carlo)")
    ap.add_argument("--rep", type=int, default=5, help="Monte Carlo replications per sample size")
    ap.add_argument("--solver", default="auto", help="auto | gurobi | highs")
    ap.add_argument("--Gamma", type=float, default=2e4, help="big-M of the duals")
    ap.add_argument("--time-limit", type=float, default=None, help="time limit per MILP (s)")
    ap.add_argument("--base-only", action="store_true", help="only the deterministic case xi = 1")
    ap.add_argument("--no-pem", action="store_true", help="skip the base case and the PEM plans")
    ap.add_argument("--exact", action="store_true", help="solve the MILP with the exact distribution (heavy)")
    ap.add_argument("--no-eval", action="store_true", help="skip the exact evaluation of the plans")
    ap.add_argument("--suffix", default="", help="suffix of the output files")
    ap.add_argument("--zero-price", action="store_true", help="the blocks converted to wind offer at zero price")
    ap.add_argument("--moments", default="exact", choices=["exact", "c1"],
                    help="moments of the decorrelated variables: exact (v2.0) or C1 approximation (v1.x)")
    ap.add_argument("--gh", type=int, nargs="*", default=[3, 5], help="Gauss-Hermite rules n x n (none: skip)")
    ap.add_argument("--rep-start", type=int, default=0, help="first Monte Carlo replication (to add replications)")
    ap.add_argument("--no-hong", action="store_true", help="skip the base case and Hong's sets (keep the other sets)")
    ap.add_argument("--nataf", action="store_true", help="Hong's 2m and 2m+1 in the independent normal space (v2.1)")
    ap.add_argument("--reduce", type=int, nargs="*", default=[], help="scenario reduction of the joint to k points")
    ap.add_argument("--shed-mult", type=float, default=None, help="load-shedding price / bid of the first block")
    ap.add_argument("--swap", action="store_true", help="Cholesky ordering reversed (bus of plant 2 first) for Hong's sets")
    a = ap.parse_args()
    T.SOLVER = a.solver
    kw = {} if a.time_limit is None else {"time_limit": a.time_limit}
    c = case(a.case)
    S = lambda pts: build_system(c, pts, zero_price=a.zero_price, Gamma=a.Gamma, shed_mult=a.shed_mult)
    name = f"bilevel_{a.case}_r{a.r:+.2f}{a.suffix}"
    rows, plans = [], {}
    s0 = S([([1.0, 1.0], 1.0)])
    meta = dict(moments=a.moments, Gamma=s0.Gamma, M=s0.M, budget_k=s0.budget, shed_mult=s0.shed_mult,
                time_limit=a.time_limit, solver=a.solver)

    def save(label, r, method, markets, extra=None):
        plans[r["plan_text"]] = r["x"]
        rows.append(dict(label=label, method=method, markets=markets, plan=r["plan_text"], inv=r["investment_M"],
                         sw_in=r["sw_mean_M"], obj_in=r["objective"], status=str(r["status"]), t=r["t"],
                         gap=r.get("gap"),
                         **(extra or {})))
        json.dump(dict(rows=rows, meta=meta, plans={k: {str(kk): vv for kk, vv in v.items()} for k, v in plans.items()}),
                  open(RES / f"{name}.json", "w"), indent=1, default=str)

    if not a.no_pem and not a.no_hong:
        for mode in ("single", "mpec"):
            save("Base xi=1", run("Base xi=1", S(deterministic()), mode, **kw), f"base-{mode}", 3)
        if a.base_only:
            return
        for scheme in ("2m", "2m+1"):
            P = hong(c, a.r, scheme, a.moments)
            if a.swap:                       # identical marginals: reversed ordering = swapped coordinates
                P = [(np.asarray(p)[::-1].copy(), w) for p, w in P]
            ad = admissibility(c, P)
            print(f"PEM {scheme}: A1={ad['A1']} A2={ad['A2']} min weight={ad['min_weight']:.4f}", flush=True)
            Pc = [(np.clip(p, 0, c["ximax"]), w) for p, w in P]          # clipped to the support (weights kept)
            tag_c = "" if ad["A2"] else " clip"
            modes = ["single"] if ad["A1"] else ["mpec", "single"]       # S2 and, to illustrate Prop. 1, S1
            for mode in modes:
                tag = f"PEM {scheme}{tag_c} " + ("S1" if mode == "single" else "S2")
                save(tag, run(tag, S(Pc), mode, **kw), tag, 3 * len(P), ad)
            if not ad["A1"]:
                Q = [(p, max(w, 0.0)) for p, w in Pc]
                z = sum(w for _, w in Q)
                Q = [(p, w / z) for p, w in Q]
                tag = f"PEM {scheme} S3"
                save(tag, run(tag, S(Q), "single", **kw), tag, 3 * len(Q))
    if not a.no_pem:
        for n in a.gh:                                                     # admissible by construction: S1
            P = gauss_hermite(c, a.r, n)
            ad = admissibility(c, P)
            tag = f"GH {n}x{n}" if abs(a.r - 1) > 1e-12 else f"GH {n}"
            save(tag, run(tag, S(P), "single", **kw), tag, 3 * len(P), ad)
        if a.nataf:                                                        # admissible by construction: S1
            for scheme in ("2m", "2m+1"):
                P = hong_normal(c, a.r, scheme)
                if a.swap:
                    P = [(np.asarray(p)[::-1].copy(), w) for p, w in P]
                tag = f"Hong-N {scheme}"
                save(tag, run(tag, S(P), "single", **kw), tag, 3 * len(P), admissibility(c, P))
        for k in a.reduce:                                                 # positive weights, in support: S1
            P = reduce_joint(c, a.r, k)
            tag = f"Reduced k={k}"
            save(tag, run(tag, S(P), "single", **kw), tag, 3 * len(P), admissibility(c, P))
    for N in a.N:
        for k in range(a.rep_start, a.rep_start + a.rep):
            xi = samples(c, N, a.r, seed=1000 * N + k)
            tag = f"MC N={N} rep={k + 1}"
            save(tag, run(tag, S([(x, 1.0 / N) for x in xi]), "single", **kw),
                 f"MC-{N}", 3 * N, dict(rep=k + 1))
    J = exact_joint(c, a.r)
    if a.exact:
        save("Exact", run("Exact", S(J), "single", **kw), "exact", 3 * len(J))
    if a.no_eval:
        return
    sJ = S(J)
    ev = {}
    for plan, x in plans.items():           # exact evaluation (fast_eval: one LP per market clearing)
        e = evaluate(sJ, x)
        ev[plan] = dict(sw=e["sw"], obj=e["obj"], inv=e["inv"], ens_MWh=e["ens_MWh"])
        print(f"[exact eval] {plan:40s} SW={e['sw']:10.3f} obj={e['obj']:10.3f} ENS={e['ens_MWh']:10.0f} MWh "
              f"t={e['t']:.0f}s", flush=True)
    for f in rows:
        f["sw_exact"], f["obj_exact"], f["ens_MWh"] = ev[f["plan"]]["sw"], ev[f["plan"]]["obj"], ev[f["plan"]]["ens_MWh"]
    best = max(v["obj"] for v in ev.values())
    for f in rows:
        f["regret"] = best - f["obj_exact"]
    json.dump(dict(rows=rows, evaluation=ev, meta=meta,
                   plans={k: {str(kk): vv for kk, vv in v.items()} for k, v in plans.items()}),
              open(RES / f"{name}.json", "w"), indent=1, default=str)
    import pandas as pd
    pd.DataFrame(rows).to_csv(RES / f"{name}.csv", index=False)


if __name__ == "__main__":
    main()
