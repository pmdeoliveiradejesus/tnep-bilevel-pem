"""
local_search.py - Local search around the best plans found, scored with the exact evaluation
=============================================================================================
Collects every plan selected by any method (deterministic, PEM, Gauss-Hermite, Monte Carlo, exact) for one
case and correlation in results/, evaluates them exactly (fast_eval), and runs a best-improvement local
search from the best K of them. Neighbourhood of a plan (within the budget and the three circuits per
corridor): add one circuit, remove one circuit, or move one circuit to another corridor (swap).
The result is a stronger reference plan x* for the regret when the exact stochastic optimum is not available,
and a check of whether the best plan found is a local optimum.

Usage (from pem/):
  python local_search.py --case rts24 --r -0.5
  python local_search.py --case garver --r -0.5 --zero-price
"""
import argparse
import json
import re
import time
from pathlib import Path

from cases import build_system
from fast_eval import evaluate
import tnep_bilevel as T
from uncertainty import case, exact_joint

RES = Path(__file__).resolve().parent.parent / "results"


def collect_plans(case_name, r, zero_price, vtag=""):
    """Plans recorded in results/**/bilevel_<case>_r<r>*.json (zero price: files with 'zp' in the name)."""
    pat = re.compile(re.escape(f"bilevel_{case_name}_r{r:+.2f}") + r".*\.json$")
    plans = set()
    for f in RES.rglob("*.json"):
        if not pat.search(f.name) or (("zp" in f.name) != zero_price):
            continue
        if (vtag and vtag not in f.name) or (not vtag and "_voll" in f.name):
            continue
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        for row in d.get("rows", []):
            if row.get("plan") is not None:
                plans.add(row["plan"])
        plans.update(d.get("evaluation", {}).keys())
    return sorted(plans)


def neighbours(s, plan):
    cost, cap = {}, {}
    for k in s.candidates:
        c = s.circ[k].corridor
        cost[c] = s.circ[k].cost
        cap[c] = cap.get(c, 0) + 1
    inv = lambda p: sum(cost[c] * n for c, n in p.items())
    ok = lambda p: all(0 <= n <= cap[c] for c, n in p.items()) and inv(p) <= s.budget + 1e-6
    clean = lambda p: T.plan_text({k: v for k, v in p.items() if v})
    out = set()
    for c in cap:                                   # add one circuit
        p = dict(plan); p[c] = p.get(c, 0) + 1
        if ok(p):
            out.add(clean(p))
    for c in [c for c, n in plan.items() if n]:     # remove one circuit, or move it to another corridor
        q = dict(plan); q[c] -= 1
        out.add(clean(q))
        for d in cap:
            if d != c:
                p = dict(q); p[d] = p.get(d, 0) + 1
                if ok(p):
                    out.add(clean(p))
    out.discard(clean(plan))
    return sorted(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="garver", choices=["garver", "rts24"])
    ap.add_argument("--r", type=float, default=0.0)
    ap.add_argument("--zero-price", action="store_true")
    ap.add_argument("--starts", type=int, default=3, help="number of best plans used as starting points")
    ap.add_argument("--max-iter", type=int, default=10)
    ap.add_argument("--suffix", default="_rev_ls")
    ap.add_argument("--shed-mult", type=float, default=None, help="load-shedding price / bid of the first block")
    ap.add_argument("--vtag", default="", help="only plans from result files whose name contains this tag")
    ap.add_argument("--from-det", action="store_true", help="ablation: start only from the deterministic plan")
    a = ap.parse_args()
    c = case(a.case)
    sJ = build_system(c, exact_joint(c, a.r), zero_price=a.zero_price, shed_mult=a.shed_mult)
    t0 = time.time()
    cache = {}

    def F(plan):
        if plan not in cache:
            e = evaluate(sJ, T.x_from_plan(sJ, plan))
            cache[plan] = e
            print(f"  eval {plan:50s} obj={e['obj']:12.3f} ENS={e['ens_MWh']:10.0f} MWh  ({e['t']:.1f} s)", flush=True)
        return cache[plan]["obj"]

    cand = collect_plans(a.case, a.r, a.zero_price, a.vtag)
    if a.from_det:                                   # ablation: deterministic plan + local search only
        from cases import deterministic
        sd = build_system(c, deterministic(), zero_price=a.zero_price, shed_mult=a.shed_mult)
        cand = [T.solve_bilevel(sd, mode="single")["plan_text"]]
        a.starts = 1
    print(f"{a.case} r={a.r:+.2f}{' zero price' if a.zero_price else ''}: {len(cand)} plans found in results/", flush=True)
    for p in cand:
        F(p)
    starts = sorted(cand, key=F, reverse=True)[:a.starts]
    paths = []
    for p0 in starts:
        p, path = p0, [p0]
        for it in range(a.max_iter):
            nb = neighbours(sJ, T._read_plan(p))
            print(f"start {p0!r} iter {it + 1}: {len(nb)} neighbours of {p!r}", flush=True)
            best = max(nb, key=F) if nb else p
            if F(best) > F(p) + 1e-6:
                p = best
                path.append(p)
            else:
                break
        paths.append(dict(start=p0, end=p, path=path, obj_start=F(p0), obj_end=F(p), local_optimum_at_start=(p == p0)))
    best = max(cache, key=lambda k: cache[k]["obj"])
    best_found = starts[0]
    out = dict(case=a.case, r=a.r, zero_price=a.zero_price, candidates=cand, starts=starts, paths=paths,
               best_plan=best, best_obj=cache[best]["obj"],
               best_found_by_methods=best_found, best_found_obj=cache[best_found]["obj"],
               improvement=cache[best]["obj"] - cache[best_found]["obj"],
               evaluated=len(cache), time_s=time.time() - t0,
               evaluation={k: dict(obj=v["obj"], sw=v["sw"], inv=v["inv"], ens_MWh=v["ens_MWh"]) for k, v in cache.items()})
    name = f"localsearch_{a.case}_r{a.r:+.2f}{'_zp' if a.zero_price else ''}{a.vtag}{a.suffix}.json"
    (RES / name).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"best plan: {best} obj={cache[best]['obj']:.3f}; best found by the methods: {best_found} "
          f"obj={cache[best_found]['obj']:.3f}; improvement {out['improvement']:.3f}; {len(cache)} plans evaluated "
          f"in {out['time_s']:.0f} s", flush=True)


if __name__ == "__main__":
    main()
