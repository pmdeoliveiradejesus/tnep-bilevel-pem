"""
fast_eval.py - Fast exact evaluation of a FIXED expansion plan
===============================================================
For a fixed plan the bilevel structure disappears: each market clearing is an independent DC-OPF linear
program (constraints (6)-(19) of Garces et al. with x fixed). Instead of building one Pyomo LP with all the
scenarios (about 45-60 s per plan), this module builds the constraint matrix of one market clearing once per
plan and solves the scenarios one by one with HiGHS (scipy.optimize.linprog), changing only the bounds.
The result is identical to tnep_bilevel.solve_bilevel(s, mode="single", x_fixed=x) (checked in
check_fast_eval()), about 5-10 times faster, and also returns the expected energy not served.

Objective (M EUR/year):  sigma * sum_w delta(w) SW_w(x) / 1e6  -  annuity * investment / 1e3
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import lil_matrix, csr_matrix

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))
import tnep_bilevel as T                     # noqa: E402


class PlanLP:
    """Constraint matrix of one market clearing on the network defined by the plan x (dict k -> 0/1)."""

    def __init__(self, s, x):
        C = s.circ
        self.s = s
        self.K = [k for k in C if C[k].existing or x.get(k, 0)]
        self.G = list(s.gen)
        self.D = list(s.dem)
        self.J = s.demand_buses()
        self.N = list(s.buses)
        nG, nD, nJ, nK, nN = len(self.G), len(self.D), len(self.J), len(self.K), len(self.N)
        self.off = dict(g=0, d=nG, r=nG + nD, f=nG + nD + nJ, th=nG + nD + nJ + nK)
        self.nv = nG + nD + nJ + nK + nN
        bi = {n: i for i, n in enumerate(self.N)}
        o = self.off
        # equalities: nodal balance (6) and DC flow (7)/(41) of existing and built circuits
        Aeq = lil_matrix((nN + nK, self.nv))
        for a, (i, b) in enumerate(self.G):
            Aeq[bi[i], o["g"] + a] = 1.0
        for a, (j, h) in enumerate(self.D):
            Aeq[bi[j], o["d"] + a] = -1.0
        for a, j in enumerate(self.J):
            Aeq[bi[j], o["r"] + a] = 1.0
        for a, k in enumerate(self.K):
            c = C[k]
            Aeq[bi[c.i], o["f"] + a] -= 1.0
            Aeq[bi[c.j], o["f"] + a] += 1.0
            if c.kind == "dc":
                continue
            Aeq[nN + a, o["f"] + a] = 1.0
            Aeq[nN + a, o["th"] + bi[c.i]] = -c.B
            Aeq[nN + a, o["th"] + bi[c.j]] = c.B
        keep = [r for r in range(nN + nK) if Aeq.rows[r]]
        self.Aeq = csr_matrix(Aeq)[keep]
        self.beq = np.zeros(len(keep))
        # inequalities: minimum consumption (13):  -sum_h d_jh <= -dmin_j
        Aub = lil_matrix((nJ, self.nv))
        for a, (j, h) in enumerate(self.D):
            Aub[self.J.index(j), o["d"] + a] = -1.0
        self.Aub = csr_matrix(Aub)
        # objective: minimize -SW (EUR/h)
        cost = np.zeros(self.nv)
        for a, (i, b) in enumerate(self.G):
            cost[o["g"] + a] = s.gen[i, b][1]
        for a, (j, h) in enumerate(self.D):
            cost[o["d"] + a] = -s.dem[j, h][1]
        for a, j in enumerate(self.J):
            cost[o["r"] + a] = s.cU(j)
        self.cost = cost
        self.inv = sum(C[k].cost for k in s.candidates if x.get(k, 0))          # 10^3 EUR

    def solve_scenario(self, w):
        s, o = self.s, self.off
        lo, hi = np.zeros(self.nv), np.zeros(self.nv)
        for a, (i, b) in enumerate(self.G):
            hi[o["g"] + a] = s.gmax(w, i, b)
        for a, (j, h) in enumerate(self.D):
            hi[o["d"] + a] = s.dmax(w, j, h)
        for a, j in enumerate(self.J):
            hi[o["r"] + a] = s.rmax(w, j)
        for a, k in enumerate(self.K):
            lo[o["f"] + a], hi[o["f"] + a] = -s.circ[k].fmax, s.circ[k].fmax
        for a, n in enumerate(self.N):
            lo[o["th"] + a], hi[o["th"] + a] = (0.0, 0.0) if n == s.ref else (-s.theta_max, s.theta_max)
        bub = np.array([-s.dmin(w, j) for j in self.J])
        res = linprog(self.cost, A_ub=self.Aub, b_ub=bub, A_eq=self.Aeq, b_eq=self.beq,
                      bounds=np.c_[lo, hi], method="highs")
        if res.status != 0:
            raise RuntimeError(f"scenario {w}: {res.message}")
        shed = float(res.x[o["r"]:o["r"] + len(self.J)].sum())
        return -res.fun, shed


def evaluate(s, x):
    """Exact expected objective of the plan x over the scenarios of s (normally the exact joint distribution).
    Returns dict(obj, sw, inv, ens_MWh, t) with obj and sw in M EUR/year and ENS in MWh/year."""
    t0 = time.time()
    lp = PlanLP(s, x)
    sw = ens = 0.0
    for w, sc in s.scen.items():
        v, shed = lp.solve_scenario(w)
        sw += sc.weight * v
        ens += sc.weight * shed
    sw_M = sw * s.sigma / 1e6
    inv_M = lp.inv / 1e3
    return dict(obj=sw_M - s.annuity * inv_M, sw=sw_M, inv=inv_M, ens_MWh=ens * s.sigma, t=time.time() - t0)


def check_fast_eval(case_name="garver", r=0.0, plan="2-6 (2), 3-5, 4-6 (2)", solver="highs"):
    """Compares the fast evaluation with the Pyomo LP of tnep_bilevel (both must agree to 1e-6 relative)."""
    from cases import build_system
    from uncertainty import case, exact_joint
    T.SOLVER = solver
    c = case(case_name)
    s = build_system(c, exact_joint(c, r))
    x = T.x_from_plan(s, plan)
    a = evaluate(s, x)
    t = time.time()
    b = T.solve_bilevel(s, mode="single", x_fixed=x)
    print(f"fast: obj={a['obj']:.6f} ({a['t']:.1f} s)   pyomo: obj={b['objective']:.6f} ({time.time() - t:.1f} s)")
    assert abs(a["obj"] - b["objective"]) <= 1e-6 * max(1.0, abs(b["objective"])), "fast evaluation differs"
    return a, b


if __name__ == "__main__":
    check_fast_eval()
