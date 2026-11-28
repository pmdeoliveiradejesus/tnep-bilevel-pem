"""
tnep_bilevel.py - Bilevel TEP of Garces, Conejo, Garcia-Bertrand and Romero (2009)
==================================================================================
Upper level (planner):
    max  sigma sum_w delta(w) SW(w)  -  sum_k c_k x_k                        (1)
    s.t. sum_k c_k x_k <= c_max (2),  x_k = 1 existing (3),  x_k in {0,1} (4)
Lower level (one market clearing per scenario w):
    SW(w) = max sum lambdaD d - sum lambdaG g - sum cU r                     (5)
    s.t. nodal balance (6), DC flow f = B x dtheta (7), limits (8)-(19)

Reformulation (Section II-C/D of the paper): each lower level is an LP, so it is
replaced by its primal and dual constraints and the strong-duality equality.
The products x_k*dtheta (7) and x_k*phi_k (26)-(27) are linearized with big-M:
    (40)-(41) with M     and     (42)-(45) with Gamma.
The result is a MILP.

Modes of solve_bilevel():
  mode="mpec"    MILP of the paper (primal + dual + strong duality).
  mode="single"  Equivalent single-level problem (Section II-B): since the objectives of both
                 levels "point in the same direction", it suffices to maximize (1) subject to the
                 primal constraints. Valid only if all scenario weights are non-negative.
x_fixed={k: 0/1} fixes the plan -> market clearing (LP) to evaluate the welfare.

solve_cost_min(): cost-minimization approach of the paper (investment + load shedding,
one scenario at a time).

Units: power in MW, prices in EUR/MWh, line costs in 10^3 EUR.
The objective is expressed in MEUR/year: sigma*SW/1e6 - annuity*cost*1e3/1e6.
"""
from __future__ import annotations

import time

import pyomo.environ as pe

from bilevel_data import System

# ---------------------------------------------------------------------------
# Solver: Gurobi if a full licence is available; otherwise HiGHS (free)
# ---------------------------------------------------------------------------
SOLVER = "auto"          # "auto" | "gurobi" | "highs"


class SolverError(RuntimeError):
    """The solver ended without an optimum (infeasible, unbounded, error) or without a feasible solution."""


def _is_gurobi_limit(e):
    """Gurobi errors that justify switching to HiGHS: missing licence or size-limited licence."""
    txt = f"{type(e).__module__} {e}".lower()
    return any(c in txt for c in ("size-limited", "license", "licence", "no executable", "not available",
                                  "gurobipy", "no module"))


def solve(m, solver=None, time_limit=None, gap=1e-6, log=False):
    """Solves m with Gurobi (gurobi_direct) or HiGHS (appsi_highs).
    In "auto" mode, HiGHS is used only if Gurobi fails because of its licence or model size; any other
    error is raised. Stores in m: _solver, _time, _status ("optimal" or "maxTimeLimit") and _gap (final
    relative gap). Raises SolverError if the run does not end at an optimum, unless it reached the time
    limit with a feasible solution (the gap is then reported)."""
    solver = solver or SOLVER
    order = ["gurobi", "highs"] if solver == "auto" else [solver]
    for i, name in enumerate(order):
        try:
            if name == "gurobi":
                opt = pe.SolverFactory("gurobi_direct")
                opt.options["MIPGap"] = gap
                if time_limit:
                    opt.options["TimeLimit"] = time_limit
                if not log:
                    opt.options["OutputFlag"] = 0
            else:
                opt = pe.SolverFactory("appsi_highs")
                opt.config.mip_gap = gap
                if time_limit:
                    opt.config.time_limit = time_limit
                opt.config.stream_solver = log
            t0 = time.time()
            res = opt.solve(m, load_solutions=False)
            dt = time.time() - t0
        except Exception as e:
            if name == "gurobi" and i + 1 < len(order) and _is_gurobi_limit(e):
                continue
            raise
        status = str(res.solver.termination_condition)
        if status not in ("optimal", "maxTimeLimit"):
            raise SolverError(f"{name}: ended with status '{status}'")
        try:
            if name == "gurobi":
                m.solutions.load_from(res)
            else:
                opt.load_vars()
        except Exception as e:
            raise SolverError(f"{name}: no feasible solution ({status})") from e
        lb, ub = res.problem.lower_bound, res.problem.upper_bound
        try:
            g = abs(ub - lb) / max(1e-9, abs(ub), abs(lb))
        except TypeError:
            g = float("nan")
        m._solver, m._time, m._status, m._gap = name, dt, status, g
        if status != "optimal":
            print(f"    [warning] {name} reached the time limit: gap {g:.2%}", flush=True)
        return res
    raise SolverError("no solver available")


# ---------------------------------------------------------------------------
# Primal constraints of the lower levels (6)-(19), common to all modes
# ---------------------------------------------------------------------------
def _primal(m, s: System, W):
    C = s.circ
    m.W = pe.Set(initialize=W)
    m.WK = pe.Set(dimen=2, initialize=[(w, k) for w in W for k in s.active(w)])
    m.WG = pe.Set(dimen=3, initialize=[(w, i, b) for w in W for (i, b) in s.gen])
    m.WD = pe.Set(dimen=3, initialize=[(w, j, h) for w in W for (j, h) in s.dem])
    m.WJ = pe.Set(dimen=2, initialize=[(w, j) for w in W for j in s.demand_buses()])
    m.WS = pe.Set(dimen=2, initialize=[(w, n) for w in W for n in s.buses])

    m.g = pe.Var(m.WG, bounds=lambda m, w, i, b: (0, s.gmax(w, i, b)))                 # (10),(17)
    m.d = pe.Var(m.WD, bounds=lambda m, w, j, h: (0, s.dmax(w, j, h)))                  # (11),(19)
    m.r = pe.Var(m.WJ, bounds=lambda m, w, j: (0, s.rmax(w, j)))                        # (12),(18)
    m.f = pe.Var(m.WK, bounds=lambda m, w, k: (-C[k].fmax, C[k].fmax))                 # (8)-(9)
    m.th = pe.Var(m.WS, bounds=(-s.theta_max, s.theta_max))                            # (14)-(15)
    for w in W:
        m.th[w, s.ref].fix(0.0)                                                         # (16)

    def bal(m, w, n):                                                                   # (6)
        return (sum(m.g[w, i, b] for (i, b) in s.gen if i == n)
                - sum(m.f[w, k] for k in s.active(w) if C[k].i == n)
                + sum(m.f[w, k] for k in s.active(w) if C[k].j == n)
                + (m.r[w, n] if n in s.demand_buses() else 0)
                == sum(m.d[w, j, h] for (j, h) in s.dem if j == n))
    m.bal = pe.Constraint(m.WS, rule=bal)

    m.dmin = pe.Constraint(m.WJ, rule=lambda m, w, j:                                  # (13)
                           sum(m.d[w, j, h] for (jj, h) in s.dem if jj == j) >= s.dmin(w, j))

    def flow_existing(m, w, k):                                                         # (7) existing circuits
        c = C[k]
        if not c.existing or c.kind == "dc":      # HVDC: the flow does not depend on the angles
            return pe.Constraint.Skip
        return m.f[w, k] == c.B * (m.th[w, c.i] - m.th[w, c.j])
    m.flow = pe.Constraint(m.WK, rule=flow_existing)

    def cap_x(m, w, k, side):                                                           # (40)
        if C[k].existing:
            return pe.Constraint.Skip
        e = m.f[w, k] - C[k].fmax * m.x[k] if side > 0 else -m.f[w, k] - C[k].fmax * m.x[k]
        return e <= 0
    m.cap_x = pe.Constraint(m.WK, [1, -1], rule=cap_x)

    def disj(m, w, k, side):                                                            # (41)
        c = C[k]
        if c.existing or c.kind == "dc":
            return pe.Constraint.Skip
        e = m.f[w, k] / c.B - (m.th[w, c.i] - m.th[w, c.j])
        return (e if side > 0 else -e) <= s.M * (1 - m.x[k])
    m.disj = pe.Constraint(m.WK, [1, -1], rule=disj)


def _welfare(m, s: System, w):
    """SW(w) in EUR/h, equation (5)."""
    return (sum(s.dem[j, h][1] * m.d[w, j, h] for (j, h) in s.dem)
            - sum(s.gen[i, b][1] * m.g[w, i, b] for (i, b) in s.gen)
            - sum(s.cU(j) * m.r[w, j] for j in s.demand_buses()))


# ---------------------------------------------------------------------------
# Dual constraints (22)-(34) and strong duality (35), linearized (42)-(45)
# ---------------------------------------------------------------------------
def _dual(m, s: System, W, Gamma):
    C = s.circ
    nr = [n for n in s.buses if n != s.ref]
    m.WSnr = pe.Set(dimen=2, initialize=[(w, n) for w in W for n in nr])
    m.lam = pe.Var(m.WS)                                       # lambda_s(w)   (28) free
    m.phi = pe.Var(m.WK)                                       # phi_k(w)      (29) free
    m.phimax = pe.Var(m.WK, within=pe.NonNegativeReals)        # phi^max >= 0
    m.phimin = pe.Var(m.WK, within=pe.NonPositiveReals)        # phi^min <= 0
    m.vphi = pe.Var(m.WG, within=pe.NonNegativeReals)          # varphi^max_ib >= 0  (30)
    m.beta = pe.Var(m.WD, within=pe.NonNegativeReals)          # beta^max_jh >= 0    (31)
    m.alpha = pe.Var(m.WJ, within=pe.NonNegativeReals)         # alpha^max_j >= 0    (32)
    m.rho = pe.Var(m.WJ, within=pe.NonPositiveReals)           # rho_j <= 0          (32)
    m.ximax = pe.Var(m.WSnr, within=pe.NonNegativeReals)       # xi^max >= 0         (33)
    m.ximin = pe.Var(m.WSnr, within=pe.NonPositiveReals)       # xi^min <= 0         (33)
    m.z = pe.Var(m.WK)                                         # z = x_k phi_k

    # In the convention of the paper, lambda_s = -(nodal marginal price).
    m.d_g = pe.Constraint(m.WG, rule=lambda m, w, i, b:                                  # (22)
                          m.lam[w, i] + m.vphi[w, i, b] >= -s.gen[i, b][1])
    m.d_d = pe.Constraint(m.WD, rule=lambda m, w, j, h:                                  # (23)
                          -m.lam[w, j] + m.beta[w, j, h] + m.rho[w, j] >= s.dem[j, h][1])
    m.d_r = pe.Constraint(m.WJ, rule=lambda m, w, j:                                     # (24)
                          m.lam[w, j] + m.alpha[w, j] >= -s.cU(j))

    def d_f(m, w, k):                                                                    # (25)
        e = -m.lam[w, C[k].i] + m.lam[w, C[k].j] + m.phi[w, k]
        if C[k].kind == "dc":       # HVDC (Heydari): f = x*f^a, the limits apply to f^a
            return e == 0
        return e + m.phimax[w, k] + m.phimin[w, k] == 0
    m.d_f = pe.Constraint(m.WK, rule=d_f)
    m.d_fa = pe.Constraint(m.WK, rule=lambda m, w, k: (                                  # (64) Heydari
        -m.z[w, k] + m.phimax[w, k] + m.phimin[w, k] == 0) if C[k].kind == "dc" else pe.Constraint.Skip)

    def d_th(m, w, n):                                                                   # (42)
        ac = [k for k in s.active(w) if C[k].kind == "ac"]
        return (-sum(C[k].B * m.z[w, k] for k in ac if C[k].i == n)
                + sum(C[k].B * m.z[w, k] for k in ac if C[k].j == n)
                + m.ximax[w, n] + m.ximin[w, n] == 0)
    m.d_th = pe.Constraint(m.WSnr, rule=d_th)
    # (43) for the reference bus: chi_s is free, so the constraint always holds.

    def lin_z(m, w, k, which):                                                           # (44)-(45)
        if C[k].existing:
            return m.z[w, k] == m.phi[w, k] if which == 0 else pe.Constraint.Skip
        x = m.x[k]
        return {0: m.z[w, k] <= Gamma * x, 1: -m.z[w, k] <= Gamma * x,
                2: m.phi[w, k] - m.z[w, k] <= Gamma * (1 - x),
                3: -(m.phi[w, k] - m.z[w, k]) <= Gamma * (1 - x)}[which]
    m.lin_z = pe.Constraint(m.WK, [0, 1, 2, 3], rule=lin_z)

    def strong_duality(m, w):                                                            # (35)
        dual = (sum((m.phimax[w, k] - m.phimin[w, k]) * C[k].fmax for k in s.active(w))
                + sum(m.vphi[w, i, b] * s.gmax(w, i, b) for (i, b) in s.gen)
                + sum(m.beta[w, j, h] * s.dmax(w, j, h) for (j, h) in s.dem)
                + sum(m.alpha[w, j] * s.rmax(w, j) + m.rho[w, j] * s.dmin(w, j) for j in s.demand_buses())
                + sum(s.theta_max * (m.ximax[w, n] - m.ximin[w, n]) for n in nr))
        return _welfare(m, s, w) == dual
    m.strong_duality = pe.Constraint(m.W, rule=strong_duality)


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
def _investment(m, s):
    return sum(s.circ[k].cost * m.x[k] for k in s.candidates)          # 10^3 EUR


def _investment_variables(m, s, x_fixed=None, symmetry=True):
    m.K1 = pe.Set(initialize=s.candidates)
    m.x = pe.Var(m.K1, within=pe.Binary)
    if x_fixed is not None:
        for k in s.candidates:
            m.x[k].fix(round(x_fixed.get(k, 0)))
    elif symmetry:   # circuits of a corridor are identical: they are built in order
        pairs = []
        for corr in s.corridors():
            ks = [k for k in s.candidates if s.circ[k].corridor == corr]
            pairs += list(zip(ks[:-1], ks[1:]))
        m.symmetry = pe.Constraint(pairs, rule=lambda m, a, b: m.x[a] >= m.x[b])
    m.budget = pe.Constraint(expr=_investment(m, s) <= s.budget)         # (2)


def solve_bilevel(s: System, mode="mpec", x_fixed=None, Gamma=None, solver=None, time_limit=None,
                  gap=1e-6, log=False, tie_break=False):
    """Returns a dict with the plan, the investment and the welfare.
    tie_break=True: second pass that, with the objective fixed at its optimum (relative tolerance 1e-6),
    minimizes the investment, so that the reported plan does not depend on the solver when there are
    alternative optima."""
    W = list(s.scen)
    m = pe.ConcreteModel(s.name)
    _investment_variables(m, s, x_fixed)
    _primal(m, s, W)
    if mode == "mpec":
        _dual(m, s, W, s.Gamma if Gamma is None else Gamma)
    sw_annual = sum(s.scen[w].weight * _welfare(m, s, w) for w in W) * s.sigma / 1e6      # MEUR
    inv_annual = s.annuity * _investment(m, s) / 1e3                                     # MEUR
    m.obj = pe.Objective(expr=sw_annual - inv_annual + _cvar(m, s, W, inv_annual), sense=pe.maximize)   # (1)
    res = solve(m, solver, time_limit, gap, log)
    if tie_break and x_fixed is None:
        z, t1 = pe.value(m.obj), m._time
        m.fix_obj = pe.Constraint(expr=m.obj.expr >= z - 1e-6 * max(1.0, abs(z)))
        m.obj.deactivate()
        m.obj_inv = pe.Objective(expr=_investment(m, s), sense=pe.minimize)
        res = solve(m, solver, time_limit, gap, log)
        m.obj_inv.deactivate()
        m.obj.activate()
        m._time += t1
    return _result(m, s, W, res, mode)


def groups(s: System, W):
    """{omega: [conditions w]} - in Heydari each omega groups its blocks of the duration curve."""
    g = {}
    for w in W:
        g.setdefault(s.scen[w].group if s.scen[w].group is not None else w, []).append(w)
    return g


def _cvar(m, s: System, W, inv_annual):
    """Risk term of Heydari (1)-(2) and (8): beta [eta - 1/(1-alpha) sum_omega delta(omega) S(omega)], in MEUR (or M$)."""
    if not s.beta:
        return 0
    G = groups(s, W)
    for o, ws in G.items():   # the CVaR requires each omega to have the same probability in all blocks
        ps = {round(s.scen[w].prob if s.scen[w].prob is not None else -1, 12) for w in ws}
        assert len(ps) == 1, f"CVaR: scenario omega={o} has different probabilities per block ({ps}); " \
                             "this is not valid with representations such as the PEM"
    prob = {o: (s.scen[ws[0]].prob if s.scen[ws[0]].prob is not None else s.scen[ws[0]].weight)
            for o, ws in G.items()}
    m.eta = pe.Var()
    m.S = pe.Var(list(G), within=pe.NonNegativeReals)

    # profit of scenario omega: annual welfare of its blocks - annualized investment
    def profit(o):
        return sum(s.scen[w].weight / prob[o] * _welfare(m, s, w) for w in G[o]) * s.sigma / 1e6 - inv_annual
    m.risk = pe.Constraint(list(G), rule=lambda m, o: m.eta - profit(o) <= m.S[o])    # (2)
    m._profit = profit
    return s.beta * (m.eta - sum(prob[o] * m.S[o] for o in G) / (1 - s.alpha))


def solve_cost_min(s: System, w: int, x_fixed=None, solver=None, time_limit=None, gap=1e-6, log=False):
    """Cost minimization for scenario w: min annualized investment + annual load-shedding cost,
    subject to (2)-(4) and (6)-(19)."""
    m = pe.ConcreteModel(f"{s.name} cost-min w={w}")
    _investment_variables(m, s, x_fixed)
    _primal(m, s, [w])
    shedding = s.sigma * sum(s.cU(j) * m.r[w, j] for j in s.demand_buses()) / 1e6
    m.obj = pe.Objective(expr=s.annuity * _investment(m, s) / 1e3 + shedding, sense=pe.minimize)
    res = solve(m, solver, time_limit, gap, log)
    return _result(m, s, [w], res, "cost_min")


def all_cost_min_optima(s: System, w: int, max_n=20, tol=1e-6, solver=None):
    """Enumerates all optimal cost-minimization plans of scenario w with no-good cuts
    (each plan found is excluded and the model is solved again until the cost increases).
    Since the circuits of a corridor are ordered (symmetry), each plan appears only once."""
    m = pe.ConcreteModel(f"{s.name} cost-min w={w} (enumeration)")
    _investment_variables(m, s)
    _primal(m, s, [w])
    shedding = s.sigma * sum(s.cU(j) * m.r[w, j] for j in s.demand_buses()) / 1e6
    m.obj = pe.Objective(expr=s.annuity * _investment(m, s) / 1e3 + shedding, sense=pe.minimize)
    m.cuts = pe.ConstraintList()
    out, best = [], None
    while len(out) < max_n:
        try:
            res = solve(m, solver)
        except SolverError:
            break
        v = pe.value(m.obj)
        if best is None:
            best = v
        if v > best + tol * max(1.0, abs(best)):
            break
        out.append(_result(m, s, [w], res, "cost_min"))
        on = [k for k in s.candidates if out[-1]["x"][k]]
        m.cuts.add(sum(1 - m.x[k] for k in on) + sum(m.x[k] for k in s.candidates if k not in on) >= 1)
    return out


def _result(m, s, W, res, mode):
    x = {k: (round(pe.value(m.x[k])) if m.x[k].value is not None else 0) for k in s.candidates}
    plan_ac, plan_dc = {}, {}
    for k, v in x.items():
        if v:
            d = plan_dc if s.circ[k].kind == "dc" else plan_ac
            d[s.circ[k].corridor] = d.get(s.circ[k].corridor, 0) + 1
    sw = {w: pe.value(_welfare(m, s, w)) * s.sigma / 1e6 for w in W}
    out = dict(mode=mode, x=x, plan=plan_ac, plan_ac=plan_ac, plan_dc=plan_dc,
               plan_text=plan_text(plan_ac), plan_text_dc=plan_text(plan_dc) if plan_dc else "-",
               investment_M=sum(s.circ[k].cost for k, v in x.items() if v) / 1e3,
               sw_M=sw, sw_mean_M=sum(s.scen[w].weight * sw[w] for w in W),
               shedding_MW={w: sum(pe.value(m.r[w, j]) for j in s.demand_buses()) for w in W},
               objective=pe.value(m.obj), solver=m._solver, time_s=m._time,
               status=m._status, gap=m._gap)
    if hasattr(m, "eta"):
        out["cvar_M"] = pe.value(m.eta) - sum(
            (s.scen[ws[0]].prob or 0) * pe.value(m.S[o]) for o, ws in groups(s, W).items()) / (1 - s.alpha)
    if mode == "mpec":
        out["lmp"] = {(w, n): -pe.value(m.lam[w, n]) for (w, n) in m.WS}
    out["flows"] = {(w, k): pe.value(m.f[w, k]) for (w, k) in m.WK}
    out["gen"] = {(w, i, b): pe.value(m.g[w, i, b]) for (w, i, b) in m.WG}
    out["dem"] = {(w, j, h): pe.value(m.d[w, j, h]) for (w, j, h) in m.WD}
    return out


def _read_plan(text):
    plan = {}
    for part in (text or "").split(","):
        part = part.strip()
        if not part or part in ("-", "—"):
            continue
        n = int(part.split("(")[1].rstrip(")")) if "(" in part else 1
        plan[part.split(" ")[0]] = n
    return plan


def x_from_plan(s: System, text: str, text_dc: str = "") -> dict[int, int]:
    """'2-3, 4-6 (3)' -> {k: 0/1} over the HVAC candidate circuits (in order within each corridor);
    text_dc gives, in the same format, the HVDC circuits."""
    plan = {"ac": _read_plan(text), "dc": _read_plan(text_dc)}
    x, used = {}, {}
    for k in s.candidates:
        c, tp = s.circ[k].corridor, s.circ[k].kind
        used[c, tp] = used.get((c, tp), 0) + 1
        x[k] = int(used[c, tp] <= plan[tp].get(c, 0))
    return x


def plan_text(plan: dict) -> str:
    def key(c):
        a, b = c.split("-")
        return int(a), int(b)
    return ", ".join(f"{c}" + (f" ({n})" if n > 1 else "") for c, n in sorted(plan.items(), key=lambda t: key(t[0])))
