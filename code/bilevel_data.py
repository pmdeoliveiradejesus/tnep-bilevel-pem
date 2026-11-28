"""
bilevel_data.py - Reader for the data workbooks of the bilevel model
====================================================================
Reads an Excel workbook with the sheets described in build_data.py and returns a
System object with all quantities in MW, EUR/MWh and 10^3 EUR.

Each corridor is expanded into individual circuits k (as in Garces et al., 2009):
  * n_existing circuits already built (x_k = 1, equation (3) of the paper)
  * n_max - n_existing candidate circuits (binary x_k, equation (4))
All circuits of a corridor are identical.

A scenario w has a weight delta(w), a demand factor per bus (multiplying all demand
blocks of that bus) and, optionally, the outage of an existing circuit.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd


@dataclass
class Circuit:
    k: int
    i: int                 # sending bus  o(k)
    j: int                 # receiving bus r(k)
    B: float               # susceptance [MW/rad] = Sbase / x
    fmax: float            # capacity [MW]
    cost: float            # investment cost [10^3 EUR]
    existing: bool
    corridor: str          # "i-j"
    kind: str = "ac"       # "ac" (DC power flow, Kirchhoff's voltage law) or "dc" (HVDC: controllable flow)


@dataclass
class Scenario:
    w: int
    weight: float
    coef: dict[int, float]                              # bus -> demand factor
    out: set[int] = field(default_factory=set)          # unavailable circuits
    avail: dict[tuple[int, int], float] = field(default_factory=dict)  # (bus, block) generation -> factor on Pmax
    group: int | None = None    # scenario "omega" it belongs to (for the CVaR); None = itself
    prob: float | None = None   # probability delta(omega) of the group


@dataclass
class System:
    name: str
    sbase: float
    buses: list[int]
    ref: int
    circ: dict[int, Circuit]
    gen: dict[tuple[int, int], tuple[float, float]]    # (bus, block) -> (Pmax, price)
    dem: dict[tuple[int, int], tuple[float, float]]    # (bus, block) -> (base Pmax, price)
    scen: dict[int, Scenario]
    sigma: float            # hours per year
    annuity: float          # capital recovery factor
    budget: float           # [10^3 EUR]
    M: float                # big-M of the angles (41)
    Gamma: float            # big-M of the duals (44)-(45)
    theta_max: float
    frac_dmin: float
    shed_mult: float
    wind_blocks: dict = field(default_factory=dict)   # (bus, block) -> wind factor of the bus
    demand_coef: float = 1.0
    beta: float = 0.0       # risk weight (CVaR); 0 = risk neutral
    alpha: float = 0.95     # CVaR confidence level

    # ---------- helpers ----------
    @property
    def candidates(self):
        return [k for k, c in self.circ.items() if not c.existing]

    def demand_buses(self):
        return sorted({j for j, _ in self.dem})

    def gmax(self, w, i, b):
        return self.gen[i, b][0] * self.scen[w].avail.get((i, b), 1.0)

    def dmax(self, w, j, h):
        return self.dem[j, h][0] * self.scen[w].coef.get(j, 1.0)

    def dmin(self, w, j):
        return self.frac_dmin * sum(self.dmax(w, jj, h) for jj, h in self.dem if jj == j)

    def rmax(self, w, j):
        return sum(self.dmax(w, jj, h) for jj, h in self.dem if jj == j)

    def cU(self, j):
        """load-shedding cost = multiplier x price of the first demand block of bus j"""
        return self.shed_mult * self.dem[j, 1][1]

    def active(self, w):
        return [k for k in self.circ if k not in self.scen[w].out]

    def corridors(self):
        return list(dict.fromkeys(c.corridor for c in self.circ.values()))

    def with_scenarios(self, scen: dict[int, Scenario]) -> "System":
        s = copy.copy(self)
        s.scen = scen
        return s


def load_system(path: str | Path) -> System:
    """Reads the workbook. Optional sheets (model of Heydari & Barforoushi):
      blocks  t, hours, level              blocks of the load duration curve
      wind    scenario, t, intensity       wind scenarios omega (equal probabilities)
    With 'blocks', each operating condition (t, omega) is a lower level with weight N_t * delta(omega);
    the demand of every bus is multiplied by demand_coef x level_t and the available power of each
    wind unit is intensity_{t,omega} x wind_factor x P_MW."""
    x = pd.read_excel(path, sheet_name=None)
    p = dict(zip(x["parameters"]["parameter"], x["parameters"]["value"]))
    sb = float(p["Sbase_MVA"])

    circ, k = {}, 0
    for r in x["lines"].itertuples():
        corridor = f"{int(r.from_bus)}-{int(r.to_bus)}"
        kind = str(getattr(r, "kind", "ac")).strip().lower() if not pd.isna(getattr(r, "kind", "ac")) else "ac"
        B = sb / r.x_pu if (not pd.isna(r.x_pu) and r.x_pu > 0) else 0.0
        for n in range(int(r.n_max)):
            k += 1
            circ[k] = Circuit(k, int(r.from_bus), int(r.to_bus), B, float(r.Pmax_MW),
                              float(r.cost_k), n < int(r.n_existing), corridor, kind)

    gen = {(int(r.bus), int(r.block)): (float(r.P_MW), float(r.price)) for r in x["generation"].itertuples()}
    dem = {(int(r.bus), int(r.block)): (float(r.P_MW), float(r.price)) for r in x["demand"].itertuples()}
    buses = sorted({c.i for c in circ.values()} | {c.j for c in circ.values()} | {i for i, _ in gen}
                   | {j for j, _ in dem})

    scen = {}
    if "blocks" in x:
        scen = _duration_conditions(x, p)
    else:
        coef = x["demand_coef"]
        for r in x["scenarios"].itertuples():
            w = int(r.scenario)
            cw = {int(b): float(c) for b, c in zip(coef.bus[coef.scenario == w], coef.coef[coef.scenario == w])}
            scen[w] = Scenario(w, float(r.weight), cw)
            cont = "" if pd.isna(r.contingency) else str(r.contingency).strip()
            if cont:
                scen[w].out = {outaged_circuit(circ, cont)}

    return System(name=str(p["name"]), sbase=sb, buses=buses, ref=int(p["ref_bus"]), circ=circ,
                  gen=gen, dem=dem, scen=scen, sigma=float(p["sigma_h"]), annuity=float(p["annuity_factor"]),
                  budget=float(p["budget_k"]), M=float(p["M_rad"]), Gamma=float(p["Gamma"]),
                  theta_max=float(p["theta_max_rad"]), frac_dmin=float(p["dmin_fraction"]),
                  shed_mult=float(p["shedding_mult"]),
                  beta=float(p.get("beta", 0) or 0), alpha=float(p.get("alpha", 0.95) or 0.95),
                  wind_blocks=_wind_blocks(x), demand_coef=float(p.get("demand_coef", 1.0)))


def _wind_blocks(x):
    g = x["generation"]
    if "wind" not in g:
        return {}
    g = g[g.wind == 1]
    return {(int(r.bus), int(r.block)): float(getattr(r, "wind_factor", 1.0)) for r in g.itertuples()}


def operating_conditions(s: "System", blocks, wind=None) -> dict[int, Scenario]:
    """Builds the operating conditions (lower levels) from:
       blocks: list of (hours, load level in pu of the peak)
       wind:   {t: [(probability, intensity), ...]} with t = 1..len(blocks); None = no wind
    Each condition has weight = hours x probability (with sigma = 1 the welfare is annual)."""
    scen, w = {}, 0
    for t, (hours, level) in enumerate(blocks, start=1):
        for o, (pr, it) in enumerate((wind or {}).get(t, [(1.0, 0.0)]), start=1):
            w += 1
            e = Scenario(w, hours * pr, {}, set(), {g: it * f for g, f in s.wind_blocks.items()}, group=o, prob=pr)
            e.coef = _SameForAll(s.demand_coef * level)
            e.t = t
            scen[w] = e
    return scen


def _duration_conditions(x, p) -> dict[int, Scenario]:
    bl = x["blocks"]
    coef = float(p.get("demand_coef", 1.0))
    wg = x["generation"]
    wg = wg[wg.get("wind", 0) == 1] if "wind" in wg else wg.iloc[0:0]
    fac = {(int(r.bus), int(r.block)): float(getattr(r, "wind_factor", 1.0)) for r in wg.itertuples()}
    if "wind" in x and len(fac):
        wi = x["wind"]
        omegas = sorted(wi.scenario.unique())
        inten = {(int(r.scenario), int(r.t)): float(r.intensity) for r in wi.itertuples()}
    else:
        omegas, inten = [1], {}
    prob = 1.0 / len(omegas)
    scen, w = {}, 0
    for o in omegas:
        for r in bl.itertuples():
            w += 1
            t = int(r.t)
            avail = {g: inten.get((o, t), 1.0) * f for g, f in fac.items()}
            scen[w] = Scenario(w, float(r.hours) * prob, {}, set(), avail, group=int(o), prob=prob)
            scen[w].coef = _SameForAll(coef * float(r.level))
            scen[w].t = t
    return scen


class _SameForAll(dict):
    """Demand factor equal for all buses."""
    def __init__(self, v):
        super().__init__()
        self.v = v

    def get(self, k, default=None):
        return self.v


def outaged_circuit(circ: dict[int, Circuit], corridor: str) -> int:
    """First existing circuit of corridor 'i-j' (the one taken out of service)."""
    i, j = (int(v) for v in corridor.split("-"))
    for k, c in circ.items():
        if c.existing and {c.i, c.j} == {i, j}:
            return k
    raise ValueError(f"corridor {corridor} has no existing circuits")
