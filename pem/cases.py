"""
cases.py - Builds the systems of Garces (2009) with wind power plants and the market scenarios
==============================================================================================
Each market scenario w = (d, point) combines a demand scenario d of Garces (weight delta_d)
with a vector of availability factors xi (weight w_point):  delta(w) = delta_d * w_point   (eq. 41).
The offer blocks of the wind buses get available power P_ib * xi_l and keep their original price.
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))

from bilevel_data import Scenario, load_system      # noqa: E402

from uncertainty import DATA                         # noqa: E402


def build_system(c, points, zero_price=False, Gamma=None, shed_mult=None):
    """c: dict from uncertainty.case(); points: list of (xi = [xi1, xi2], weight)."""
    base = load_system(DATA / c["file"])
    if c.get("exact_blocks"):
        base = exact_blocks(base)
    s = copy.deepcopy(base)
    if zero_price:
        s.gen = {k: (v[0], 0.0) if k[0] in c["buses"] else v for k, v in s.gen.items()}
    if Gamma is not None:
        s.Gamma = Gamma
    if shed_mult is not None:                 # load-shedding price = shed_mult x bid of the first block
        s.shed_mult = shed_mult
    s.scen = {}
    n = 0
    for d, e0 in base.scen.items():
        for xi, weight in points:
            n += 1
            avail = {(i, b): float(xi[c["buses"].index(i)]) for (i, b) in s.gen if i in c["buses"]}
            s.scen[n] = Scenario(n, e0.weight * weight, dict(e0.coef), set(e0.out), avail)
            s.scen[n].group = d
    return s


def exact_blocks(s):
    """RTS-24: blocks with the exact proportions of Garces (2009): offers 40/30/30 % and bids 80/10/10 %.
    The values printed in their Table VI are rounded and shift the welfare by +0.19 MEUR/year."""
    s = copy.deepcopy(s)
    for table, frac in ((s.gen, (0.4, 0.3, 0.3)), (s.dem, (0.8, 0.1, 0.1))):
        for bus in {k[0] for k in table}:
            tot = sum(table[(bus, b)][0] for b in (1, 2, 3))
            for b in (1, 2, 3):
                table[(bus, b)] = (tot * frac[b - 1], table[(bus, b)][1])
    return s


def deterministic():
    """xi = 1: the unmodified model of Garces (validation)."""
    return [([1.0, 1.0], 1.0)]
