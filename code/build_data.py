"""
build_data.py - Builds the data workbooks (Excel) of the bilevel model
======================================================================
Single source of the market and network data: Garces, Conejo, Garcia-Bertrand and Romero (2009),
"A Bilevel Approach to Transmission Expansion Planning Within a Market Environment",
IEEE Trans. Power Syst. 24(3), Tables I-III and VI-VII, and the PhD thesis of Garces
(UNESP, 2010), Table A.3 (lines of the IEEE RTS).

Writes in ../data/:
  garver6_bilevel.xlsx       Garver 6-bus system: 3 demand scenarios (Table III)
  ieee24_bilevel.xlsx        IEEE RTS 24-bus system: 3 demand scenarios (Table VII)
  heydari_garver_case2.xlsx  Garver with wind (Heydari & Barforoushi, 2024); only its wind
                             duration data are used, to obtain the wind distribution of Garver

Sheets of each workbook (same format for any system):
  parameters   name, Sbase_MVA, ref_bus, sigma_h, annuity_factor, budget_k,
               M_rad, Gamma, theta_max_rad, dmin_fraction, shedding_mult
  lines        from_bus, to_bus, x_pu, Pmax_MW, cost_k (per circuit), n_existing, n_max
  generation   bus, block, P_MW, price
  demand       bus, block, P_MW, price
  scenarios    scenario, weight, contingency ("i-j" = an existing circuit is out; empty = none)
  demand_coef  scenario, bus, coef   (factor multiplying the demand blocks)
"""
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"


def _blocks(table):
    rows = []
    for bus, (size, price) in table.items():
        for h, (p, c) in enumerate(zip(size, price), start=1):
            rows.append(dict(bus=bus, block=h, P_MW=p, price=c))
    return pd.DataFrame(rows)


def _coef(scenario_coefs, buses):
    """scenario_coefs: {w: {bus: coef}} (buses not listed -> 1)."""
    return pd.DataFrame([dict(scenario=w, bus=b, coef=c.get(b, 1.0))
                         for w, c in scenario_coefs.items() for b in buses])


def _save(file, par, lines, gen, dem, scen, coef):
    with pd.ExcelWriter(DATA / file) as xw:
        pd.DataFrame(list(par.items()), columns=["parameter", "value"]).to_excel(xw, sheet_name="parameters", index=False)
        lines.to_excel(xw, sheet_name="lines", index=False)
        gen.to_excel(xw, sheet_name="generation", index=False)
        dem.to_excel(xw, sheet_name="demand", index=False)
        scen.to_excel(xw, sheet_name="scenarios", index=False)
        coef.to_excel(xw, sheet_name="demand_coef", index=False)
    print("written", DATA / file)


COMMON_PARAMS = dict(Sbase_MVA=100, sigma_h=8760, annuity_factor=0.10, M_rad=1000, Gamma=1000,
                     theta_max_rad=3.14159265, dmin_fraction=0.90, shedding_mult=100)


# ---------------------------------------------------------------------------
# Garver 6-bus system (Tables I, II and III)
# ---------------------------------------------------------------------------
def garver():
    table1 = [  # from, to, x, Pmax, cost [10^3 EUR]
        (1, 2, 0.40, 100, 7723.20), (1, 3, 0.38, 100, 7337.04), (1, 4, 0.60, 80, 11584.80),
        (1, 5, 0.20, 100, 3861.60), (1, 6, 0.68, 70, 13129.44), (2, 3, 0.20, 100, 3861.60),
        (2, 4, 0.40, 100, 7723.20), (2, 5, 0.31, 100, 5985.48), (2, 6, 0.30, 100, 5792.40),
        (3, 4, 0.59, 82, 11391.72), (3, 5, 0.20, 100, 3861.60), (3, 6, 0.48, 100, 9267.84),
        (4, 5, 0.63, 75, 12164.04), (4, 6, 0.30, 100, 5792.40), (5, 6, 0.61, 78, 11777.88)]
    existing = {(1, 2), (1, 4), (1, 5), (2, 3), (2, 4), (3, 5)}       # base network of Garver (Fig. 1)
    lines = pd.DataFrame([dict(from_bus=i, to_bus=j, x_pu=x, Pmax_MW=p, cost_k=c,
                               n_existing=int((i, j) in existing), n_max=3)
                          for i, j, x, p, c in table1])
    gen = _blocks({1: ([60, 45, 45], [60, 65, 68]),
                   3: ([144, 108, 108], [65, 68, 70]),
                   6: ([240, 180, 180], [70, 75, 80])})
    dem = _blocks({1: ([72, 4, 4], [112.5, 82, 80]),
                   2: ([216, 12, 12], [115, 75, 72]),
                   3: ([36, 2, 2], [120, 80, 70]),
                   4: ([144, 8, 8], [110, 85, 75]),
                   5: ([216, 12, 12], [112, 80, 76])})
    buses = range(1, 7)
    coefs = {1: {}, 2: {2: 1.2, 5: 1.2}, 3: {1: 1.4, 4: 1.4}}
    par = dict(name="Garver 6-bus - bilevel (Garces et al., 2009)", ref_bus=1,
               budget_k=30000, **COMMON_PARAMS)
    scen = pd.DataFrame(dict(scenario=[1, 2, 3], weight=[0.50, 0.25, 0.25], contingency=["", "", ""]))
    _save("garver6_bilevel.xlsx", par, lines, gen, dem, scen, _coef(coefs, buses))


# ---------------------------------------------------------------------------
# IEEE RTS 24-bus system (thesis Table A.3; paper Tables VI and VII)
# ---------------------------------------------------------------------------
RTS_LINES = [  # from, to, Pmax, x, cost [10^3 EUR], n existing
    (1, 2, 175, 0.0139, 337.89, 1), (1, 3, 175, 0.2112, 6194.65, 1), (1, 5, 175, 0.0845, 2477.86, 1),
    (2, 4, 175, 0.1267, 3716.79, 1), (2, 6, 175, 0.1920, 5631.50, 1), (3, 9, 175, 0.1190, 3491.53, 1),
    (3, 24, 400, 0.0839, 9654.00, 1), (4, 9, 175, 0.1037, 3041.01, 1), (5, 10, 175, 0.0883, 2590.49, 1),
    (6, 10, 175, 0.0605, 1802.08, 1), (7, 8, 175, 0.0614, 1802.08, 1), (8, 9, 175, 0.1651, 4843.09, 1),
    (8, 10, 175, 0.1651, 4843.09, 1), (9, 11, 400, 0.0839, 9654.00, 1), (9, 12, 400, 0.0839, 9654.00, 1),
    (10, 11, 400, 0.0839, 9654.00, 1), (10, 12, 400, 0.0839, 9654.00, 1), (11, 13, 500, 0.0476, 6371.64, 1),
    (11, 14, 500, 0.0418, 5599.32, 1), (12, 13, 500, 0.0476, 6371.64, 1), (12, 23, 500, 0.0966, 12936.36, 1),
    (13, 23, 500, 0.0865, 11584.80, 1), (14, 16, 500, 0.0389, 5213.16, 1), (15, 16, 500, 0.0173, 2316.96, 1),
    (15, 21, 500, 0.0490, 6564.72, 2), (15, 24, 500, 0.0519, 6950.88, 1), (16, 17, 500, 0.0259, 3475.44, 1),
    (16, 19, 500, 0.0231, 3089.28, 1), (17, 18, 500, 0.0144, 1930.80, 1), (17, 22, 500, 0.1053, 14094.84, 1),
    (18, 21, 500, 0.0259, 3475.44, 2), (19, 20, 500, 0.0396, 5309.70, 2), (20, 23, 500, 0.0216, 2896.20, 2),
    (21, 22, 500, 0.0678, 9074.76, 1),
    # new corridors
    (1, 8, 175, 0.1344, 2450.00, 0), (2, 8, 175, 0.1267, 2310.00, 0), (6, 7, 175, 0.1920, 3500.00, 0),
    (13, 14, 500, 0.0447, 3720.00, 0), (14, 23, 500, 0.0620, 5160.00, 0), (16, 23, 500, 0.0822, 6840.00, 0),
    (19, 23, 500, 0.0606, 5040.00, 0)]

RTS_GEN = {1: ([230, 173, 173], [95, 97, 98]), 2: ([230, 173, 173], [96, 99, 100]),
           7: ([360, 270, 270], [96, 98, 100]), 13: ([709, 532, 532], [80, 82, 85]),
           15: ([258, 193.5, 193.5], [82, 84, 86]), 16: ([186, 139.5, 139.5], [77, 79, 80]),
           18: ([480, 360, 360], [73, 76, 78]), 21: ([480, 360, 360], [74, 76, 78]),
           22: ([360, 270, 270], [79, 81, 83]), 23: ([792, 594, 594], [78, 80, 82])}

RTS_DEM = {1: ([259, 32.5, 32.5], [99, 80, 78]), 2: ([233, 29, 29], [98, 81, 77]),
           3: ([432, 54, 54], [100, 85, 83]), 4: ([178, 22, 22], [99, 86, 83]),
           5: ([171, 21, 21], [100, 85, 82]), 6: ([326, 41, 41], [99, 85, 81]),
           7: ([300, 37.5, 37.5], [100, 86, 83]), 8: ([411, 51, 51], [93, 85, 82]),
           9: ([420, 52.5, 52.5], [99, 82, 81]), 10: ([468, 58.5, 58.5], [100, 80, 78]),
           13: ([636, 79.5, 79.5], [92, 79, 77]), 14: ([466, 58, 58], [90, 78, 76]),
           15: ([761, 95, 95], [87, 77, 76]), 16: ([240, 30, 30], [84, 75, 73]),
           18: ([799, 100, 100], [91, 76, 72]), 19: ([435, 54, 54], [94, 75, 74]),
           20: ([307, 38.5, 38.5], [95, 80, 77])}



def rts():
    lines = pd.DataFrame([dict(from_bus=i, to_bus=j, x_pu=x, Pmax_MW=p, cost_k=c, n_existing=n, n_max=3)
                          for i, j, p, x, c, n in RTS_LINES])
    gen, dem = _blocks(RTS_GEN), _blocks(RTS_DEM)
    buses = range(1, 25)
    # Table VII: no contingencies
    coefs = {1: {}, 2: {b: 1.1 for b in range(1, 11)}, 3: {b: 1.2 for b in range(11, 25)}}
    scen = pd.DataFrame(dict(scenario=[1, 2, 3], weight=[0.50, 0.25, 0.25], contingency=["", "", ""]))
    par = dict(name="IEEE RTS 24-bus - bilevel without contingencies (Garces et al., 2009)", ref_bus=13,
               budget_k=23000, **COMMON_PARAMS)
    _save("ieee24_bilevel.xlsx", par, lines, gen, dem, scen, _coef(coefs, buses))


# ---------------------------------------------------------------------------
# Heydari and Barforoushi (2024), EPSR 229:110182 - Garver with HVAC/HVDC and wind
# ---------------------------------------------------------------------------
# HVAC and HVDC lines: GP-UTP repository cited as [41] by Heydari
# (academia.utp.edu.co/planeamiento, "HVAC-HVDC Garver 6 buses"). Costs in M$.
GARVER_AC = [  # from, to, x, Pmax, cost_M$, n0
    (1, 2, 0.40, 100, 40, 1), (1, 3, 0.38, 100, 38, 0), (1, 4, 0.60, 80, 60, 1), (1, 5, 0.20, 100, 20, 1),
    (1, 6, 0.68, 70, 68, 0), (2, 3, 0.20, 100, 20, 1), (2, 4, 0.40, 100, 40, 1), (2, 5, 0.31, 100, 31, 0),
    (2, 6, 0.30, 100, 30, 0), (3, 4, 0.59, 82, 59, 0), (3, 5, 0.20, 100, 20, 1), (3, 6, 0.48, 100, 48, 0),
    (4, 5, 0.63, 75, 63, 0), (4, 6, 0.30, 100, 30, 0), (5, 6, 0.61, 78, 61, 0)]
GARVER_DC = [  # from, to, Pmax, cost_M$
    (1, 2, 100, 64.6), (1, 3, 100, 62.6), (1, 4, 80, 80.6), (1, 5, 100, 44.6), (1, 6, 70, 86.4),
    (2, 3, 100, 44.6), (2, 4, 100, 64.6), (2, 5, 100, 55.6), (2, 6, 100, 54.6), (3, 4, 82, 80.0),
    (3, 5, 100, 44.6), (3, 6, 100, 72.6), (4, 5, 75, 82.5), (4, 6, 100, 54.6), (5, 6, 78, 81.1)]

# Load and wind duration curves (Fig. 2 of Heydari, digitized): 5 blocks
BLOCKS = [(1, 1000, 0.914), (2, 3000, 0.774), (3, 3000, 0.635), (4, 1000, 0.480), (5, 760, 0.335)]
INTENSITY = {  # t -> 6 wind intensities (pu of installed capacity), from highest to lowest
    1: [0.469, 0.356, 0.265, 0.199, 0.131, 0.067],
    2: [0.474, 0.335, 0.260, 0.192, 0.126, 0.060],
    3: [0.422, 0.297, 0.235, 0.180, 0.122, 0.067],
    4: [0.515, 0.403, 0.301, 0.224, 0.144, 0.074],
    5: [0.508, 0.401, 0.322, 0.226, 0.117, 0.042]}


def heydari(case=2):
    """Cases of Table 2 of Heydari: 1 thermal; 2 + wind; 3 + HVDC candidates; 4 + risk (CVaR).
    The paper uses only the wind duration data of case 2."""
    rows = [dict(from_bus=i, to_bus=j, x_pu=x, Pmax_MW=p, cost_k=1000 * c, n_existing=n, n_max=4, kind="ac")
            for i, j, x, p, c, n in GARVER_AC]
    if case >= 3:
        rows += [dict(from_bus=i, to_bus=j, x_pu=None, Pmax_MW=p, cost_k=1000 * c, n_existing=0, n_max=2, kind="dc")
                 for i, j, p, c in GARVER_DC]
    lines = pd.DataFrame(rows)
    # blocks of Garces (Table II) with the prices of Table 3 of Heydari (= 1.1 x Garces)
    gen = _blocks({1: ([60, 45, 45], [66, 71.5, 74.8]),
                   3: ([144, 108, 108], [71.5, 74.8, 77]),
                   6: ([240, 180, 180], [77, 82.5, 88])})
    gen["wind"], gen["wind_factor"] = 0, 1.0
    if case == 1:      # 500 MW thermal units at buses 4 and 6
        extra = pd.DataFrame([dict(bus=b, block=h, P_MW=p, price=c, wind=0, wind_factor=1.0)
                              for b, h0 in [(4, 0), (6, 3)]
                              for h, p, c in zip(range(h0 + 1, h0 + 4), [200, 150, 150], [71.5, 76, 80])])
    else:              # 500 MW wind farms (zero-price offers); wind at bus 6 is 10 % higher
        extra = pd.DataFrame([dict(bus=4, block=1, P_MW=500, price=0.0, wind=1, wind_factor=1.0),
                              dict(bus=6, block=4, P_MW=500, price=0.0, wind=1, wind_factor=1.1)])
    gen = pd.concat([gen, extra], ignore_index=True)
    dem = _blocks({1: ([72, 4, 4], [123.75, 90.2, 88]),
                   2: ([216, 12, 12], [126.5, 82.5, 79.2]),
                   3: ([36, 2, 2], [132, 88, 77]),
                   4: ([144, 8, 8], [121, 93.5, 82.5]),
                   5: ([216, 12, 12], [123.2, 88, 83.6])})
    blocks = pd.DataFrame(BLOCKS, columns=["t", "hours", "level"])
    wind = pd.DataFrame([dict(scenario=o + 1, t=t, intensity=v[o]) for t, v in INTENSITY.items()
                         for o in range(6)])
    r, n = 0.10, 25
    par = dict(name=f"Garver HVAC/HVDC with wind - case {case} (Heydari and Barforoushi, 2024)",
               Sbase_MVA=100, ref_bus=1, sigma_h=1, annuity_factor=r * (1 + r) ** n / ((1 + r) ** n - 1),
               budget_k=400000, M_rad=1000, Gamma=10000, theta_max_rad=3.14159265, dmin_fraction=0.90,
               shedding_mult=10, demand_coef=2.2, beta=5 if case == 4 else 0, alpha=0.8)
    with pd.ExcelWriter(DATA / f"heydari_garver_case{case}.xlsx") as xw:
        pd.DataFrame(list(par.items()), columns=["parameter", "value"]).to_excel(xw, sheet_name="parameters", index=False)
        lines.to_excel(xw, sheet_name="lines", index=False)
        gen.to_excel(xw, sheet_name="generation", index=False)
        dem.to_excel(xw, sheet_name="demand", index=False)
        blocks.to_excel(xw, sheet_name="blocks", index=False)
        wind.to_excel(xw, sheet_name="wind", index=False)
    print("written", DATA / f"heydari_garver_case{case}.xlsx")


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    garver()
    rts()
    heydari(2)
