"""
export_data.py - Writes the uncertainty data of the paper to ../data/uncertainty/
=================================================================================
  case_summary.csv              Table 3 of the paper (buses, moments, support)
  garver_heydari_empirical.csv  empirical distribution of the capacity factor (Heydari & Barforoushi 2024)
  pem_points_<case>.csv         Hong's points and weights (2m and 2m+1) for r in {-0.75,-0.5,0,0.5,0.75,1}
"""
import numpy as np
import pandas as pd

from uncertainty import DATA, case, heydari_distribution, hong, admissibility, CASES
import cases  # noqa: F401  (adds ../code to the path)

OUT = DATA / "uncertainty"
OUT.mkdir(parents=True, exist_ok=True)
R = (-0.75, -0.5, 0.0, 0.5, 0.75, 1.0)

rows = []
for name in CASES:
    c = case(name)
    g = pd.read_excel(DATA / c["file"], sheet_name="generation")
    conv = g[g.bus.isin(c["buses"])]
    for l, b in enumerate(c["buses"]):
        cap = conv[conv.bus == b].P_MW.sum()
        rows.append(dict(case=c["name"], source=c["source"], plant=l + 1, bus=b,
                         blocks="; ".join(f"{r.P_MW:g}@{r.price:g}" for r in conv[conv.bus == b].itertuples()),
                         converted_capacity_MW=cap, mean_capacity_factor=round(c["capacity_factor"], 4),
                         equivalent_installed_capacity_MW=round(cap / c["capacity_factor"], 1),
                         CV=round(c["cv"], 4), lambda3=round(c["l3"], 4), lambda4=round(c["l4"], 4),
                         l4_minus_l3_sq=round(c["l4"] - c["l3"] ** 2, 4), xi_max=round(c["ximax"], 4)))
    pts = []
    for scheme in ("2m", "2m+1"):
        for r in R:
            P = hong(c, r, scheme)
            ad = admissibility(c, P)
            for k, (xi, w) in enumerate(P):
                pts.append(dict(scheme=scheme, r=r, point=k, xi1=round(xi[0], 6), xi2=round(xi[1], 6),
                                weight=round(w, 6), A1=ad["A1"], A2=ad["A2"]))
    pd.DataFrame(pts).to_csv(OUT / f"pem_points_{name}.csv", index=False)
pd.DataFrame(rows).to_csv(OUT / "case_summary.csv", index=False)
v, p = heydari_distribution()
mu = (v * p).sum()
pd.DataFrame(dict(capacity_factor=v, probability=np.round(p, 6), xi=np.round(v / mu, 6))).to_csv(
    OUT / "garver_heydari_empirical.csv", index=False)
print("written to", OUT)
