"""results_tables.py - Tables and figure of the results section of the PEM paper (Sec. 6).
Reads the .json files in results/ (main and sensitivity runs), measures the regret against the best plan
evaluated in any run of the same case (without mixing in the zero-price cases), and prints the summary,
the rows of the decision-quality table (results/quality_table.tex) and the figure results/fig_regret.pdf.
Usage (from pem/):  python results_tables.py"""
import glob
import json
import statistics as st
import collections as co
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

RES = Path(__file__).resolve().parent.parent / "results"


def reference(sys_, r, zp):
    """Exact objective of every plan evaluated in any run of the case."""
    ev = {}
    for f in glob.glob(str(RES / f"bilevel_{sys_}_r{r}*.json")):
        if ("_zp_" in f) != zp:
            continue
        d = json.load(open(f, encoding="utf-8"))
        for p, v in d.get("evaluation", {}).items():
            ev[p] = v["obj"]
        for x in d["rows"]:
            if x.get("obj_exact") is not None:
                ev[x["plan"]] = x["obj_exact"]
    return ev


def load(sys_, r, tag, zp=False):
    out = {}
    for f in sorted(glob.glob(str(RES / f"bilevel_{sys_}_r{r}_{tag}_{'zp_' if zp else ''}*.json"))):
        k = f.split(f"_{tag}_")[1].replace(".json", "").replace("zp_", "")
        out[k] = json.load(open(f, encoding="utf-8"))
    return out


S = {}
for sys_ in ["garver", "rts24"]:
    for r, tag, zp in [("-0.75", "sens", False), ("-0.50", "main", False), ("+0.00", "main", False),
                       ("+0.50", "main", False), ("+0.75", "sens", False), ("-0.50", "sens", True)]:
        ev = reference(sys_, r, zp)
        best = max(ev, key=ev.get)
        bo = ev[best]
        D = load(sys_, r, tag, zp)
        key = (sys_, r, "zp" if zp else "")
        S[key] = {"best": best, "bo": bo, "nplans": len(ev), "pem": [], "mc": {}}
        for met, d in D.items():
            for x in d["rows"]:
                g = bo - ev[x["plan"]]
                if met == "pem":
                    S[key]["pem"].append(dict(x, reg=g))
                else:
                    S[key]["mc"].setdefault(x["markets"], []).append(dict(x, reg=g))

for k, v in S.items():
    print(f"\n### {k} best={v['best']} obj={v['bo']:.1f} ({v['nplans']} plans)")
    for x in v["pem"]:
        print(f"  {x['label']:<17}{x['markets']:>4} {x['plan']:<42} inv={x['inv']:.2f} in={x['obj_in']:9.1f} "
              f"ex={x['obj_exact']:9.1f} reg={x['reg']:7.1f} t={x['t']:8.1f} {x['status']} A1={x.get('A1')} "
              f"A2={x.get('A2')} wmin={x.get('min_weight')}")
    for m in sorted(v["mc"]):
        L = v["mc"][m]
        h = sum(x["reg"] < 1e-6 for x in L)
        print(f"  MC {m:5d} {h}/{len(L)} reg={st.mean(x['reg'] for x in L):7.1f} sd={st.pstdev(x['reg'] for x in L):6.1f} "
              f"t_med={st.median(x['t'] for x in L):8.1f} status={co.Counter(x['status'] for x in L)}")


def f0(x):
    return f"{x:,.0f}".replace(",", " ") if abs(x) >= 1000 else f"{x:.0f}"


def valid(key, scheme):
    """Valid PEM row: 2m -> S1; 2m+1 -> S2 if A1 fails, else S1."""
    rows = [x for x in S[key]["pem"] if x["label"].startswith(f"PEM {scheme} ")]
    if scheme == "2m":
        return rows[0]
    a1 = [x for x in rows if x.get("A1") is not None][0]["A1"]
    want = "S2" if not a1 else "S1"
    return [x for x in rows if x["label"].endswith(want)][0]


def reg(x):
    return "0" if x["reg"] < 1e-6 else f0(x["reg"])


cases = [("garver", "-0.75", ""), ("garver", "-0.50", ""), ("garver", "+0.00", ""), ("garver", "+0.50", ""),
         ("garver", "+0.75", ""), ("garver", "-0.50", "zp"),
         ("rts24", "-0.75", ""), ("rts24", "-0.50", ""), ("rts24", "+0.00", ""), ("rts24", "+0.50", ""),
         ("rts24", "+0.75", ""), ("rts24", "-0.50", "zp")]

# ---- Table: decision quality
L = []
for sys_ in ["garver", "rts24"]:
    L.append(f"\\multicolumn{{9}}{{l}}{{\\emph{{{'Garver' if sys_ == 'garver' else 'IEEE RTS-24'}}}}}\\\\")
    for key in [c for c in cases if c[0] == sys_]:
        r = key[1].replace("+0.00", "0").replace("+", "$+$").replace("-", "$-$")
        r = r if key[2] == "" else r + "$^\\dagger$"
        b = [x for x in S[key]["pem"] if x["label"].startswith("Base")][0]
        p2, p3 = valid(key, "2m"), valid(key, "2m+1")

        def pem(x):
            t = reg(x)
            flags = []
            if x.get("A2") is False:
                flags.append("a")
            if x.get("A1") is False:
                flags.append("b")
            if x["status"] != "optimal":
                flags.append("c")
            return t + ("$^{\\mathrm{" + ",".join(flags) + "}}$" if flags else "")
        mc = []
        for m in (15, 30, 75, 150):
            Lm = S[key]["mc"][m]
            h = sum(x["reg"] < 1e-6 for x in Lm)
            g = st.mean(x["reg"] for x in Lm)
            mc.append(f"{h}/{len(Lm)}, {f0(g)}")
        L.append(f"{r} & {reg(b)} & {pem(p2)} & {pem(p3)} & " + " & ".join(mc) + " \\\\")
    if sys_ == "garver":
        L.append("\\midrule")
(RES / "quality_table.tex").write_text("\n".join(L), encoding="utf-8")
print("\n".join(L))

# ---- Figure: expected regret vs number of market clearings
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.lines import Line2D

plt.rcParams.update({"font.family": "serif", "font.size": 8})
fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.0), sharey=False)
cols = {"-0.75": "#1f4e79", "-0.50": "#2e86c1", "+0.00": "#111111", "+0.50": "#c0392b", "+0.75": "#7b241c"}
for ax, sys_, title in zip(axs, ["garver", "rts24"], ["(a) Garver's 6-bus system", "(b) IEEE RTS-24"]):
    for key in [c for c in cases if c[0] == sys_]:
        r = key[1]
        zp = key[2] == "zp"
        c = "#888888" if zp else cols[r]
        ls = "--" if zp else "-"
        lab = (f"$r={float(r):+.2f}$".replace("+0.00", "0") if not zp else "$r=-0.50$, zero price")
        ms = sorted(S[key]["mc"])
        y = [st.mean(x["reg"] for x in S[key]["mc"][m]) for m in ms]
        ax.plot(ms, y, ls, color=c, marker="o", ms=3, lw=1, label=lab)
        p2, p3 = valid(key, "2m"), valid(key, "2m+1")
        ax.plot([12], [p2["reg"]], marker="s", color=c, ms=5, ls="none", mfc="white")
        ax.plot([15], [p3["reg"]], marker="D", color=c, ms=5, ls="none")
    ax.set_xscale("log")
    ax.set_xticks([12, 30, 75, 150, 300, 600, 1500] if sys_ == "garver" else [12, 30, 75, 150, 300])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.minorticks_off()
    ax.set_xlabel("Number of market clearings")
    ax.set_title(title, fontsize=8)
    ax.grid(alpha=.3, lw=.4)
axs[0].set_ylabel("Expected regret (M€/year)")
h, l = axs[1].get_legend_handles_labels()
h += [Line2D([], [], marker="s", color="k", mfc="white", ls="none", ms=5),
      Line2D([], [], marker="D", color="k", ls="none", ms=5)]
l += ["PEM $2m$ (12)", "PEM $2m+1$ (15)"]
fig.legend(h, l, loc="lower center", ncol=4, fontsize=6.5, frameon=False, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.13, 1, 1))
fig.savefig(RES / "fig_regret.pdf")
