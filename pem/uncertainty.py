"""
uncertainty.py - Wind uncertainty data and Hong's (1998) point estimate schemes
===============================================================================
Paper: "Point estimate methods in market-based bilevel TEP" (De Oliveira-De Jesus et al.).

Mean-preserving substitution (Sec. 4.1 of the paper):
    available_ib(w) = P_ib (Garces 2009) x xi_l(w),   E[xi_l] = 1,  offer price unchanged.
With xi = 1 the model is exactly that of Garces et al. (2009).

Known variability data (Table 3 of the paper):
  * Garver : buses 3 and 6; shape of the distribution taken from Heydari & Barforoushi (2024):
             30 pairs (block of the duration curve, wind level) weighted by duration.
  * RTS-24 : buses 7 and 16; moments of Cepeda & Rios (2021): mu=60.36 MW, sigma=60.94 MW,
             lambda3=0.849, lambda4=2.427 for a 200 MW wind power plant.
Correlation between the two plants: linear decorrelation (Cholesky). v1.x used the approximate moments
of Morales et al. (2010) and Cepeda & Rios (2021) (C1); since v2.0 the moments of the decorrelated
variables are computed exactly from the reference joint distribution (moments="exact"), because the
approximation gives non-realizable moments for |r| = 0.75. Gauss-Hermite quadrature in the copula space
is added as an admissible-by-construction benchmark.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def heydari_distribution(path=DATA / "heydari_garver_case2.xlsx"):
    """Empirical distribution of the capacity factor of Heydari: values, probabilities."""
    x = pd.read_excel(path, sheet_name=None)
    b, v = x["blocks"], x["wind"]
    nw = v.scenario.nunique()
    hours = dict(zip(b.t, b.hours))
    vals = v.intensity.to_numpy(float)
    prob = np.array([hours[t] / nw for t in v.t], float)
    return vals, prob / prob.sum()


def moments(vals, prob):
    mu = float((vals * prob).sum())
    sd = float(np.sqrt(((vals - mu) ** 2 * prob).sum()))
    l3 = float(((vals - mu) ** 3 * prob).sum() / sd ** 3)
    l4 = float(((vals - mu) ** 4 * prob).sum() / sd ** 4)
    return mu, sd, l3, l4


def _garver():
    vals, prob = heydari_distribution()
    mu, sd, l3, l4 = moments(vals, prob)
    return dict(name="Garver", file="garver6_bilevel.xlsx", buses=(3, 6),
                cv=sd / mu, l3=l3, l4=l4, ximax=1.0 / mu, capacity_factor=mu,
                empirical=(vals / mu, prob), source="Heydari & Barforoushi (2024)")


def maxent_grid(mu, sd, l3, l4, pn=200.0, npts=21):
    """Maximum-entropy distribution on the grid {0, pn/(npts-1), ..., pn} with the four given moments."""
    from scipy import optimize
    x = np.linspace(0.0, pn, npts)
    z = (x - mu) / sd
    F = np.vstack([z, z ** 2, z ** 3, z ** 4])
    T = np.array([0.0, 1.0, l3, l4])

    def dual(lam):
        e = lam @ F
        w = np.exp(e - e.max())
        Z = w.sum()
        return np.log(Z) + e.max() - lam @ T, F @ (w / Z) - T

    r = optimize.minimize(dual, np.zeros(4), jac=True, method="BFGS", options=dict(gtol=1e-12, maxiter=5000))
    e = r.x @ F
    p = np.exp(e - e.max())
    return x, p / p.sum()


def _rts():
    """Moments of Cepeda & Rios (2021) for a 200 MW plant. Reference distribution (Monte Carlo and exact
    evaluation): maximum entropy on a 10 MW grid with these four moments."""
    mu, sd, l3, l4 = 60.36, 60.94, 0.849, 2.427
    x, p = maxent_grid(mu, sd, l3, l4)
    return dict(name="RTS-24", file="ieee24_bilevel.xlsx", buses=(7, 16),
                cv=sd / mu, l3=l3, l4=l4, ximax=200.0 / mu, capacity_factor=mu / 200.0,
                empirical=(x / mu, p), source="Cepeda & Rios (2021)", exact_blocks=True)


CASES = {"garver": _garver, "rts24": _rts}


def case(name):
    return CASES[name]()


# ---------------------------------------------------------------------------
# Hong's (1998) schemes for m = 2 variables with mean 1 and correlation r (C1)
# ---------------------------------------------------------------------------
def _cholesky(cv, r):
    C = np.array([[cv * cv, r * cv * cv], [r * cv * cv, cv * cv]])
    L = np.linalg.cholesky(C)
    return L, np.linalg.inv(L)


def decorrelated_moments(c, r, moments="exact"):
    """Mean, standard deviation, skewness and kurtosis of x = L^-1 xi.
    moments="c1":    approximation of Morales et al. (2010) / Cepeda & Rios (2021), exact only for independent
                     components; for |r| = 0.75 it gives moments that violate Pearson's inequality.
    moments="exact": computed from the reference joint distribution (exact_joint, normal copula)."""
    cv, l3, l4 = c["cv"], c["l3"], c["l4"]
    L, Li = _cholesky(cv, r)
    mux = Li @ np.ones(2)
    if moments == "c1" or not r:
        sd = np.ones(2)
        a = np.array([sum(Li[l, k] ** 3 * l3 * cv ** 3 for k in range(2)) for l in range(2)])
        b = np.array([sum(Li[l, k] ** 4 * l4 * cv ** 4 for k in range(2)) for l in range(2)])
        return L, mux, sd, a, b
    J = exact_joint(c, r)
    X = np.array([p for p, _ in J]); P = np.array([q for _, q in J])
    Z = (Li @ X.T).T
    mu = P @ Z
    D = Z - mu
    sd = np.sqrt(P @ D ** 2)
    a = (P @ D ** 3) / sd ** 3
    b = (P @ D ** 4) / sd ** 4
    return L, mu, sd, a, b


def hong(c, r=0.0, scheme="2m+1", moments="exact"):
    """List of (xi = [xi1, xi2], weight). The central point comes first in the 2m+1 scheme.
    moments: "exact" (default since v2.0, revision) or "c1" (approximation used in v1.x)."""
    if abs(r - 1.0) < 1e-12:
        return _hong_identical(c, scheme)
    m = 2
    L, mux, sdx, A, B = decorrelated_moments(c, r, moments)
    pts, w0 = [], 0.0
    for l in range(m):
        a, b = A[l], B[l]
        if scheme == "2m":
            root = np.sqrt(m + (a / 2) ** 2)
            xi = (a / 2 + root, a / 2 - root)
            ws = (-xi[1] / (m * (xi[0] - xi[1])), xi[0] / (m * (xi[0] - xi[1])))
        else:
            root = np.sqrt(b - 0.75 * a * a)
            xi = (a / 2 + root, a / 2 - root)
            ws = (1 / (xi[0] * (xi[0] - xi[1])), -1 / (xi[1] * (xi[0] - xi[1])))
            w0 += 1 / m - 1 / (b - a * a)
        for k in range(2):
            x = mux.copy()
            x[l] += xi[k] * sdx[l]
            pts.append((L @ x, float(ws[k])))
    if scheme == "2m+1":
        pts.insert(0, (L @ mux, float(w0)))
    return pts


def _hong_identical(c, scheme):
    """r = 1: both plants see the same availability factor (xi1 = xi2), so there is a single random
    variable (m = 1). Hong's univariate scheme: 2 points (2m) or 3 points (2m+1); weights are non-negative."""
    cv, l3, l4 = c["cv"], c["l3"], c["l4"]
    if scheme == "2m":
        root = np.sqrt(1 + (l3 / 2) ** 2)
        xi = (l3 / 2 + root, l3 / 2 - root)
        ws = (-xi[1] / (xi[0] - xi[1]), xi[0] / (xi[0] - xi[1]))
        pts = []
    else:
        root = np.sqrt(l4 - 0.75 * l3 * l3)
        xi = (l3 / 2 + root, l3 / 2 - root)
        ws = (1 / (xi[0] * (xi[0] - xi[1])), -1 / (xi[1] * (xi[0] - xi[1])))
        pts = [(np.ones(2), float(1 - 1 / (l4 - l3 * l3)))]
    for k in range(2):
        v = 1.0 + xi[k] * cv
        pts.append((np.array([v, v]), float(ws[k])))
    return pts


def admissibility(c, pts):
    """(A1) weights >= 0; (A2) 0 <= xi <= ximax."""
    a1 = all(w >= -1e-12 for _, w in pts)
    a2 = all((p >= -1e-12).all() and (p <= c["ximax"] + 1e-12).all() for p, _ in pts)
    return dict(A1=a1, A2=a2, min_weight=min(w for _, w in pts), weight_sum=sum(w for _, w in pts))


# ---------------------------------------------------------------------------
# Monte Carlo (C2): correlated realizations of xi
# ---------------------------------------------------------------------------
def samples(c, n, r=0.0, seed=0):
    """n x 2 realizations of xi. Garver: normal copula on the empirical distribution of Heydari.
    RTS-24: normal copula on the maximum-entropy distribution (10 MW grid)."""
    if c["empirical"] is None:
        raise NotImplementedError("no reference distribution for this case")
    from scipy.stats import norm
    vals, prob = c["empirical"]
    order = np.argsort(vals)
    v, F = vals[order], np.cumsum(prob[order])
    if abs(r - 1.0) < 1e-12:        # identical plants: one draw used for both
        rng = np.random.default_rng(seed)
        u = rng.random(n)
        x = v[np.minimum(np.searchsorted(F, u), len(v) - 1)]
        return np.c_[x, x]
    rho = _fit_rho(c, r) if r else 0.0
    rng = np.random.default_rng(seed)
    z = rng.multivariate_normal([0, 0], [[1, rho], [rho, 1]], size=n)
    u = norm.cdf(z)
    idx = np.minimum(np.searchsorted(F, u), len(v) - 1)
    return v[idx]


def _fit_rho(c, r, n=200000):
    """Correlation of the normals that gives correlation r in xi (bisection)."""
    from scipy.stats import norm
    vals, prob = c["empirical"]
    order = np.argsort(vals)
    v, F = vals[order], np.cumsum(prob[order])
    z0 = np.random.default_rng(12345).standard_normal((n, 2))

    def corr(rho):
        z = np.c_[z0[:, 0], rho * z0[:, 0] + np.sqrt(1 - rho * rho) * z0[:, 1]]
        x = v[np.minimum(np.searchsorted(F, norm.cdf(z)), len(v) - 1)]
        return np.corrcoef(x[:, 0], x[:, 1])[0, 1]
    lo, hi = (-0.999, 0.0) if r < 0 else (0.0, 0.999)
    for _ in range(40):
        mid = (lo + hi) / 2
        if corr(mid) < r:          # the correlation of xi increases with rho
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


# ---------------------------------------------------------------------------
# Exact joint distribution: all combinations of the discrete reference distribution
# ---------------------------------------------------------------------------
def exact_joint(c, r=0.0):
    """List of (xi = [xi1, xi2], probability) with all combinations of the discrete distribution.
    r = 0: product of marginals. r != 0: normal copula with the fitted rho (probabilities by rectangles)."""
    if c["empirical"] is None:
        raise NotImplementedError("only for discrete distributions")
    vals, prob = c["empirical"]
    order = np.argsort(vals)
    v, p = vals[order], prob[order]
    # merge repeated values
    vu, inv = np.unique(np.round(v, 12), return_inverse=True)
    pu = np.bincount(inv, weights=p)
    if not r:
        P = np.outer(pu, pu)
    elif abs(r - 1.0) < 1e-12:      # identical plants: only the diagonal
        P = np.diag(pu)
    else:
        from scipy.stats import norm, multivariate_normal
        rho = _fit_rho(c, r)
        F = np.r_[0.0, np.cumsum(pu)]
        F[-1] = 1.0
        z = norm.ppf(np.clip(F, 1e-15, 1 - 1e-15))
        z[0], z[-1] = -12.0, 12.0
        mvn = multivariate_normal([0, 0], [[1, rho], [rho, 1]])
        C = np.array([[mvn.cdf([a, b]) for b in z] for a in z])
        P = C[1:, 1:] - C[:-1, 1:] - C[1:, :-1] + C[:-1, :-1]
        P = np.clip(P, 0, None)
        P /= P.sum()
    out = [(np.array([vu[i], vu[j]]), float(P[i, j])) for i in range(len(vu)) for j in range(len(vu)) if P[i, j] > 0]
    return out


# ---------------------------------------------------------------------------
# Gauss-Hermite quadrature in the normal space of the copula (admissible by construction)
# ---------------------------------------------------------------------------
def gauss_hermite(c, r=0.0, n=3):
    """Tensor Gauss-Hermite rule with n x n nodes in the space of the correlated standard normals of the
    copula, mapped to the availability factors through the inverse marginal CDF (the same map as samples()).
    All weights are positive (A1) and all points lie in the support (A2); the tensor rule includes
    off-axis points, so it represents joint states of both plants. r = 1: n nodes on the diagonal."""
    from numpy.polynomial.hermite_e import hermegauss
    from scipy.stats import norm
    z, w = hermegauss(n)
    w = w / w.sum()
    vals, prob = c["empirical"]
    order = np.argsort(vals)
    v, F = vals[order], np.cumsum(prob[order])
    q = lambda zz: v[np.minimum(np.searchsorted(F, norm.cdf(zz)), len(v) - 1)]
    if abs(r - 1.0) < 1e-12:
        return [(np.array([q(z[i]), q(z[i])]), float(w[i])) for i in range(n)]
    rho = _fit_rho(c, r) if r else 0.0
    pts = []
    for i in range(n):
        for j in range(n):
            z1, z2 = z[i], rho * z[i] + np.sqrt(1 - rho * rho) * z[j]
            pts.append((np.array([q(z1), q(z2)]), float(w[i] * w[j])))
    return pts


# ---------------------------------------------------------------------------
# Hong's schemes in the independent standard-normal space of the copula (Nataf-type)
# ---------------------------------------------------------------------------
def _quantile_map(c):
    from scipy.stats import norm
    vals, prob = c["empirical"]
    order = np.argsort(vals)
    v, F = vals[order], np.cumsum(prob[order])
    return lambda zz: v[np.minimum(np.searchsorted(F, norm.cdf(zz)), len(v) - 1)]


def hong_normal(c, r=0.0, scheme="2m+1"):
    """Hong's scheme applied to the independent standard normals u of the copula (z1 = u1,
    z2 = rho u1 + sqrt(1 - rho^2) u2), mapped through the inverse marginal CDF. Normal inputs have
    lambda3 = 0 and lambda4 = 3, so the 2m+1 central weight 1 - m/3 is non-negative for m <= 3 and all
    points lie in the support: admissible by construction (A1, A2)."""
    q = _quantile_map(c)
    full = abs(r - 1.0) < 1e-12
    m = 1 if full else 2
    rho = 1.0 if full else (_fit_rho(c, r) if r else 0.0)
    if scheme == "2m":
        a, wk, w0 = np.sqrt(m), 1.0 / (2 * m), None
    else:
        a, wk, w0 = np.sqrt(3.0), 1.0 / 6.0, 1.0 - m / 3.0
    U = []
    if w0 is not None:
        U.append((np.zeros(m), w0))
    for l in range(m):
        for sgn in (1, -1):
            u = np.zeros(m); u[l] = sgn * a
            U.append((u, wk))
    pts = []
    for u, w in U:
        z1 = u[0]
        z2 = z1 if full else rho * u[0] + np.sqrt(1 - rho * rho) * u[1]
        pts.append((np.array([q(z1), q(z2)]), float(w)))
    return pts


# ---------------------------------------------------------------------------
# Scenario reduction of the exact joint distribution (fast forward selection, Heitsch & Roemisch 2003)
# ---------------------------------------------------------------------------
def reduce_joint(c, r=0.0, k=9):
    """Selects k of the points of the reference joint distribution by fast forward selection with the
    Euclidean distance in xi space, and moves the probability of each removed point to its nearest
    selected point (optimal redistribution). Weights positive, points in the support."""
    J = exact_joint(c, r) if abs(r - 1.0) > 1e-12 else None
    if J is None:
        vals, prob = c["empirical"]
        J = [(np.array([v, v]), float(p)) for v, p in zip(vals, prob)]
    X = np.array([p for p, _ in J]); P = np.array([q for _, q in J])
    D = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1))
    sel, rest = [], list(range(len(P)))
    dmin = np.full(len(P), np.inf)
    for _ in range(min(k, len(P))):
        best, bestv = None, np.inf
        for u in rest:
            v = (P * np.minimum(dmin, D[:, u])).sum()
            if v < bestv:
                best, bestv = u, v
        sel.append(best); rest.remove(best)
        dmin = np.minimum(dmin, D[:, best])
    near = np.array(sel)[np.argmin(D[:, sel], axis=1)]
    W = {u: 0.0 for u in sel}
    for i, u in enumerate(near):
        W[u] += P[i]
    return [(X[u], float(W[u])) for u in sel]


if __name__ == "__main__":
    for name in CASES:
        c = case(name)
        print(f"== {c['name']} ({c['source']}): buses {c['buses']}, CV={c['cv']:.3f}, "
              f"l3={c['l3']:.3f}, l4={c['l4']:.3f}, l4-l3^2={c['l4'] - c['l3'] ** 2:.3f}, ximax={c['ximax']:.3f}")
        for mom in ("c1", "exact"):
            for scheme in ("2m", "2m+1"):
                for r in (-0.75, -0.5, 0.0, 0.5, 0.75, 1.0):
                    pts = hong(c, r, scheme, mom)
                    a = admissibility(c, pts)
                    print(f"   {mom:5s} {scheme:4s} r={r:+.2f}  A1={a['A1']!s:5s} A2={a['A2']!s:5s} "
                          f"min weight={a['min_weight']:+.3f}  sum w={a['weight_sum']:.3f}")
