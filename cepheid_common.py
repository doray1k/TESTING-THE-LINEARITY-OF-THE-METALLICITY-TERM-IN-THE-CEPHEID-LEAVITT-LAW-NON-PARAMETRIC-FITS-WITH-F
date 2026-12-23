"""Shared data loading and GLS fitting for the Cepheid metallicity-linearity paper.

Data: SH0ES 2022 public release, file R22_orig19_NIR.wm31.out from
https://github.com/PantheonPlusSH0ES/DataRelease (folder SH0ES_Data).
"""
import os
import urllib.request
import numpy as np
from scipy.interpolate import BSpline

DATA_URL = ("https://raw.githubusercontent.com/PantheonPlusSH0ES/DataRelease/"
            "main/SH0ES_Data/R22_orig19_NIR.wm31.out")
DATA_FILE = "R22_orig19_NIR.wm31.out"

R_WES = 0.386          # Wesenheit coefficient, H - R (V-I)
OH_SUN = 8.69          # catalogue abundances are given relative to this
MU_LMC, SIG_MU_LMC = 18.477, 0.026     # Pietrzynski et al. 2019
MU_MASER, SIG_MU_MASER = 29.397, 0.032  # Reid et al. 2019
SIG_SYS = 0.03         # per-host calibration systematic (mag)
LOGP_PIV = 1.0         # pivot; affects only the zero-point
LOGP_MIN, LOGP_MAX = 0.8, 2.2
ANCHOR = "LMC"


def load_catalogue(path=DATA_FILE):
    """Parse the SH0ES file, remove exact duplicate rows (M31 appears twice),
    form Wesenheit magnitudes and apply the period cut."""
    if not os.path.exists(path):
        urllib.request.urlretrieve(DATA_URL, path)
    rows, seen = [], set()
    with open(path) as f:
        for line in f:
            p = line.split()
            if len(p) < 11 or p[0] == "Host" or p[0].startswith("-"):
                continue
            host = p[0]
            per, vi, svi, h, sh, met = map(float, (p[4], p[5], p[6], p[7], p[8], p[9]))
            key = (host, per, vi, h, met)
            if key in seen:            # duplicated M31 block in the .wm31 file
                continue
            seen.add(key)
            rows.append((host, np.log10(per), vi, svi, h, sh, met))
    n_parsed = len(rows)
    host = np.array([r[0] for r in rows])
    logp, vi, svi, h, sh, met = (np.array([r[i] for r in rows]) for i in range(1, 7))
    keep = (logp >= LOGP_MIN) & (logp <= LOGP_MAX)
    d = dict(host=host[keep], logp=logp[keep], oh=met[keep] + OH_SUN,
             W=h[keep] - R_WES * vi[keep],
             sW=np.sqrt(sh[keep] ** 2 + (R_WES * svi[keep]) ** 2),
             sVI=svi[keep])
    d["n_parsed"] = n_parsed
    return d


def covariance(d, sig_sys=SIG_SYS, tau=None):
    """Eq. (3) of the paper: photometric diagonal + per-host shared systematic
    (+ optional random host-specific metallicity slope, see whiten_blocks)."""
    tau = TAU if tau is None else tau
    same = d["host"][:, None] == d["host"][None, :]
    C = np.diag(d["sW"] ** 2) + sig_sys ** 2 * same
    if tau > 0:
        u = d["oh"].copy()
        for h in np.unique(d["host"]):
            m = d["host"] == h
            u[m] -= d["oh"][m].mean()
        C = C + tau ** 2 * np.outer(u, u) * same
    return C


def _bspl(t, nb, x, deriv=0):
    return np.column_stack([BSpline(t, np.eye(nb)[k], 3).derivative(deriv)(x)
                            if deriv else BSpline(t, np.eye(nb)[k], 3)(x)
                            for k in range(nb)])


def spline_basis(oh, knots_inner, lo, hi, degree=3):
    """Cubic B-spline basis on [lo, hi], continued *linearly* outside the range
    (value + slope at the edge), so that a straight line stays a straight line
    everywhere and the linear model is nested exactly. The constant is removed
    by subtracting the basis at solar abundance (curve = 0 at OH_SUN)."""
    t = np.r_[[lo] * (degree + 1), knots_inner, [hi] * (degree + 1)]
    nb = len(t) - degree - 1
    oh = np.atleast_1d(oh).astype(float)
    B = _bspl(t, nb, np.clip(oh, lo, hi))
    for edge, m in ((lo, oh < lo), (hi, oh > hi)):
        if m.any():
            e = np.array([edge])
            B[m] = _bspl(t, nb, e) + _bspl(t, nb, e, 1) * (oh[m] - edge)[:, None]
    B0 = _bspl(t, nb, np.array([OH_SUN]))[0]
    B = B - B0
    # the B-splines sum to one, so after subtracting B0 the columns are linearly
    # dependent; drop the last one to remove the redundancy
    return B[:, :-1], (t, nb, B0)


def design(d, model="linear", hosts_free=None, spline_setup=None):
    """Columns: [slope, metallicity block..., zp, mu_host...]; target y = W - mu_anchor."""
    n = len(d["W"])
    cols, names = [d["logp"] - LOGP_PIV], ["slope"]
    if model == "linear":
        cols.append(d["oh"] - OH_SUN); names.append("gamma")
        nmet = 1
    else:
        Bs, _ = spline_basis(d["oh"], *spline_setup)
        cols += list(Bs.T); names += [f"s{k}" for k in range(Bs.shape[1])]
        nmet = Bs.shape[1]
    cols.append(np.ones(n)); names.append("zp")
    if hosts_free is None:
        hosts_free = [h for h in dict.fromkeys(d["host"]) if h != ANCHOR]
    for hname in hosts_free:
        cols.append((d["host"] == hname).astype(float)); names.append("mu_" + hname)
    X = np.column_stack(cols)
    y = d["W"] - np.where(d["host"] == ANCHOR, MU_LMC, 0.0)
    return X, y, names, nmet, hosts_free


ROBUST = True   # report sandwich (robust) parameter covariances; False = model-based
TAU = 0.0   # host-to-host scatter of the metallicity slope (mag/dex); set by fit_tau()


def whiten_blocks(d, sig_sys=SIG_SYS, tau=None):
    """Per-host Cholesky factors of the block-diagonal covariance (fast).
    tau > 0 adds a random host-specific metallicity slope: each host's gradient
    may deviate from the global one by delta_j ~ N(0, tau^2), which adds
    tau^2 (oh_i - <oh>_j)(oh_k - <oh>_j) within host j."""
    tau = TAU if tau is None else tau
    blocks = []
    for h in dict.fromkeys(d["host"]):
        idx = np.where(d["host"] == h)[0]
        Ch = np.diag(d["sW"][idx] ** 2) + sig_sys ** 2
        if tau > 0:
            u = d["oh"][idx] - d["oh"][idx].mean()
            Ch = Ch + tau ** 2 * np.outer(u, u)
        blocks.append((idx, np.linalg.cholesky(Ch)))
    return blocks


def fit_tau(d, grid=None, method="reml"):
    """Estimate tau for the linear model by profiling the likelihood on a grid.
    method="reml" (default): restricted maximum likelihood, the standard choice for
    variance components when many fixed effects (here 24) are fitted, since plain
    ML biases the variance low. method="ml": ordinary maximum likelihood."""
    grid = np.linspace(0, 1.5, 151) if grid is None else grid
    X, y, *_ = design(d, "linear")
    lnl = []
    for t in grid:
        bl = whiten_blocks(d, tau=t)
        Xw = apply_whiten(bl, X)
        r = gls_w(Xw, apply_whiten(bl, y), logdet_half(bl))
        v = r["lnL"]
        if method == "reml":
            v -= 0.5 * np.linalg.slogdet(Xw.T @ Xw)[1]
        lnl.append(v)
    lnl = np.array(lnl)
    return grid[np.argmax(lnl)], grid, lnl


def apply_whiten(blocks, A):
    out = np.empty_like(A, dtype=float)
    for idx, L in blocks:
        out[idx] = np.linalg.solve(L, A[idx])
    return out


def logdet_half(blocks):
    return sum(np.log(np.diag(L)).sum() for _, L in blocks)


def gls_w(Xw, yw, ldh, penalty=None, prior_rows=None):
    """GLS on already-whitened data. prior_rows: list of (column, value, sigma)
    Gaussian priors appended as pseudo-observations."""
    if prior_rows:
        extra_X = np.zeros((len(prior_rows), Xw.shape[1]))
        extra_y = np.zeros(len(prior_rows))
        for k, (col, val, sig) in enumerate(prior_rows):
            extra_X[k, col] = 1.0 / sig
            extra_y[k] = val / sig
        Xw = np.vstack([Xw, extra_X]); yw = np.r_[yw, extra_y]
    A = Xw.T @ Xw
    P = np.zeros_like(A) if penalty is None else penalty
    Ainv = np.linalg.inv(A + P)
    beta = Ainv @ Xw.T @ yw
    r = yw - Xw @ beta
    chi2 = r @ r
    edf = np.trace(Ainv @ A)
    n = len(yw)
    lnL = -0.5 * chi2 - ldh - 0.5 * n * np.log(2 * np.pi)
    cov_model = Ainv @ A @ Ainv
    # heteroscedasticity-robust (sandwich) covariance from the whitened residuals:
    # valid even if the tabulated errors are mis-scaled from host to host
    M = Xw * r[:, None]
    cov_robust = Ainv @ (M.T @ M) @ Ainv
    cov = cov_robust if ROBUST else cov_model
    return dict(beta=beta, cov=cov, cov_model=cov_model, cov_robust=cov_robust,
                lnL=lnL, chi2=chi2, edf=edf, chi2_red=chi2 / (n - edf))


def default_spline_setup(d, n_inner=3, pct=(2, 98)):
    """Spline range = 2nd-98th percentile of the abundances (8.40-8.81 here), with
    equally spaced interior knots; outside the range the curve continues linearly,
    so the few stars in the tails cannot drive edge oscillations."""
    lo, hi = np.percentile(d["oh"], pct)
    knots = np.linspace(lo, hi, n_inner + 2)[1:-1]
    return (knots, lo, hi)


def curvature_gram(spline_setup, ngrid=2001):
    """Omega_ij = integral of B_i''(x) B_j''(x) dx over the spline range, for the
    retained basis columns. The penalty lam * a^T Omega a = lam * int f''(x)^2 dx
    vanishes exactly for straight lines, so lam -> infinity gives the linear model."""
    knots_inner, lo, hi = spline_setup
    t = np.r_[[lo] * 4, knots_inner, [hi] * 4]
    nb = len(t) - 4
    x = np.linspace(lo, hi, ngrid)
    B2 = np.column_stack([BSpline(t, np.eye(nb)[k], 3).derivative(2)(x)
                          for k in range(nb)])[:, :-1]
    w = np.full(ngrid, x[1] - x[0]); w[[0, -1]] *= 0.5
    return (B2 * w[:, None]).T @ B2


def penalty_matrix(names, nmet, lam, kind="curvature", spline_setup=None):
    """Penalty on the spline coefficients (columns 1..nmet).
    kind="curvature": lam * int f''^2 (smoothing-spline penalty). Its null space
    is the straight line, so the linear model is nested inside the spline and is
    recovered exactly as lam -> infinity. This is the right penalty for asking
    whether the metallicity term departs from linearity.
    kind="ridge": lam * I, which shrinks towards *no* metallicity term (the
    choice in the original report; not recommended)."""
    P = np.zeros((len(names), len(names)))
    if kind == "ridge":
        P[1:1 + nmet, 1:1 + nmet] = lam * np.eye(nmet)
    else:
        P[1:1 + nmet, 1:1 + nmet] = lam * curvature_gram(spline_setup)
    return P


def fit(d, model="linear", lam=0.0, hosts_free=None, spline_setup=None, sig_sys=SIG_SYS,
        kind="curvature", y_override=None):
    """GLS fit with the block-diagonal covariance of Eq. (3)."""
    if model == "spline" and spline_setup is None:
        spline_setup = default_spline_setup(d)
    X, y, names, nmet, hf = design(d, model, hosts_free, spline_setup)
    if y_override is not None:
        y = y_override
    P = (penalty_matrix(names, nmet, lam, kind, spline_setup)
         if model == "spline" else None)
    blocks = whiten_blocks(d, sig_sys)
    res = gls_w(apply_whiten(blocks, X), apply_whiten(blocks, y), logdet_half(blocks), P)
    res.update(names=names, nmet=nmet, hosts_free=hf, spline_setup=spline_setup,
               X=X, y=y)
    return res


def subset(d, mask):
    return {k: (v[mask] if isinstance(v, np.ndarray) else v) for k, v in d.items()}


def predict_host_mu(d, res, target, model="linear"):
    """Predict the distance modulus of a withheld host with the frozen relation:
    GLS estimate of mu from its stars, propagating the fit covariance.
    Returns mu, sigma_fit (without anchor error)."""
    dt = subset(d, d["host"] == target)
    n = len(dt["W"])
    cols = [dt["logp"] - LOGP_PIV]
    if model == "linear":
        cols.append(dt["oh"] - OH_SUN)
    else:
        Bs, _ = spline_basis(dt["oh"], *res["spline_setup"])
        cols += list(Bs.T)
    cols.append(np.ones(n))
    G = np.column_stack(cols)                       # depends on [slope, met..., zp]
    k = G.shape[1]
    b, V = res["beta"][:k], res["cov"][:k, :k]
    Ct = covariance(dt)
    Ci = np.linalg.inv(Ct)
    w = Ci.sum(axis=1) / Ci.sum()                   # GLS weights for a common offset
    resid = dt["W"] - G @ b
    mu = w @ resid
    var_stars = 1.0 / Ci.sum()
    if ROBUST:
        # scale by the target's own residual scatter relative to its covariance
        e = resid - mu
        var_stars *= max(1.0, float(e @ Ci @ e) / (n - 1))
    g = w @ G
    var_fit = g @ V @ g
    return mu, np.sqrt(var_stars + var_fit)
