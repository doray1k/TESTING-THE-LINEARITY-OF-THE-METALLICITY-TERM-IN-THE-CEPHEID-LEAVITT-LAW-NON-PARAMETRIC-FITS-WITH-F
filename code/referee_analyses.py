"""Additional analyses requested in review. Run after (or independently of)
rerun_analysis.py:  python referee_analyses.py   (about 5-6 minutes)
Writes referee_results.json.
"""
import json
import numpy as np
from scipy.stats import chi2 as chi2dist
import cepheid_common as cc

rng = np.random.default_rng(20261213)
d = cc.load_catalogue()
# host-to-host scatter of the metallicity slope, estimated by REML;
# all fits below use the covariance including this term
cc.TAU, _tau_grid, _tau_lnl = cc.fit_tau(d)
print(f"tau (REML) = {cc.TAU:.3f} mag/dex")
hosts_all = list(dict.fromkeys(d["host"]))
counts = {h: int((d["host"] == h).sum()) for h in hosts_all}
ss = cc.default_spline_setup(d)
LAM = 1e-3                                   # cross-validated penalty (rerun_analysis.py)
SN_HOSTS = [h for h in hosts_all if h not in ("LMC", "N4258", "M31")]
out = {}


def whitened(dd, model, setup=ss, lam=LAM):
    X, y, names, nmet, hf = cc.design(dd, model, None, setup)
    blocks = cc.whiten_blocks(dd)
    P = cc.penalty_matrix(names, nmet, lam, "curvature", setup) if model == "spline" else None
    return dict(Xw=cc.apply_whiten(blocks, X), yw=cc.apply_whiten(blocks, y),
                ldh=cc.logdet_half(blocks), P=P, names=names, nmet=nmet, blocks=blocks, X=X)


# ------------------------------------------------ 1. parametric bootstrap of the LRT
wl, ws = whitened(d, "linear"), whitened(d, "spline")
fl = cc.gls_w(wl["Xw"], wl["yw"], wl["ldh"])
fs = cc.gls_w(ws["Xw"], ws["yw"], ws["ldh"], ws["P"])
lr_obs = 2 * (fs["lnL"] - fl["lnL"])
mean_w = wl["Xw"] @ fl["beta"]               # linear-model expectation, whitened
mu_cols_l = [wl["names"].index("mu_" + h) for h in SN_HOSTS]
mu_cols_s = [ws["names"].index("mu_" + h) for h in SN_HOSTS]


def solve(Xw, yw, P=None):
    A = Xw.T @ Xw + (0 if P is None else P)
    b = np.linalg.solve(A, Xw.T @ yw)
    r = yw - Xw @ b
    return b, r @ r


NB = 4000
lr_sim, dmu_sim = np.empty(NB), np.empty(NB)
for k in range(NB):
    ysim = mean_w + rng.standard_normal(len(mean_w))
    bl, c2l = solve(wl["Xw"], ysim)
    bs, c2s = solve(ws["Xw"], ysim, ws["P"])
    # lnL difference = -(chi2_s - chi2_l)/2 (same covariance, same log-det)
    lr_sim[k] = c2l - c2s
    dmu_sim[k] = np.mean(bs[mu_cols_s] - bl[mu_cols_l])
out["LRT_observed"] = lr_obs
out["LRT_bootstrap_p"] = float((lr_sim >= lr_obs).mean())
out["LRT_chi2_p"] = float(chi2dist.sf(lr_obs, fs["edf"] - fl["edf"]))
out["LRT_null_mean"] = float(lr_sim.mean())
print(f"LRT obs {lr_obs:.2f}  bootstrap p {out['LRT_bootstrap_p']:.3f}  "
      f"chi2 p {out['LRT_chi2_p']:.3f}  null mean {lr_sim.mean():.2f}")

# ------------------------------------------------ 2. SN-host distances: spline - linear
dmu_obs = float(np.mean(fs["beta"][mu_cols_s] - fl["beta"][mu_cols_l]))
dmu_sig_gauss = float(dmu_sim.std())
# robust (wild) version: dmu is linear in the data, dmu = D @ y_w; its variance
# under the wild bootstrap of the linear-null residuals is sum_i D_i^2 u_i^2
Al_ = np.linalg.solve(wl["Xw"].T @ wl["Xw"], wl["Xw"].T)
As_ = np.linalg.solve(ws["Xw"].T @ ws["Xw"] + ws["P"], ws["Xw"].T)
gs_ = np.zeros(len(ws["names"])); gs_[mu_cols_s] = 1 / len(SN_HOSTS)
gl_ = np.zeros(len(wl["names"])); gl_[mu_cols_l] = 1 / len(SN_HOSTS)
Dvec = gs_ @ As_ - gl_ @ Al_
u_null = wl["yw"] - wl["Xw"] @ fl["beta"]
dmu_sig = float(np.sqrt(np.sum(Dvec ** 2 * u_null ** 2))) if cc.ROBUST else dmu_sig_gauss
fac = np.log(10) / 5 * 73.0
_dmu_h = fs["beta"][mu_cols_s] - fl["beta"][mu_cols_l]
_w_h = 1.0 / np.diag(fl["cov"])[mu_cols_l]             # inverse-variance weights
dmu_weighted = float(np.sum(_w_h * _dmu_h) / _w_h.sum())
out["SN_host_dmu"] = dict(mean_spline_minus_linear=dmu_obs, sigma_under_linear_null=dmu_sig,
                          weighted_mean=dmu_weighted, dH0_weighted=-np.log(10) / 5 * 73.0 * dmu_weighted,
                          median=float(np.median(_dmu_h)),
                          sigma_gaussian=dmu_sig_gauss,
                          dH0=-fac * dmu_obs, dH0_sigma=fac * dmu_sig,
                          per_host={h: float(fs["beta"][cs] - fl["beta"][cl])
                                    for h, cs, cl in zip(SN_HOSTS, mu_cols_s, mu_cols_l)})
print(f"SN hosts: <mu_spl - mu_lin> = {dmu_obs:+.4f} +- {dmu_sig:.4f} mag  "
      f"-> dH0 = {-fac*dmu_obs:+.2f} +- {fac*dmu_sig:.2f}")

# ------------------------------------------------ 3. paired leave-one-host-out comparison
cv_hosts = [h for h in hosts_all if h != cc.ANCHOR and counts[h] >= 15]


def loho(model, setup=ss, lam=LAM):
    per = {}
    for h in cv_hosts:
        r = cc.fit(cc.subset(d, d["host"] != h), model, lam, spline_setup=setup)
        dt = cc.subset(d, d["host"] == h)
        b = r["beta"]
        if model == "linear":
            pred = b[0] * (dt["logp"] - cc.LOGP_PIV) + b[1] * (dt["oh"] - cc.OH_SUN)
        else:
            B, _ = cc.spline_basis(dt["oh"], *setup)
            pred = b[0] * (dt["logp"] - cc.LOGP_PIV) + B @ b[1:1 + r["nmet"]]
        res = dt["W"] - pred
        per[h] = float(np.std(res - np.median(res)))
    return per


cl, cs = loho("linear"), loho("spline")


# likelihood-based (error-weighted) version: held-out chi^2 of each withheld host
# with its unknown distance modulus profiled out
def loho_chi2(model, setup=ss, lam=LAM):
    per = {}
    for h in cv_hosts:
        r = cc.fit(cc.subset(d, d["host"] != h), model, lam, spline_setup=setup)
        dt = cc.subset(d, d["host"] == h)
        b = r["beta"]
        if model == "linear":
            pred = b[0] * (dt["logp"] - cc.LOGP_PIV) + b[1] * (dt["oh"] - cc.OH_SUN)
        else:
            B, _ = cc.spline_basis(dt["oh"], *setup)
            pred = b[0] * (dt["logp"] - cc.LOGP_PIV) + B @ b[1:1 + r["nmet"]]
        res = dt["W"] - pred
        Ci = np.linalg.inv(cc.covariance(dt)); o = np.ones(len(res))
        per[h] = float(res @ Ci @ res - (o @ Ci @ res) ** 2 / (o @ Ci @ o))
    return per


xl, xs = loho_chi2("linear"), loho_chi2("spline")
dx = np.array([xl[h] - xs[h] for h in cv_hosts])
out["cv_chi2"] = dict(linear=float(sum(xl.values())), spline=float(sum(xs.values())),
                      gain=float(dx.sum()), gain_se=float(dx.std(ddof=1) * np.sqrt(len(dx))),
                      n_spline_better=int((dx > 0).sum()), n=len(dx),
                      n_stars=int(sum((d["host"] == h).sum() for h in cv_hosts)))
print("likelihood CV:", out["cv_chi2"])
diff = np.array([cl[h] - cs[h] for h in cv_hosts])   # >0: spline better
out["paired_cv"] = dict(mean=float(diff.mean()), se=float(diff.std(ddof=1) / np.sqrt(len(diff))),
                        n_spline_better=int((diff > 0).sum()), n=len(diff))
print("paired CV:", out["paired_cv"])

# ------------------------------------------------ 4. gamma host jackknife
jk = {}
for h in [h for h in hosts_all if h != cc.ANCHOR]:
    r = cc.fit(cc.subset(d, d["host"] != h), "linear")
    jk[h] = dict(gamma=float(r["beta"][1]), gamma_err=float(np.sqrt(r["cov"][1, 1])))
g = np.array([v["gamma"] for v in jk.values()])
nh = len(g)
out["gamma_jackknife"] = dict(per_host=jk, min=float(g.min()), max=float(g.max()),
                              jk_sigma=float(np.sqrt((nh - 1) / nh * ((g - g.mean()) ** 2).sum())),
                              argmin=min(jk, key=lambda k: jk[k]["gamma"]),
                              argmax=max(jk, key=lambda k: jk[k]["gamma"]))
print("gamma jackknife:", {k: v for k, v in out["gamma_jackknife"].items() if k != "per_host"})

# ------------------------------------------------ 5. single vs two geometric anchors
def anchored_fit(model, anchors):
    """All 22 hosts get a mu column, plus a global zero-point; anchors enter as
    Gaussian priors on their mu (so their distance errors are propagated)."""
    hosts_free = hosts_all                    # includes LMC
    X, _, names, nmet, _ = cc.design(d, model, hosts_free, ss)
    y = d["W"].copy()
    blocks = cc.whiten_blocks(d)
    Xw, yw = cc.apply_whiten(blocks, X), cc.apply_whiten(blocks, y)
    P = cc.penalty_matrix(names, nmet, LAM, "curvature", ss) if model == "spline" else None
    pri = []
    if "LMC" in anchors:
        pri.append((names.index("mu_LMC"), cc.MU_LMC, cc.SIG_MU_LMC))
    if "N4258" in anchors:
        pri.append((names.index("mu_N4258"), cc.MU_MASER, cc.SIG_MU_MASER))
    # zero-point is degenerate with the mu's; fix it with a weak prior
    pri.append((names.index("zp"), 0.0, 1e3))
    return cc.gls_w(Xw, yw, cc.logdet_half(blocks), P, pri), names


def anchored_operator(model, anchors):
    """Linear map beta = M @ y_aug of anchored_fit, for the error of the SN-host shift."""
    X, _, names, nmet, _ = cc.design(d, model, hosts_all, ss)
    blocks = cc.whiten_blocks(d)
    Xw, yw = cc.apply_whiten(blocks, X), cc.apply_whiten(blocks, d["W"].copy())
    P = cc.penalty_matrix(names, nmet, LAM, "curvature", ss) if model == "spline" else 0.0
    pri = []
    if "LMC" in anchors:
        pri.append((names.index("mu_LMC"), cc.MU_LMC, cc.SIG_MU_LMC))
    if "N4258" in anchors:
        pri.append((names.index("mu_N4258"), cc.MU_MASER, cc.SIG_MU_MASER))
    pri.append((names.index("zp"), 0.0, 1e3))
    ex = np.zeros((len(pri), len(names))); ey = np.zeros(len(pri))
    for k, (c, v, s) in enumerate(pri):
        ex[k, c] = 1 / s; ey[k] = v / s
    Xa, ya = np.vstack([Xw, ex]), np.r_[yw, ey]
    M = np.linalg.solve(Xa.T @ Xa + P, Xa.T)
    g = np.zeros(len(names)); g[[names.index("mu_" + h) for h in SN_HOSTS]] = 1 / len(SN_HOSTS)
    return g @ M, Xa, ya, M


anch = {}
for key, anchors in (("LMC", ["LMC"]), ("LMC+N4258", ["LMC", "N4258"]), ("N4258", ["N4258"])):
    rl, nl = anchored_fit("linear", anchors)
    rs, ns = anchored_fit("spline", anchors)
    st = 2 * (rs["lnL"] - rl["lnL"])
    # mean spline-minus-linear shift of the 19 SN-host distances, with a
    # wild-type (heteroscedasticity-robust) uncertainty under the linear model
    g_s, _, ya_s, _ = anchored_operator("spline", anchors)
    g_l, Xa_l, ya_l, M_l = anchored_operator("linear", anchors)
    Dg = g_s - g_l
    u_l = ya_l - Xa_l @ (M_l @ ya_l)
    dmu_a = float(Dg @ ya_s)
    sd_a = float(np.sqrt(np.sum(Dg ** 2 * u_l ** 2)))
    anch[key] = dict(gamma=float(rl["beta"][1]), gamma_err=float(np.sqrt(rl["cov"][1, 1])),
                     slope=float(rl["beta"][0]), LRT=st,
                     LRT_p=float(chi2dist.sf(st, rs["edf"] - rl["edf"])),
                     SN_dmu=dmu_a, SN_dmu_err=sd_a,
                     dH0=-np.log(10) / 5 * 73.0 * dmu_a, dH0_err=np.log(10) / 5 * 73.0 * sd_a)
out["anchors"] = anch
print("anchors:", anch)

# ------------------------------------------------ 6. number of interior knots
lams = [0.0, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]
cv_lin_mean = float(np.mean(list(cl.values())))
knots = {}
for nk in (2, 3, 4, 5):
    setup = cc.default_spline_setup(d, n_inner=nk)
    best = None
    for lam in lams:
        c = float(np.mean(list(loho("spline", setup, lam).values())))
        if best is None or c < best[1]:
            best = (lam, c)
    lam_k, cv_k = best
    a = cc.fit(d, "linear"); b = cc.fit(d, "spline", lam_k, spline_setup=setup)
    st = 2 * (b["lnL"] - a["lnL"])
    dn = cc.subset(d, d["host"] != "N4258")
    rb = cc.fit(dn, "spline", lam_k, spline_setup=cc.default_spline_setup(dn, n_inner=nk))
    mu, s = cc.predict_host_mu(d, rb, "N4258", "spline")
    knots[nk] = dict(lam=lam_k, edf=b["edf"], cv_gain=cv_lin_mean - cv_k, LRT=st,
                     LRT_p=float(chi2dist.sf(st, b["edf"] - a["edf"])),
                     dAIC=float(2 * b["edf"] - 2 * b["lnL"] - (2 * a["edf"] - 2 * a["lnL"])),
                     mu_N4258=mu, mu_err=float(np.hypot(s, cc.SIG_MU_LMC)))
    print(f"knots={nk}: {knots[nk]}")
out["knots"] = knots

# ------------------------------------------------ 7. calibration of the error model
# Is the observed host-jackknife scatter of gamma consistent with the covariance
# used in the fits? Simulate from the linear model and recompute the jackknife.
def jk_sigma_of(yraw):
    gs = []
    for h in [h for h in hosts_all if h != cc.ANCHOR]:
        m = d["host"] != h
        r = cc.fit(cc.subset(d, m), "linear", y_override=yraw[m])
        gs.append(r["beta"][1])
    gs = np.array(gs); n = len(gs)
    return np.sqrt((n - 1) / n * ((gs - gs.mean()) ** 2).sum())


calib = {}
tau_ml = cc.TAU
for tau in (0.0, tau_ml):
    cc.TAU = tau
    # observed jackknife scatter of gamma with this covariance
    gobs = []
    for h in [h for h in hosts_all if h != cc.ANCHOR]:
        gobs.append(cc.fit(cc.subset(d, d["host"] != h), "linear")["beta"][1])
    gobs = np.array(gobs); n = len(gobs)
    obs = float(np.sqrt((n - 1) / n * ((gobs - gobs.mean()) ** 2).sum()))
    ft = cc.fit(d, "linear")
    blocks_full = cc.whiten_blocks(d)
    mean_raw = ft["X"] @ ft["beta"]
    jk_null = []
    for _ in range(300):
        u = rng.standard_normal(len(mean_raw))
        e = np.empty_like(u)
        for idx, L in blocks_full:
            e[idx] = L @ u[idx]
        jk_null.append(jk_sigma_of(mean_raw + e))
    jk_null = np.array(jk_null)
    calib[f"tau={tau:.2f}"] = dict(observed=obs, formal=float(np.sqrt(ft["cov"][1, 1])),
                                   null_median=float(np.median(jk_null)),
                                   null_p=float((jk_null >= obs).mean()))
cc.TAU = tau_ml
out["jackknife_calibration"] = calib
print("jackknife calibration:", calib)

# ------------------------------------------------ 8. sensitivity to tau
def bootstrap_lrt(nsim=2000):
    Xl, _, nl, _, _ = cc.design(d, "linear"); Xs, _, ns, nm, _ = cc.design(d, "spline", None, ss)
    bl = cc.whiten_blocks(d)
    Xlw, Xsw = cc.apply_whiten(bl, Xl), cc.apply_whiten(bl, Xs)
    P = cc.penalty_matrix(ns, nm, LAM, "curvature", ss)
    lfit = cc.fit(d, "linear"); sfit = cc.fit(d, "spline", LAM, spline_setup=ss)
    lr_o = 2 * (sfit["lnL"] - lfit["lnL"])
    ci = [nl.index("mu_" + h) for h in SN_HOSTS]; cj = [ns.index("mu_" + h) for h in SN_HOSTS]
    Al = np.linalg.inv(Xlw.T @ Xlw); As = np.linalg.inv(Xsw.T @ Xsw + P)
    mw = Xlw @ lfit["beta"]; lrs, dms = [], []
    for _ in range(nsim):
        yy = mw + rng.standard_normal(len(mw))
        b1 = Al @ Xlw.T @ yy; b2 = As @ Xsw.T @ yy
        r1 = yy - Xlw @ b1; r2 = yy - Xsw @ b2
        lrs.append(r1 @ r1 - r2 @ r2); dms.append(np.mean(b2[cj] - b1[ci]))
    dmu = np.mean(sfit["beta"][cj] - lfit["beta"][ci])
    return lfit, lr_o, float((np.array(lrs) >= lr_o).mean()), dmu, float(np.std(dms))


tau_main = cc.TAU
sens = {}
for tau in (0.0, 0.28, 0.46, tau_main, 0.75):
    cc.TAU = tau
    lfit, lr_o, pb, dmu, sdm = bootstrap_lrt()
    a_, b_ = loho("linear"), loho("spline")
    dd = np.array([a_[h] - b_[h] for h in cv_hosts])
    dn = cc.subset(d, d["host"] != "N4258")
    ml_, _ = cc.predict_host_mu(d, cc.fit(dn, "linear"), "N4258", "linear")
    ms_, _ = cc.predict_host_mu(d, cc.fit(dn, "spline", LAM, spline_setup=cc.default_spline_setup(dn)),
                                "N4258", "spline")
    sens[f"{tau:.2f}"] = dict(gamma=float(lfit["beta"][1]), gamma_err=float(np.sqrt(lfit["cov"][1, 1])),
                              LRT=lr_o, p_boot=pb, cv_gain=float(dd.mean()),
                              cv_se=float(dd.std(ddof=1) / np.sqrt(len(dd))),
                              mu_lin=ml_, mu_spl=ms_, dH0=-fac * dmu, dH0_err=fac * sdm)
    print(f"tau={tau:.2f}:", sens[f"{tau:.2f}"])
cc.TAU = tau_main
out["tau_sensitivity"] = sens

# ------------------------------------------------ 9. wild bootstrap of the LRT
# The parametric bootstrap assumes the tabulated errors are exact and Gaussian.
# The restricted wild bootstrap resamples the signs of the null-model residuals
# instead, so it remains valid if the errors are mis-scaled or non-Gaussian.
def wild_lrt(setup, lam, nsim=4000):
    Xl, yl, _, _, _ = cc.design(d, "linear"); Xs, _, ns_, nm_, _ = cc.design(d, "spline", None, setup)
    bl = cc.whiten_blocks(d)
    Xlw, Xsw, yw = cc.apply_whiten(bl, Xl), cc.apply_whiten(bl, Xs), cc.apply_whiten(bl, yl)
    P = cc.penalty_matrix(ns_, nm_, lam, "curvature", setup)
    Hl = Xlw @ np.linalg.solve(Xlw.T @ Xlw, Xlw.T)
    Hs = Xsw @ np.linalg.solve(Xsw.T @ Xsw + P, Xsw.T)
    I = np.eye(len(yw))
    A = (I - Hl).T @ (I - Hl) - (I - Hs).T @ (I - Hs)      # LR statistic = y^T A y
    u = (I - Hl) @ yw; mw = Hl @ yw; lr_o = float(yw @ A @ yw)
    res = {"LRT": lr_o, "null_mean_gauss": float(np.trace(A @ (I - Hl))),
           "null_mean_wild": float(np.sum(np.diag(A) * u ** 2))}
    a, b = (1 - np.sqrt(5)) / 2, (1 + np.sqrt(5)) / 2; pa = (np.sqrt(5) + 1) / (2 * np.sqrt(5))
    for name in ("rademacher", "mammen"):
        st = np.empty(nsim)
        for k in range(nsim):
            v = rng.choice([-1.0, 1.0], len(u)) if name == "rademacher" else \
                np.where(rng.random(len(u)) < pa, a, b)
            yy = mw + u * v
            st[k] = yy @ A @ yy
        res["p_" + name] = float((st >= lr_o).mean())
    # per-host contribution to the excess null variance
    w = np.diag(A) * (u ** 2 - (1 - np.diag(Hl)))
    res["excess_by_host"] = {h: float(w[d["host"] == h].sum()) for h in hosts_all}
    return res


wild = {"main": wild_lrt(ss, LAM)}
for nk, kv in out["knots"].items():
    wild[f"knots={nk}"] = wild_lrt(cc.default_spline_setup(d, n_inner=int(nk)), kv["lam"], nsim=2000)
out["wild_bootstrap"] = wild
for k, v in wild.items():
    print("wild", k, {kk: (round(vv, 3) if isinstance(vv, float) else "...") for kk, vv in v.items()})

# per-host calibration of the tabulated errors (std of standardised residuals)
fl_ = cc.fit(d, "linear")
rstd = (fl_["y"] - fl_["X"] @ fl_["beta"]) / d["sW"]
out["error_calibration_by_host"] = {h: float(rstd[d["host"] == h].std()) for h in hosts_all}


# ------------------------------------------------ 10. nested cross-validation
# lambda chosen separately for each withheld host, using only the other hosts
def _held_std(train, test, model, lam):
    f = cc.fit(train, model, lam, spline_setup=ss); b = f["beta"]
    if model == "linear":
        p = b[0] * (test["logp"] - cc.LOGP_PIV) + b[1] * (test["oh"] - cc.OH_SUN)
    else:
        B, _ = cc.spline_basis(test["oh"], *ss)
        p = b[0] * (test["logp"] - cc.LOGP_PIV) + B @ b[1:1 + f["nmet"]]
    return float(np.std(test["W"] - p))


_lams = [0.0, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]
_ng, _chosen = [], []
for h in cv_hosts:
    outer = cc.subset(d, d["host"] != h); test = cc.subset(d, d["host"] == h)
    inner = [g for g in cv_hosts if g != h]
    lam_h = min(_lams, key=lambda lam: np.mean([
        _held_std(cc.subset(outer, outer["host"] != g), cc.subset(outer, outer["host"] == g), "spline", lam)
        for g in inner]))
    _chosen.append(lam_h)
    _ng.append(_held_std(outer, test, "linear", 0.0) - _held_std(outer, test, "spline", lam_h))
_ng = np.array(_ng)
out["nested_cv"] = dict(gain=float(_ng.mean()), se=float(_ng.std(ddof=1) / np.sqrt(len(_ng))),
                        n_spline_better=int((_ng > 0).sum()), lambdas_chosen=[float(x) for x in _chosen])
print("nested CV:", {k: v for k, v in out["nested_cv"].items() if k != "lambdas_chosen"},
      "lambdas:", sorted(set(_chosen)))


# ------------------------------------------------ 11. error convention
# Riess et al. (2016) define the total m_H^W uncertainty as the quadrature sum of
# NIR photometric, colour, intrinsic-width and random-phase terms. If the
# tabulated H-band sigma already contains the colour term, adding R*sigma(V-I)
# (as done throughout) counts it twice. Repeat the key tests without it.
d_main = d
d = dict(d_main)
d["sW"] = np.sqrt(d_main["sW"] ** 2 - (cc.R_WES * d_main["sVI"]) ** 2)
tau_alt = cc.fit_tau(d)[0]
cc.TAU = tau_alt
lf_a, lr_a, pb_a, dmu_a, sdm_a = bootstrap_lrt()
w_a = wild_lrt(ss, LAM, nsim=2000)
ga, _, ya_g, _ = anchored_operator("spline", ["LMC", "N4258"])
gl, _, yl_g, _ = anchored_operator("linear", ["LMC", "N4258"])
out["no_colour_term"] = dict(
    tau=float(tau_alt), slope=float(lf_a["beta"][0]), gamma=float(lf_a["beta"][1]),
    gamma_err=float(np.sqrt(lf_a["cov"][1, 1])), LRT=lr_a, p_boot=pb_a,
    p_wild=w_a["p_rademacher"], SN_dmu_LMC=float(dmu_a), dH0_LMC=-fac * dmu_a,
    SN_dmu_two_anchors=float(ga @ ya_g - gl @ yl_g),
    dH0_two_anchors=-fac * float(ga @ ya_g - gl @ yl_g))
print("no colour term:", out["no_colour_term"])
d = d_main
cc.TAU = tau_main

with open("referee_results.json", "w") as f:
    json.dump(out, f, indent=2, default=float)
