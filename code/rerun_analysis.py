"""Re-run of every number and figure in the paper that changed after review.

Run in Colab or locally:
    pip install numpy scipy matplotlib
    python rerun_analysis.py
It downloads the public SH0ES file on first use, prints every number used in
the paper, writes results.json, and saves fig1..fig4 as PDF and PNG in figs/.
"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import chi2 as chi2dist
import cepheid_common as cc

os.makedirs("figs", exist_ok=True)
out = {}

d = cc.load_catalogue()
# host-to-host scatter of the metallicity slope, estimated by REML;
# all fits below use the covariance including this term
cc.TAU, _tau_grid, _tau_lnl = cc.fit_tau(d)
print(f"tau (REML) = {cc.TAU:.3f} mag/dex")
hosts_all = list(dict.fromkeys(d["host"]))
counts = {h: int((d["host"] == h).sum()) for h in hosts_all}
mean_oh = {h: float(d["oh"][d["host"] == h].mean()) for h in hosts_all}
out["n_parsed"], out["n_after_cut"] = d["n_parsed"], int(len(d["W"]))
_ok = _tau_grid[_tau_lnl > _tau_lnl.max() - 0.5]
_tml, _g2, _l2 = cc.fit_tau(d, method="ml")
_ok2 = _g2[_l2 > _l2.max() - 0.5]
out["tau"] = dict(reml=float(cc.TAU), lo=float(_ok.min()), hi=float(_ok.max()),
                  dlnL_reml_vs_zero=float(_tau_lnl.max() - _tau_lnl[0]),
                  ml=float(_tml), ml_lo=float(_ok2.min()), ml_hi=float(_ok2.max()),
                  dlnL_ml_vs_zero=float(_l2.max() - _l2[0]))
# fit without the random-slope term, for comparison with the original analysis
_lin0 = cc.fit(d, "linear") if cc.TAU == 0 else None
_tsave = cc.TAU; cc.TAU = 0.0
_l0 = cc.fit(d, "linear"); out["linear_tau0"] = dict(gamma=float(_l0["beta"][1]),
    gamma_err=float(np.sqrt(_l0["cov"][1, 1])), lnL=float(_l0["lnL"]), chi2_red=float(_l0["chi2_red"]))
cc.TAU = _tsave
ss = cc.default_spline_setup(d)
out["spline_range"] = [float(ss[1]), float(ss[2])]
out["spline_knots"] = [float(k) for k in ss[0]]

# ------------------------------------------------------------------ 1. baseline
lin = cc.fit(d, "linear")
e = np.sqrt(np.diag(lin["cov"]))
out["linear"] = dict(slope=lin["beta"][0], slope_err=e[0], gamma=lin["beta"][1],
                     gamma_err=e[1], chi2_red=lin["chi2_red"], lnL=lin["lnL"],
                     npar=lin["edf"], AIC=2 * lin["edf"] - 2 * lin["lnL"])

# ------------------------------------------------- 2. penalty chosen by LOHO CV
cv_hosts = [h for h in hosts_all if h != cc.ANCHOR and counts[h] >= 15]


def loho_scatter(model, lam):
    """Leave-one-host-out: fit without host h, predict its stars with the frozen
    slope and metallicity term, report the std of residuals about their median
    (the host distance is unknown and only shifts the residuals, which the
    standard deviation ignores, so only the shape is tested)."""
    per = {}
    for h in cv_hosts:
        r = cc.fit(cc.subset(d, d["host"] != h), model, lam, spline_setup=ss)
        dt = cc.subset(d, d["host"] == h)
        b = r["beta"]
        if model == "linear":
            pred = b[0] * (dt["logp"] - cc.LOGP_PIV) + b[1] * (dt["oh"] - cc.OH_SUN)
        else:
            B, _ = cc.spline_basis(dt["oh"], *ss)
            pred = b[0] * (dt["logp"] - cc.LOGP_PIV) + B @ b[1:1 + r["nmet"]]
        res = dt["W"] - pred
        per[h] = float(np.std(res - np.median(res)))
    return per


lams = [0.0, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]
cv_lin = loho_scatter("linear", 0.0)
cv_curve = []
for lam in lams:
    per = loho_scatter("spline", lam)
    r = cc.fit(d, "spline", lam, spline_setup=ss)
    cv_curve.append(dict(lam=lam, cv=float(np.mean(list(per.values()))), edf=r["edf"],
                         lnL=r["lnL"]))
    print(f"lam={lam:<8g} CV={cv_curve[-1]['cv']:.5f}  edf={r['edf']:.2f}  lnL={r['lnL']:.2f}")
best = min(cv_curve, key=lambda c: c["cv"])
lam_best = best["lam"]
out["cv_curve"] = cv_curve
out["cv_linear"] = float(np.mean(list(cv_lin.values())))
out["cv_spread"] = float(max(c["cv"] for c in cv_curve) - min(c["cv"] for c in cv_curve))
out["lam_best"] = lam_best

spl = cc.fit(d, "spline", lam_best, spline_setup=ss)
es = np.sqrt(np.diag(spl["cov"]))
out["spline"] = dict(lam=lam_best, slope=spl["beta"][0], slope_err=es[0],
                     chi2_red=spl["chi2_red"], lnL=spl["lnL"], npar=spl["edf"],
                     AIC=2 * spl["edf"] - 2 * spl["lnL"])
out["dAIC"] = out["spline"]["AIC"] - out["linear"]["AIC"]
# likelihood-ratio test (exact nesting: linear = spline with lam -> infinity)
lr = 2 * (spl["lnL"] - lin["lnL"])
ddf = spl["edf"] - lin["edf"]
out["LRT"] = dict(stat=lr, ddf=ddf, p=float(chi2dist.sf(lr, ddf)))
# leave-one-host-out stability of the LRT (is one host driving it?)
lrt_jk = {}
for h in [h for h in hosts_all if h != cc.ANCHOR]:
    sub = cc.subset(d, d["host"] != h)
    a_ = cc.fit(sub, "linear"); b_ = cc.fit(sub, "spline", lam_best, spline_setup=ss)
    st = 2 * (b_["lnL"] - a_["lnL"])
    lrt_jk[h] = dict(stat=st, p=float(chi2dist.sf(st, b_["edf"] - a_["edf"])))
out["LRT_jackknife_p_range"] = [min(v["p"] for v in lrt_jk.values()),
                                max(v["p"] for v in lrt_jk.values())]
out["LRT_jackknife"] = lrt_jk
cv_spl = loho_scatter("spline", lam_best)
out["cv_spline_best"] = float(np.mean(list(cv_spl.values())))

# ----------------------------------------- 3. curve with 1-sigma band (Fig. 1)
x = np.linspace(d["oh"].min(), d["oh"].max(), 400)
Bx, _ = cc.spline_basis(x, *ss)
Bd, _ = cc.spline_basis(d["oh"], *ss)
Bmean = Bd.mean(axis=0)                      # "deviation from sample mean"
k = spl["nmet"]
a, V = spl["beta"][1:1 + k], spl["cov"][1:1 + k, 1:1 + k]
G = Bx - Bmean
f = G @ a
sf = np.sqrt(np.einsum("ij,jk,ik->i", G, V, G))
lin_line = lin["beta"][1] * (x - d["oh"].mean())
out["spline_band_median"] = float(np.median(sf))
out["spline_peak_to_peak"] = float(f.max() - f.min())

fig, ax = plt.subplots(figsize=(6.4, 4.2))
ax.fill_between(x, f - sf, f + sf, color="#4a74b4", alpha=0.18, lw=0,
                label=r"spline $\pm1\sigma$")
ax.plot(x, f, color="#3b64ad", lw=2.2, label="spline (non-parametric)")
ax.plot(x, lin_line, "--", color="0.55", lw=1.6,
        label=rf"linear, $\gamma$ = {lin['beta'][1]:.3f}")
ax.axhline(0, color="0.6", lw=0.8)
for xe in ss[1:]:
    ax.axvline(xe, color="0.8", lw=0.8, ls=":")
for h in hosts_all:
    xh = mean_oh[h]
    gh = cc.spline_basis(np.array([xh]), *ss)[0][0] - Bmean
    ax.scatter(xh, gh @ a, s=8 + 1.1 * counts[h], color="#3b64ad", edgecolor="white",
               lw=0.8, zorder=3)
for h, dx, dy in [("LMC", 0, 0.012), ("N4258", 0, -0.03), ("M101", -0.04, 0.012),
                  ("N2442", 0, -0.018)]:
    gh = cc.spline_basis(np.array([mean_oh[h]]), *ss)[0][0] - Bmean
    ax.annotate(f"{h}: {counts[h]}", (mean_oh[h], gh @ a),
                xytext=(mean_oh[h] + dx, gh @ a + dy), fontsize=8, color="0.3",
                ha="center")
ax.scatter([], [], s=60, color="#3b64ad", edgecolor="white",
           label=r"host means (placed on curve; area $\propto N$)")
ax.set_xlabel(r"$12+\log({\rm O/H})$")
ax.set_ylabel(r"metallicity term $\Delta W$, deviation from mean [mag]")
ax.legend(fontsize=7.5, frameon=False, loc="upper center")
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(f"figs/fig1_metallicity_term.{ext}", dpi=200)
plt.close(fig)

# ------------------------------------- 4. blind NGC 4258 prediction (Fig. 2)
# Strictly withheld: tau and lambda are re-estimated without NGC 4258, so that no
# information from the target galaxy enters the calibration.
dn = cc.subset(d, d["host"] != "N4258")
ss_n = cc.default_spline_setup(dn)      # spline range and knots from the other 21 hosts only
_tau_full = cc.TAU
cc.TAU, _, _ = cc.fit_tau(dn)
_cvh_n = [h for h in cv_hosts if h != "N4258"]


def _loho_n(lam):
    v = []
    for h in _cvh_n:
        r = cc.fit(cc.subset(dn, dn["host"] != h), "spline", lam, spline_setup=ss_n)
        dt = cc.subset(dn, dn["host"] == h)
        B, _ = cc.spline_basis(dt["oh"], *ss_n)
        v.append(np.std(dt["W"] - (r["beta"][0] * (dt["logp"] - cc.LOGP_PIV) + B @ r["beta"][1:1 + r["nmet"]])))
    return np.mean(v)


lam_blind = min(lams, key=_loho_n)
out["blind_setup"] = dict(tau=float(cc.TAU), lam=lam_blind, knots=[float(k) for k in ss_n[0]],
                         range=[float(ss_n[1]), float(ss_n[2])])
blind = {}
for model in ("linear", "spline"):
    r = cc.fit(dn, model, lam_blind if model == "spline" else 0.0, spline_setup=ss_n)
    mu, s_fit = cc.predict_host_mu(d, r, "N4258", model)
    s_tot = float(np.hypot(s_fit, cc.SIG_MU_LMC))
    comb = float(np.hypot(s_tot, cc.SIG_MU_MASER))
    blind[model] = dict(mu=mu, sigma_fit=s_fit, sigma_total=s_tot,
                        offset=mu - cc.MU_MASER, n_sigma=(mu - cc.MU_MASER) / comb)
out["blind"] = blind
cc.TAU = _tau_full

fig, ax = plt.subplots(figsize=(6.4, 2.6))
ax.axvspan(cc.MU_MASER - cc.SIG_MU_MASER, cc.MU_MASER + cc.SIG_MU_MASER,
           color="0.85", label=r"maser $\pm1\sigma$")
ax.axvline(cc.MU_MASER, color="0.4", lw=1)
for i, (model, col) in enumerate([("linear", "0.35"), ("spline", "#3b64ad")]):
    b = blind[model]
    ax.errorbar(b["mu"], 1 - i, xerr=b["sigma_total"], fmt="o", color=col, capsize=4,
                label=f"{model}: {b['mu']:.3f} $\\pm$ {b['sigma_total']:.3f}")
ax.set_yticks([1, 0]); ax.set_yticklabels(["linear", "spline"]); ax.set_ylim(-0.7, 1.7)
ax.set_xlabel(r"distance modulus of NGC 4258 [mag]")
ax.legend(fontsize=7.5, frameon=False, loc="upper right")
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(f"figs/fig2_blind_n4258.{ext}", dpi=200)
plt.close(fig)

# ----------------------------------------- 5. LOHO per host (Fig. 4)
order = sorted(cv_hosts, key=lambda h: mean_oh[h])
fig, ax = plt.subplots(figsize=(7.0, 3.0))
xs = np.arange(len(order))
ax.plot(xs, [cv_lin[h] for h in order], "s--", color="0.45", ms=4, label="linear")
ax.plot(xs, [cv_spl[h] for h in order], "o-", color="#3b64ad", ms=4, label="spline")
ax.set_xticks(xs); ax.set_xticklabels([f"{h}\n{mean_oh[h]:.2f}" for h in order],
                                      fontsize=6, rotation=0)
ax.set_ylabel("held-out scatter [mag]")
ax.set_xlabel(r"host (ordered by mean $12+\log({\rm O/H})$)")
ax.legend(fontsize=8, frameon=False)
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(f"figs/fig4_logo_cv.{ext}", dpi=200)
plt.close(fig)

# ----------------------------------------- 6. CV curve vs lambda (Fig. 3)
fig, ax = plt.subplots(figsize=(4.6, 3.0))
lp = [c["lam"] if c["lam"] > 0 else 1e-6 for c in cv_curve]
ax.semilogx(lp, [c["cv"] for c in cv_curve], "o-", color="#3b64ad", label="spline")
ax.axhline(out["cv_linear"], ls="--", color="0.5", label=r"linear ($\lambda\to\infty$)")
ax2 = ax.twiny()
ax2.set_xscale("log"); ax2.set_xlim(ax.get_xlim())
ax2.set_xticks(lp[::2]); ax2.set_xticklabels([f"{c['edf']:.1f}" for c in cv_curve][::2],
                                              fontsize=7)
ax2.set_xlabel("effective dimension", fontsize=8)
ax.set_xlabel(r"curvature penalty $\lambda$ (leftmost point: $\lambda=0$)")
ax.set_ylabel("mean held-out scatter [mag]")
ax.legend(fontsize=7.5, frameon=False)
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(f"figs/fig3_cv_lambda.{ext}", dpi=200)
plt.close(fig)

# ----------------------------------------- 7. H0 bounds
H0 = 73.0
fac = np.log(10) / 5
out["H0_bounds"] = dict(
    from_blind_difference=H0 * fac * abs(blind["spline"]["mu"] - blind["linear"]["mu"]),
    from_sigma_gamma_spline_range=H0 * fac * out["linear"]["gamma_err"] * (ss[2] - ss[1]),
    from_sigma_gamma_LMC_to_mean=H0 * fac * out["linear"]["gamma_err"] * (d["oh"].mean() - mean_oh["LMC"]),
    tension=73.0 - 67.4)

# ----------------------------------------- 8. robustness
rob = {}
for s in (0.01, 0.10):
    r = cc.fit(d, "linear", sig_sys=s)
    rob[f"sig_sys_{s}"] = dict(slope=r["beta"][0], gamma=r["beta"][1])
dcut = cc.subset(d, d["logp"] >= 1.0)
r = cc.fit(dcut, "linear")
rob["logP>=1.0"] = dict(n_removed=int(len(d["W"]) - len(dcut["W"])), slope=r["beta"][0],
                        gamma=r["beta"][1], gamma_err=float(np.sqrt(r["cov"][1, 1])))
out["robustness"] = rob
out["host_counts"], out["host_mean_oh"] = counts, mean_oh

with open("results.json", "w") as fjs:
    json.dump(out, fjs, indent=2, default=float)
print(json.dumps({k: v for k, v in out.items() if k not in ("host_counts", "host_mean_oh",
                                                            "cv_curve")},
                 indent=2, default=float))
