# Testing the linearity of the metallicity term in the Cepheid Leavitt law — analysis code

Reproduces every number and figure in the paper from the public SH0ES 2022 release
(file `R22_orig19_NIR.wm31.out` from https://github.com/PantheonPlusSH0ES/DataRelease,
downloaded automatically on first run).

## Quick start

Open `cepheid_metallicity_analysis.ipynb` in Google Colab or Jupyter and choose
"Run all". It contains all the code below, with outputs and figures already shown.
Runtime: about 7–8 minutes.

Or from the command line:

```
pip install numpy scipy matplotlib
python rerun_analysis.py      # about 1 minute
python referee_analyses.py    # about 6–7 minutes
```

## Files

- `cepheid_common.py` — data loading (removes the duplicated M31 rows, applies the period
  cut), the covariance matrix including the random host-specific metallicity slope (tau,
  estimated by REML), GLS fitting with robust (sandwich) uncertainties, the spline basis
  and curvature penalty, and the withheld-galaxy distance prediction.
- `rerun_analysis.py` — linear and spline fits, penalty choice by leave-one-host-out
  cross-validation, model comparison, the withheld NGC 4258 prediction (tau and lambda
  re-estimated without NGC 4258), H0 bounds, robustness checks. Writes `results.json` and
  `figs/fig1`–`fig4` (PDF and PNG), numbered as in the paper.
- `referee_analyses.py` — parametric and wild bootstrap of the likelihood-ratio test,
  shift of the supernova-host distances and of H0, paired and likelihood-based
  cross-validation (also nested), error-convention check, injection test, host jackknife of gamma, one vs two anchors, number of spline knots,
  calibration of the error model, and sensitivity of all results to tau. Writes
  `referee_results.json`.
- `results.json`, `referee_results.json` — the outputs used in the paper. All random
  numbers use fixed seeds, so a fresh run reproduces these files exactly.
