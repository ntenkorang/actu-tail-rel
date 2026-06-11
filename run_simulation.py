import argparse
import time
import os
import sys
import numpy as np
import pandas as pd
import warnings
"""
run_simulation.py
=================
Main script for the five simulation experiments.

Usage
-----
    python run_simulation.py                  # full study
    python run_simulation.py --quick          # fast smoke test
    python run_simulation.py --exp 1          # single experiment

Outputs
-------
    outputs/exp1_diagnostic.csv
    outputs/exp2_weights.csv
    outputs/exp3_capital.csv
    outputs/exp4_sensitivity.csv
    outputs/exp5_tradeoff.csv
    outputs/figures/                          # all figures

Reference
---------
"Robustness versus Tail Preservation in Solvency Capital
 Estimation", """

import os
# Robust src/ path resolution for both scripts and Jupyter notebooks
def _find_src():
    candidates = [
        # 1. Same directory as this file (script mode)
        os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src')
        if '__file__' in dir() else None,
        # 2. Current working directory / src  (Jupyter mode)
        os.path.join(os.getcwd(), 'src'),
        # 3. Parent of cwd / src
        os.path.join(os.path.dirname(os.getcwd()), 'src'),
    ]
    for c in candidates:
        if c and os.path.isdir(c):
            return c
    raise RuntimeError(
        "Cannot find src/ directory.\n"
        "Please run from inside the repo/ folder, or add:\n"
        "  import sys; sys.path.insert(0, '/path/to/repo/src')")

_SRC = _find_src()
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from dgp        import (make_covariates, GENERATORS, contaminate,
                         ground_truth_var_es)
from diagnostics import (parameter_influence, tail_impact_score,
                          standardise, conflict_index,
                          quadrant_classification, diagnostic_correlation)
from weights     import all_weights, weight_ratio
from bootstrap   import (fit_tweedie_glm, bootstrap_capital,
                          capital_adequacy_rate, relative_bias)


# ──────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────

DISTS   = ['tweedie', 'lognormal', 'pareto', 'burr']
NS      = [250, 500]
ALPHAS  = [0.99, 0.995]
EPS     = [0.00, 0.01, 0.02, 0.05, 0.10]
CTYPES  = ['vertical', 'moderate', 'leverage']
METHODS = ['classical', 'ifb', 'combined_penalty',
           'tail_protected', 'trimmed']

DEFAULTS = dict(kappa1=1.0, kappa2=1.0, gamma=1.0, cap=3.0)

OUT_DIR = os.path.join(_SRC, "..", "outputs")
FIG_DIR = os.path.join(OUT_DIR, 'figures')
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)


# ──────────────────────────────────────────────────────────────────
# Single replication
# ──────────────────────────────────────────────────────────────────

def one_rep(dist, n, epsilon, ctype, alpha, seed,
            B_tis=800, B_boot=400, **kwargs):
    """
    Run one Monte Carlo replication.

    Returns dict with diagnostics and capital estimates for all
    five resampling methods, or None if the GLM did not converge.
    """
    X0 = make_covariates(n, seed=seed)
    Y0 = GENERATORS[dist](n, X0, seed=seed + 1)

    if epsilon > 0:
        Yc, Xc, _ = contaminate(Y0, X0, epsilon, ctype, seed=seed+2)
    else:
        Yc, Xc = Y0.copy(), X0.copy()

    try:
        res = fit_tweedie_glm(Yc, Xc)
        if not res.converged:
            return None
    except Exception:
        return None

    I_i = parameter_influence(res, Yc, Xc)
    Tv, _, _, _ = tail_impact_score(
        Yc, Xc, res, alpha=alpha, B=B_tis, seed=seed+3)

    r_corr, _ = diagnostic_correlation(I_i, Tv)
    _, quad_props = quadrant_classification(I_i, Tv)

    ws = all_weights(I_i, Tv, Yc, **{k: kwargs.get(k, v)
                                      for k, v in DEFAULTS.items()})

    out = {'r_corr': r_corr, 'quad_props': quad_props}
    for m, w in ws.items():
        wr       = weight_ratio(w, Tv)
        var_, es_, _ = bootstrap_capital(
            Yc, Xc, res, alpha=alpha, B=B_boot,
            weights=w, seed=seed+4)
        out[m] = {'var': var_, 'es': es_, 'wr': wr}

    return out


# ──────────────────────────────────────────────────────────────────
# Experiment 1: Diagnostic Separation
# ──────────────────────────────────────────────────────────────────

def exp1_diagnostic_separation(n_reps=50, n=500, alpha=0.995,
                                 quick=False):
    """r(I_i, TIS_i) and quadrant proportions."""
    if quick:
        n_reps = 5
    rows = []
    for dist in DISTS:
        for eps, ctype in [(0.0,'clean'),(0.05,'vertical'),
                            (0.05,'moderate'),(0.05,'leverage')]:
            rs, hi_I_lo_T, lo_I_hi_T = [], [], []
            for rep in range(n_reps):
                seed = rep * 1000
                r = one_rep(dist, n, eps,
                            ctype if eps > 0 else 'vertical',
                            alpha, seed, B_tis=600, B_boot=300)
                if r is None:
                    continue
                rs.append(r['r_corr'])
                hi_I_lo_T.append(r['quad_props'].get('HI_LT', 0))
                lo_I_hi_T.append(r['quad_props'].get('LI_HT', 0))
            if not rs:
                continue
            rows.append({
                'dist'      : dist,
                'scenario'  : 'clean' if eps == 0 else ctype,
                'mean_r'    : np.mean(rs),
                'sd_r'      : np.std(rs),
                'hi_I_lo_T' : np.mean(hi_I_lo_T),
                'lo_I_hi_T' : np.mean(lo_I_hi_T),
                'n_reps'    : len(rs),
            })
        print(f"  Exp1: {dist} done")
    return pd.DataFrame(rows)


# ──────────────────────────────────────────────────────────────────
# Experiment 2: Weight Allocation
# ──────────────────────────────────────────────────────────────────

def exp2_weight_allocation(n_reps=50, n=500, alpha=0.995,
                             quick=False):
    """WR_TIS by method and contamination rate."""
    if quick:
        n_reps = 5
    rows = []
    for dist in ['tweedie', 'burr']:
        for eps in [0.01, 0.02, 0.05, 0.10]:
            wr = {m: [] for m in METHODS}
            for rep in range(n_reps):
                seed = rep * 1000
                r = one_rep(dist, n, eps, 'vertical',
                            alpha, seed, B_tis=600, B_boot=300)
                if r is None:
                    continue
                for m in METHODS:
                    wr[m].append(r[m]['wr'])
            for m in METHODS:
                if not wr[m]:
                    continue
                rows.append({
                    'dist'   : dist,
                    'eps'    : eps,
                    'method' : m,
                    'mean_wr': np.mean(wr[m]),
                    'n_reps' : len(wr[m]),
                })
        print(f"  Exp2: {dist} done")
    return pd.DataFrame(rows)


# ──────────────────────────────────────────────────────────────────
# Experiment 3: Capital Adequacy Under Contamination
# ──────────────────────────────────────────────────────────────────

def exp3_capital_adequacy(n_reps=50, n=500, alpha=0.995,
                           eps=0.05, quick=False):
    """CAR and RelBias by dist and method."""
    if quick:
        n_reps = 5
    rows = []
    for dist in DISTS:
        var_true, _ = ground_truth_var_es(dist, n, alpha=alpha, M=5000, seed=0)
        var_ests = {m: [] for m in METHODS}
        for rep in range(n_reps):
            seed = rep * 1000
            r = one_rep(dist, n, eps, 'vertical',
                        alpha, seed, B_tis=600, B_boot=400)
            if r is None:
                continue
            for m in METHODS:
                var_ests[m].append(r[m]['var'])
        for m in METHODS:
            ve = np.array(var_ests[m])
            if len(ve) < 3:
                continue
            rows.append({
                'dist'    : dist,
                'method'  : m,
                'eps'     : eps,
                'var_true': var_true,
                'car'     : capital_adequacy_rate(ve, var_true),
                'relbias' : relative_bias(ve, var_true),
                'rmse'    : np.sqrt(
                    np.mean((ve - var_true) ** 2)),
                'n_reps'  : len(ve),
            })
        print(f"  Exp3: {dist} done")
    return pd.DataFrame(rows)


# ──────────────────────────────────────────────────────────────────
# Experiment 4: Working-Model Sensitivity
# ──────────────────────────────────────────────────────────────────

def exp4_model_sensitivity(n_reps=40, n=500, alpha=0.995,
                            eps=0.05, quick=False):
    """CAR by dist for IFB and tail-protected."""
    if quick:
        n_reps = 5
    rows = []
    for dist in DISTS:
        var_true, _ = ground_truth_var_es(dist, n, alpha=alpha, M=5000, seed=0)
        mu_corrs = []
        var_ests = {m: [] for m in ['ifb', 'tail_protected']}

        for rep in range(n_reps):
            seed = rep * 1000
            from dgp import make_covariates, GENERATORS, contaminate
            X0   = make_covariates(n, seed)
            Y0   = GENERATORS[dist](n, X0, seed=seed+1)
            Yc,Xc,_ = contaminate(Y0, X0, eps, 'vertical', seed=seed+2)
            try:
                res = fit_tweedie_glm(Yc, Xc)
                if not res.converged:
                    continue
            except Exception:
                continue
            mu_true = np.exp(Xc @ np.array([3.0, 0.5, -0.3]))
            mu_corrs.append(
                np.corrcoef(mu_true, res.fittedvalues)[0, 1])

            I_i = parameter_influence(res, Yc, Xc)
            Tv, _, _, _ = tail_impact_score(
                Yc, Xc, res, alpha=alpha, B=600, seed=seed+3)
            ws = all_weights(I_i, Tv, Yc)
            for m in ['ifb', 'tail_protected']:
                v, _, _ = bootstrap_capital(
                    Yc, Xc, res, alpha=alpha, B=300,
                    weights=ws[m], seed=seed+4)
                var_ests[m].append(v)

        for m in ['ifb', 'tail_protected']:
            ve = np.array(var_ests[m])
            if len(ve) < 3:
                continue
            rows.append({
                'dist'     : dist,
                'method'   : m,
                'mu_corr'  : np.mean(mu_corrs),
                'var_true' : var_true,
                'car'      : capital_adequacy_rate(ve, var_true),
                'relbias'  : relative_bias(ve, var_true),
                'n_reps'   : len(ve),
            })
        print(f"  Exp4: {dist} done")
    return pd.DataFrame(rows)


# ──────────────────────────────────────────────────────────────────
# Experiment 5: Tradeoff Spectrum
# ──────────────────────────────────────────────────────────────────

def exp5_tradeoff_spectrum(n_reps=40, n=500, alpha=0.995,
                            eps=0.05, quick=False):
    """CAR and RelBias as function of gamma."""
    if quick:
        n_reps = 5
    gammas   = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]
    var_true, _ = ground_truth_var_es(
        'tweedie', n, alpha=alpha, M=5000, seed=0)
    rows = []
    for gamma in gammas:
        var_ests = []
        for rep in range(n_reps):
            seed = rep * 1000
            r = one_rep('tweedie', n, eps, 'vertical',
                        alpha, seed,
                        B_tis=600, B_boot=300,
                        gamma=gamma)
            if r is None:
                continue
            var_ests.append(r['tail_protected']['var'])
        ve = np.array(var_ests)
        rows.append({
            'gamma'  : gamma,
            'car'    : capital_adequacy_rate(ve, var_true),
            'relbias': relative_bias(ve, var_true),
            'n_reps' : len(ve),
        })
        print(f"  Exp5: gamma={gamma} done")
    return pd.DataFrame(rows)


# ──────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='Simulation study for robustness-tail '
                    'preservation paper.')
    parser.add_argument('--quick', action='store_true',
                        help='Run with minimal replications for testing.')
    parser.add_argument('--exp', type=int, default=0,
                        help='Run single experiment (1-5). 0 = all.')
    args = parser.parse_args()

    t0 = time.time()
    run_all = args.exp == 0

    if run_all or args.exp == 1:
        print("\nExperiment 1: Diagnostic Separation")
        df1 = exp1_diagnostic_separation(quick=args.quick)
        df1.to_csv(os.path.join(OUT_DIR, 'exp1_diagnostic.csv'),
                   index=False)
        print(df1.to_string(index=False))

    if run_all or args.exp == 2:
        print("\nExperiment 2: Weight Allocation")
        df2 = exp2_weight_allocation(quick=args.quick)
        df2.to_csv(os.path.join(OUT_DIR, 'exp2_weights.csv'),
                   index=False)
        print(df2.groupby(['eps','method'])['mean_wr']
              .mean().unstack('method').round(3).to_string())

    if run_all or args.exp == 3:
        print("\nExperiment 3: Capital Adequacy")
        df3 = exp3_capital_adequacy(quick=args.quick)
        df3.to_csv(os.path.join(OUT_DIR, 'exp3_capital.csv'),
                   index=False)
        print(df3.groupby(['dist','method'])['car']
              .mean().unstack('method').round(3).to_string())

    if run_all or args.exp == 4:
        print("\nExperiment 4: Model Sensitivity")
        df4 = exp4_model_sensitivity(quick=args.quick)
        df4.to_csv(os.path.join(OUT_DIR, 'exp4_sensitivity.csv'),
                   index=False)
        print(df4.to_string(index=False))

    if run_all or args.exp == 5:
        print("\nExperiment 5: Tradeoff Spectrum")
        df5 = exp5_tradeoff_spectrum(quick=args.quick)
        df5.to_csv(os.path.join(OUT_DIR, 'exp5_tradeoff.csv'),
                   index=False)
        print(df5.to_string(index=False))

    print(f"\nCompleted in {(time.time()-t0)/60:.1f} min")
    print(f"Results saved to: {OUT_DIR}/")


if __name__ == '__main__':
    main()
