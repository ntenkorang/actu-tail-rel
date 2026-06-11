"""
import argparse
import time
import os
import sys
import numpy as np
import pandas as pd
import warnings
run_realdata.py
===============
Empirical illustration using the CAS Loss Reserve Database
(Section 5 of the paper).

Datasets used
-------------
    Commercial Auto    (comauto.rda)
    Workers Compensation (wkcomp.rda)

Data source
-----------
    CAS Loss Reserve Database
    https://www.casact.org/publications-research/research/
            research-resources/loss-reserving-data-pulled-naic-schedule-p

    Downloaded via the R package casdata:
    https://github.com/Ractuary/casdata

    To download the .rda files:
        wget https://github.com/Ractuary/casdata/raw/master/data/comauto.rda
        wget https://github.com/Ractuary/casdata/raw/master/data/wkcomp.rda

    Place both files in the data/ directory before running.

Usage
-----
    python run_realdata.py

Outputs
-------
    outputs/realdata_results.csv
    outputs/figures/realdata_diagnostics.png
    outputs/figures/realdata_capital.png

Reference
---------
"Robustness versus Tail Preservation in Solvency Capital
 Estimation", """

import os
from diagnostics import (parameter_influence, tail_impact_score,
                          standardise, conflict_index,
                          quadrant_classification, diagnostic_correlation)
from weights     import all_weights, weight_ratio
from bootstrap   import fit_tweedie_glm, bootstrap_capital

OUT_DIR = os.path.join(_SRC, "..", "outputs")
FIG_DIR = os.path.join(OUT_DIR, 'figures')
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

ALPHA   = 0.995
B_TIS   = 800
B_BOOT  = 600
METHODS = ['classical', 'ifb', 'combined_penalty',
           'tail_protected', 'trimmed']
COLORS  = {
    'classical'       : '#aaaaaa',
    'ifb'             : '#1f77b4',
    'combined_penalty': '#ff7f0e',
    'tail_protected'  : '#2ca02c',
    'trimmed'         : '#9467bd',
}


def load_cas_dataset(path, loss_suffix, prem_suffix):
    """
    Load a CAS dataset from .rda file and extract lag-10 diagonal.

    Parameters
    ----------
    path : str
        Path to the .rda file.
    loss_suffix : str
        Column suffix for cumulative paid losses (e.g. 'C').
    prem_suffix : str
        Column suffix for net earned premium (e.g. 'C').

    Returns
    -------
    Y : ndarray   Cumulative paid losses at lag 10
    EP : ndarray  Net earned premium
    AY : ndarray  Accident year
    n : int
    """
    try:
        import pyreadr
    except ImportError:
        raise ImportError(
            "pyreadr is required to read .rda files.\n"
            "Install with: pip install pyreadr"
        )

    result = pyreadr.read_r(path)
    df     = list(result.values())[0]
    diag   = df[df['DevelopmentLag'] == 10].copy()

    loss_col = f'CumPaidLoss_{loss_suffix}'
    prem_col = f'EarnedPremNet_{prem_suffix}'

    diag = diag[(diag[loss_col] > 0) & (diag[prem_col] > 0)]

    Y  = diag[loss_col].values.astype(float)
    EP = diag[prem_col].values.astype(float)
    AY = diag['AccidentYear'].values.astype(float)

    return Y, EP, AY, len(Y)


def build_design_matrix(EP, AY):
    """
    Build design matrix: intercept, log(EarnedPrem), standardised AY.
    """
    AY_std = (AY - AY.mean()) / AY.std()
    return np.column_stack([np.ones(len(EP)), np.log(EP), AY_std])


def analyse_dataset(name, Y, X, label):
    """
    Run the full diagnostic and bootstrap analysis for one dataset.

    Returns a summary dict.
    """
    print(f"\n{'='*55}")
    print(f"Dataset: {label}  (n={len(Y)})")
    print(f"{'='*55}")

    # Fit GLM
    res     = fit_tweedie_glm(Y, X)
    mu_corr = np.corrcoef(Y, res.fittedvalues)[0, 1]
    print(f"GLM converged: {res.converged}  |  "
          f"phi={res.scale:.3f}  |  "
          f"rho(Y, mu_hat)={mu_corr:.4f}")

    # Diagnostics
    I_i = parameter_influence(res, Y, X)
    Tv, Te, vf, ef = tail_impact_score(
        Y, X, res, alpha=ALPHA, B=B_TIS, seed=42)

    r_corr, pval = diagnostic_correlation(I_i, Tv)
    _, quad_props = quadrant_classification(I_i, Tv)
    C = conflict_index(I_i, Tv)

    print(f"\nDiagnostic separation:")
    print(f"  r(I_i, TIS_i) = {r_corr:.4f}  (p = {pval:.4f})")
    print(f"  Quadrant proportions:")
    for q, prop in quad_props.items():
        print(f"    {q}: {prop:.3f}")

    # Top conflict observations
    top10 = np.argsort(C)[-10:][::-1]
    print(f"\nTop-10 conflict observations (C_i):")
    Is, Ts = standardise(I_i, Tv)
    for idx in top10:
        print(f"  obs {idx:4d}: I*={Is[idx]:7.2f}  T*={Ts[idx]:5.2f}"
              f"  C={C[idx]:7.2f}  Loss={Y[idx]/1e3:.1f}k")

    # WR_TIS and capital estimates
    ws = all_weights(I_i, Tv, Y)
    print(f"\nCapital estimates (alpha={ALPHA}):")
    print(f"  {'Method':20s}  {'WR_TIS':>8}  "
          f"{'VaR':>12}  {'ES':>12}")
    print(f"  {'-'*58}")

    cap_results = {}
    for m, w in ws.items():
        wr       = weight_ratio(w, Tv)
        var_, es_, _ = bootstrap_capital(
            Y, X, res, alpha=ALPHA, B=B_BOOT, weights=w, seed=42)
        cap_results[m] = {'wr': wr, 'var': var_, 'es': es_}
        print(f"  {m:20s}  {wr:8.3f}  "
              f"{var_:12,.0f}  {es_:12,.0f}")

    return {
        'name'         : name,
        'label'        : label,
        'n'            : len(Y),
        'mu_corr'      : mu_corr,
        'phi'          : res.scale,
        'coefs'        : res.params,
        'r_corr'       : r_corr,
        'pval'         : pval,
        'quad_props'   : quad_props,
        'I_i'          : I_i,
        'TIS'          : Tv,
        'C'            : C,
        'cap'          : cap_results,
    }


def make_figures(results):
    """Generate diagnostic and capital figures for both datasets."""

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle('CAS Loss Reserve Database: Diagnostic Analysis',
                 fontsize=12, fontweight='bold')

    for row, R in enumerate(results):
        I_i = R['I_i']; Tv = R['TIS']; C = R['C']
        r   = R['r_corr']; label = R['label']

        # Panel 1: I_i vs TIS_i scatterplot
        ax = axes[row, 0]
        top25 = C > np.percentile(C, 75)
        cols  = np.where(top25, '#d62728', '#1f77b4')
        sizes = np.where(top25, 60, 15)
        ax.scatter(I_i, Tv, c=cols, s=sizes, alpha=0.65,
                   edgecolors='none')
        ax.axvline(np.median(I_i), color='gray', ls='--', lw=0.8)
        ax.axhline(np.median(Tv),  color='gray', ls='--', lw=0.8)
        ax.set_xlabel(r'$I_i$ (Parameter Influence)', fontsize=9)
        ax.set_ylabel(r'$\mathrm{TIS}_i$', fontsize=9)
        ax.set_title(f'{label}\n'
                     r'$r(I_i,\mathrm{TIS}_i)=$'
                     f'{r:.4f}', fontsize=9)

        import matplotlib.patches as mp
        ax.legend(handles=[
            mp.Patch(color='#d62728', label='Top-25% conflict'),
            mp.Patch(color='#1f77b4', label='Other'),
        ], fontsize=7, loc='upper right')

        # Panel 2: WR_TIS bar chart
        ax2 = axes[row, 1]
        ws_data = R['cap']
        wr_vals = [ws_data[m]['wr']  for m in METHODS]
        bar_cols = [COLORS[m] for m in METHODS]
        bars = ax2.bar(range(5), wr_vals, color=bar_cols, alpha=0.85)
        ax2.axhline(1.0, color='black', ls='--', lw=1.0)
        ax2.set_xticks(range(5))
        ax2.set_xticklabels(['CL', 'IFB', 'CP', 'TP', 'TR'],
                             fontsize=8)
        ax2.set_ylabel(r'$\mathrm{WR}_{\mathrm{TIS}}$', fontsize=9)
        ax2.set_title(f'{label}\nWeight Ratio on High-TIS Obs',
                      fontsize=9)
        for i, v in enumerate(wr_vals):
            ax2.text(i, v + 0.03, f'{v:.2f}',
                     ha='center', fontsize=7)

    plt.tight_layout()
    path = os.path.join(FIG_DIR, 'realdata_diagnostics.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nFigure saved: {path}")

    # Capital estimates figure
    fig2, axes2 = plt.subplots(1, 2, figsize=(12, 5))
    for col, R in enumerate(results):
        ax = axes2[col]
        cap = R['cap']
        var_vals = [cap[m]['var'] / 1e3 for m in METHODS]
        es_vals  = [cap[m]['es']  / 1e3 for m in METHODS]
        x = np.arange(5); w = 0.35
        bar_cols = [COLORS[m] for m in METHODS]
        ax.bar(x - w/2, var_vals, w, color=bar_cols,
               alpha=0.85, label='VaR')
        ax.bar(x + w/2, es_vals,  w, color=bar_cols,
               alpha=0.5, hatch='//', label='ES')
        ax.set_xticks(x)
        ax.set_xticklabels(['CL', 'IFB', 'CP', 'TP', 'TR'],
                            fontsize=9)
        ax.set_ylabel('Capital estimate ($000s)', fontsize=9)
        ax.set_title(f"{R['label']}\n"
                     r'$\widehat{\mathrm{VaR}}_{0.995}$ and '
                     r'$\widehat{\mathrm{ES}}_{0.995}$',
                     fontsize=9)
        ax.legend(fontsize=8)
    fig2.suptitle('Bootstrap Capital Estimates by Method',
                  fontsize=11, fontweight='bold')
    plt.tight_layout()
    path2 = os.path.join(FIG_DIR, 'realdata_capital.png')
    plt.savefig(path2, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Figure saved: {path2}")


def main():
    data_dir = os.path.join(_SRC, "..", "data")

    datasets = [
        ('comauto', 'C', 'C', 'Commercial Auto'),
        ('wkcomp',  'D', 'D', 'Workers Compensation'),
    ]

    results = []
    for name, ls, ps, label in datasets:
        path = os.path.join(data_dir, f'{name}.rda')
        if not os.path.exists(path):
            print(f"\nData file not found: {path}")
            print("Download instructions:")
            print(f"  wget https://github.com/Ractuary/casdata/"
                  f"raw/master/data/{name}.rda -P data/")
            continue

        Y, EP, AY, n = load_cas_dataset(path, ls, ps)
        X = build_design_matrix(EP, AY)
        R = analyse_dataset(name, Y, X, label)
        results.append(R)

    if not results:
        print("\nNo datasets found. See download instructions above.")
        return

    make_figures(results)

    # Save summary table
    rows = []
    for R in results:
        for m in METHODS:
            rows.append({
                'dataset' : R['label'],
                'n'       : R['n'],
                'r_corr'  : round(R['r_corr'], 4),
                'method'  : m,
                'wr_tis'  : round(R['cap'][m]['wr'], 3),
                'var_0995': round(R['cap'][m]['var'], 0),
                'es_0995' : round(R['cap'][m]['es'],  0),
            })
    df = pd.DataFrame(rows)
    out_path = os.path.join(OUT_DIR, 'realdata_results.csv')
    df.to_csv(out_path, index=False)
    print(f"\nResults saved: {out_path}")


if __name__ == '__main__':
    main()
