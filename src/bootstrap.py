"""
bootstrap.py
============
Weighted residual bootstrap for VaR and ES estimation.

Implements the bootstrap capital estimation pipeline described
in Section 2.5 of the paper. Given a fitted Tweedie GLM and
resampling weights, produces bootstrap estimates of the aggregate
loss distribution and extracts VaR and ES at confidence level alpha.

Reference
---------
"Robustness versus Tail Preservation in Solvency Capital
 Estimation", """

import numpy as np
import statsmodels.api as sm
import statsmodels.genmod.families as fam
from statsmodels.genmod.families.links import Log as LogLink
import warnings
warnings.filterwarnings("ignore")


# ──────────────────────────────────────────────────────────────────
# GLM fitting
# ──────────────────────────────────────────────────────────────────

def fit_tweedie_glm(Y, X, p=1.5):
    """
    Fit a Tweedie GLM with log link.

    Parameters
    ----------
    Y : ndarray, shape (n,)
        Observed loss amounts (strictly positive).
    X : ndarray, shape (n, k)
        Design matrix.
    p : float
        Tweedie power parameter (default 1.5).

    Returns
    -------
    result : statsmodels GLMResults
    """
    family = fam.Tweedie(var_power=p, link=LogLink())
    model  = sm.GLM(np.maximum(Y, 1e-6), X, family=family)
    result = model.fit(method='irls', maxiter=300, disp=False)
    return result


# ──────────────────────────────────────────────────────────────────
# Bootstrap capital estimation
# ──────────────────────────────────────────────────────────────────

def bootstrap_capital(Y, X, result, alpha=0.995,
                      B=400, weights=None, p=1.5, seed=0):
    """
    Weighted residual bootstrap estimate of VaR_alpha and ES_alpha.

    Algorithm (Section 2.5):
        1. Compute standardised Pearson residuals r_i.
        2. For b = 1,...,B: resample residuals with probabilities
           p_i = w_i / sum(w_j) and reconstruct synthetic losses.
        3. Compute aggregate S^(b) = sum_i Y_i^(b).
        4. Return empirical quantile (VaR) and tail mean (ES).

    Parameters
    ----------
    Y : ndarray, shape (n,)
        Observed losses.
    X : ndarray, shape (n, k)
        Design matrix.
    result : statsmodels GLMResults
        Fitted Tweedie GLM.
    alpha : float
        Confidence level (default 0.995).
    B : int
        Bootstrap replications (default 400).
    weights : ndarray or None
        Unnormalised resampling weights. If None, equal weights
        (classical bootstrap).
    p : float
        Tweedie power parameter (default 1.5).
    seed : int
        Random seed.

    Returns
    -------
    var_est : float
        Bootstrap VaR estimate.
    es_est : float
        Bootstrap ES estimate.
    S_boot : ndarray, shape (B,)
        Full bootstrap aggregate loss distribution.
    """
    rng = np.random.default_rng(seed)
    n   = len(Y)
    mu  = result.fittedvalues
    phi = result.scale

    # Standardised Pearson residuals
    r = (Y - mu) / np.sqrt(phi * mu ** p + 1e-10)

    # Resampling probabilities
    if weights is None:
        p_arr = np.ones(n) / n
    else:
        w = np.maximum(np.asarray(weights, dtype=float), 0)
        p_arr = w / (w.sum() + 1e-10)

    S_boot = np.zeros(B)
    for b in range(B):
        idx       = rng.choice(n, n, replace=True, p=p_arr)
        y_b       = np.maximum(
            mu + np.sqrt(phi * mu ** p + 1e-10) * r[idx], 0)
        S_boot[b] = y_b.sum()

    var_est = np.quantile(S_boot, alpha)
    tail    = S_boot[S_boot >= var_est]
    es_est  = tail.mean() if len(tail) > 0 else var_est

    return var_est, es_est, S_boot


# ──────────────────────────────────────────────────────────────────
# Capital adequacy rate
# ──────────────────────────────────────────────────────────────────

def capital_adequacy_rate(var_estimates, var_true):
    """
    Compute the Capital Adequacy Rate (CAR) across Monte Carlo
    replications.

    CAR = (1/R) * sum_r 1{VaR_hat^(r) >= VaR_true}

    This is a one-sided adequacy criterion: the proportion of
    replications in which estimated capital meets or exceeds the
    true solvency benchmark.

    Parameters
    ----------
    var_estimates : ndarray, shape (R,)
        Bootstrap VaR estimates across R replications.
    var_true : float
        True VaR benchmark.

    Returns
    -------
    car : float
        Capital adequacy rate in [0, 1].
    """
    return np.mean(np.array(var_estimates) >= var_true)


# ──────────────────────────────────────────────────────────────────
# Relative bias
# ──────────────────────────────────────────────────────────────────

def relative_bias(var_estimates, var_true):
    """
    Compute mean relative bias (%) of VaR estimates.

    RelBias = 100 * (mean(VaR_hat) - VaR_true) / VaR_true

    Parameters
    ----------
    var_estimates : ndarray
    var_true : float

    Returns
    -------
    rel_bias : float
    """
    return 100.0 * (np.mean(var_estimates) - var_true) / (var_true + 1e-10)
