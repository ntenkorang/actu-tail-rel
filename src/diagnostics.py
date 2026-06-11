"""
diagnostics.py
==============
Core observation-level diagnostics for the robustness--tail
preservation framework.

Implements:
    - Parameter Influence Score  (I_i)
    - Tail Impact Score          (TIS_i)
    - Conflict Index             (C_i)
    - Standardised scores        (I_i*, T_i*)

Reference
---------
"Robustness versus Tail Preservation in Solvency Capital
 Estimation", """

import numpy as np
from scipy import stats


# ──────────────────────────────────────────────────────────────────
# 1. Parameter Influence Score
# ──────────────────────────────────────────────────────────────────

def parameter_influence(result, Y, X, p=1.5):
    """
    Compute the scalar parameter influence score I_i for each
    observation.

    Uses the empirical influence function:
        IF_i = H^{-1} s_i(theta_hat)

    where H is the observed Fisher information (regularised) and
    s_i is the score vector for observation i.

    Parameters
    ----------
    result : statsmodels GLMResults
        Fitted Tweedie GLM.
    Y : ndarray, shape (n,)
        Observed loss amounts.
    X : ndarray, shape (n, p)
        Design matrix (including intercept column).
    p : float
        Tweedie power parameter (default 1.5).

    Returns
    -------
    I_i : ndarray, shape (n,)
        Scalar parameter influence score for each observation.
    """
    n, k  = X.shape
    mu    = result.fittedvalues
    phi   = result.scale

    # Score vectors: s_i = (Y_i - mu_i) / (phi * mu_i^p) * x_i
    score = ((Y - mu) / (phi * mu ** p))[:, None] * X   # (n, k)

    # Observed Fisher information with adaptive Tikhonov regularisation
    W     = mu ** (2 - p) / phi                          # GLM weights
    H     = (X * W[:, None]).T @ X                      # (k, k)
    lam   = 1e-4 * np.trace(H) / k
    H_inv = np.linalg.inv(H + lam * np.eye(k))

    IF    = score @ H_inv.T                              # (n, k)
    I_i   = np.linalg.norm(IF, axis=1)                  # (n,)
    return I_i


# ──────────────────────────────────────────────────────────────────
# 2. Tail Impact Score
# ──────────────────────────────────────────────────────────────────

def tail_impact_score(Y, X, result, alpha=0.995,
                      B=800, p=1.5, seed=1):
    """
    Compute the Tail Impact Score (TIS_i) for each observation
    using the importance-reweighting LOO approximation.

    TIS_i = |VaR_alpha - VaR_alpha^{(-i)}| / VaR_alpha

    The LOO VaR for observation i is approximated from bootstrap
    samples in which i was not selected (O(B) rather than O(nB)).

    Parameters
    ----------
    Y : ndarray, shape (n,)
        Observed loss amounts.
    X : ndarray, shape (n, p)
        Design matrix.
    result : statsmodels GLMResults
        Fitted Tweedie GLM.
    alpha : float
        Confidence level for VaR (default 0.995).
    B : int
        Number of bootstrap samples (default 800).
    p : float
        Tweedie power parameter (default 1.5).
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    tis_var : ndarray, shape (n,)
        TIS based on VaR.
    tis_es : ndarray, shape (n,)
        TIS based on ES.
    var_full : float
        Full-sample bootstrap VaR estimate.
    es_full : float
        Full-sample bootstrap ES estimate.
    """
    rng   = np.random.default_rng(seed)
    n     = len(Y)
    mu    = result.fittedvalues
    phi   = result.scale
    r     = (Y - mu) / np.sqrt(phi * mu ** p + 1e-10)

    # Draw B bootstrap index matrices once
    idx_mat = rng.choice(n, (B, n), replace=True)   # (B, n)

    # Aggregate losses for each bootstrap iteration
    S = np.zeros(B)
    for b in range(B):
        yb    = np.maximum(
            mu + np.sqrt(phi * mu ** p + 1e-10) * r[idx_mat[b]], 0)
        S[b]  = yb.sum()

    var_full = np.quantile(S, alpha)
    tail     = S[S >= var_full]
    es_full  = tail.mean() if len(tail) > 0 else var_full

    # LOO approximation: use samples where i was absent
    tis_var = np.zeros(n)
    tis_es  = np.zeros(n)

    for i in range(n):
        absent = ~np.any(idx_mat == i, axis=1)
        S_loo  = S[absent]
        if len(S_loo) < 10:
            continue
        vi = np.quantile(S_loo, alpha)
        ti = S_loo[S_loo >= vi]
        ei = ti.mean() if len(ti) > 0 else vi
        tis_var[i] = abs(var_full - vi) / (abs(var_full) + 1e-10)
        tis_es[i]  = abs(es_full  - ei) / (abs(es_full)  + 1e-10)

    return tis_var, tis_es, var_full, es_full


# ──────────────────────────────────────────────────────────────────
# 3. Standardised Scores and Conflict Index
# ──────────────────────────────────────────────────────────────────

def standardise(I_i, TIS_i):
    """
    Compute standardised scores I_i* and T_i*.

    Normalisation uses the sample mean (preferred over median
    because I_i is right-skewed and the median can approach zero).

    Parameters
    ----------
    I_i : ndarray, shape (n,)
    TIS_i : ndarray, shape (n,)

    Returns
    -------
    I_star : ndarray
    T_star : ndarray
    """
    I_star = I_i  / (np.mean(I_i)   + 1e-10)
    T_star = TIS_i / (np.mean(TIS_i) + 1e-10)
    return I_star, T_star


def conflict_index(I_i, TIS_i):
    """
    Compute the conflict index C_i = I_i* * T_i*.

    Large C_i identifies observations that are simultaneously
    parameter-influential and tail-relevant.

    Parameters
    ----------
    I_i : ndarray, shape (n,)
    TIS_i : ndarray, shape (n,)

    Returns
    -------
    C_i : ndarray, shape (n,)
    """
    I_star, T_star = standardise(I_i, TIS_i)
    return I_star * T_star


def quadrant_classification(I_i, TIS_i):
    """
    Classify each observation into one of four quadrants based
    on whether I_i and TIS_i are above or below their medians.

    Quadrant labels:
        'HI_HT' : High I, High TIS  (conflict)
        'HI_LT' : High I, Low TIS   (safe to downweight)
        'LI_HT' : Low I,  High TIS  (preserve for capital)
        'LI_LT' : Low I,  Low TIS   (neutral)

    Parameters
    ----------
    I_i : ndarray, shape (n,)
    TIS_i : ndarray, shape (n,)

    Returns
    -------
    labels : list of str, length n
    proportions : dict
        Proportion of observations in each quadrant.
    """
    I_med = np.median(I_i)
    T_med = np.median(TIS_i)

    hi_I = I_i   > I_med
    hi_T = TIS_i > T_med

    labels = []
    for i in range(len(I_i)):
        if   hi_I[i] and  hi_T[i]: labels.append('HI_HT')
        elif hi_I[i] and ~hi_T[i]: labels.append('HI_LT')
        elif ~hi_I[i] and  hi_T[i]: labels.append('LI_HT')
        else:                        labels.append('LI_LT')

    n = len(labels)
    proportions = {
        q: labels.count(q) / n
        for q in ['HI_HT', 'HI_LT', 'LI_HT', 'LI_LT']
    }
    return labels, proportions


def diagnostic_correlation(I_i, TIS_i):
    """
    Compute Pearson correlation r(I_i, TIS_i).

    Parameters
    ----------
    I_i : ndarray
    TIS_i : ndarray

    Returns
    -------
    r : float
    p_value : float
    """
    r, p = stats.pearsonr(I_i, TIS_i)
    return r, p
