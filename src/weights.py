"""
weights.py
==========
Bootstrap resampling weight functions for the five strategies
compared in the paper.

All weight functions accept standardised scores I_star and T_star
and return unnormalised weights w_i > 0. Normalisation to
probabilities p_i = w_i / sum(w_j) is handled by the caller.

Strategies
----------
classical        : w_i = 1  (equal weights)
ifb              : w_i = exp(-k1 * I_i*)
combined_penalty : w_i = exp(-k1 * I_i* - k2 * T_i*)
tail_protected   : w_i = exp(-k1 * I_i*) * exp(+gamma * min(T_i*, c))
trimmed          : w_i = 1 if Y_i in [q_rho, q_{1-rho}], else 0.05

Reference
---------
"Robustness versus Tail Preservation in Solvency Capital
 Estimation", """

import numpy as np
from diagnostics import standardise


# ──────────────────────────────────────────────────────────────────
# Weight functions
# ──────────────────────────────────────────────────────────────────

def classical(I_i, TIS_i):
    """Equal resampling weights (classical bootstrap baseline)."""
    return np.ones(len(I_i))


def ifb(I_i, TIS_i, kappa1=1.0):
    """
    Influence-function bootstrap (IFB).

    w_i = exp(-kappa1 * I_i*)

    Penalises parameter influence only.
    By Proposition 2 (IFB Monotonicity Property), weights are
    strictly decreasing in I_i*, so high-influence observations
    receive relatively less representation.

    Parameters
    ----------
    I_i : ndarray
    TIS_i : ndarray
    kappa1 : float
        Attenuation strength (default 1.0).
    """
    I_star, _ = standardise(I_i, TIS_i)
    return np.exp(-kappa1 * I_star)


def combined_penalty(I_i, TIS_i, kappa1=1.0, kappa2=1.0):
    """
    Combined penalty bootstrap.

    w_i = exp(-kappa1 * I_i* - kappa2 * T_i*)

    Penalises both parameter influence and tail impact.
    Represents the maximum robustness position on the
    robustness--tail preservation spectrum.

    Parameters
    ----------
    I_i : ndarray
    TIS_i : ndarray
    kappa1 : float
    kappa2 : float
    """
    I_star, T_star = standardise(I_i, TIS_i)
    return np.exp(-kappa1 * I_star - kappa2 * T_star)


def tail_protected(I_i, TIS_i, kappa1=1.0, gamma=1.0, cap=3.0):
    """
    Tail-protected bootstrap.

    w_i = exp(-kappa1 * I_i*) * exp(+gamma * min(T_i*, cap))

    Penalises parameter influence while rewarding tail relevance.
    Setting gamma=0 recovers IFB exactly (nested special case).
    The cap prevents single-observation dominance.

    Parameters
    ----------
    I_i : ndarray
    TIS_i : ndarray
    kappa1 : float
        Parameter influence penalty strength (default 1.0).
    gamma : float
        Tail protection strength (default 1.0).
    cap : float
        Maximum T_i* value used in weight computation (default 3.0).
    """
    I_star, T_star = standardise(I_i, TIS_i)
    T_capped = np.minimum(T_star, cap)
    return np.exp(-kappa1 * I_star + gamma * T_capped)


def trimmed(Y, rho=0.05, down_weight=0.05):
    """
    Trimmed bootstrap.

    w_i = 1      if Y_i in [q_rho, q_{1-rho}]
    w_i = 0.05   otherwise

    Symmetric quantile-based downweighting; agnostic to I_i and TIS_i.
    Included as a practitioner benchmark.

    Parameters
    ----------
    Y : ndarray
        Observed loss amounts.
    rho : float
        Trim fraction (default 0.05).
    down_weight : float
        Weight assigned to trimmed observations (default 0.05).
    """
    lo = np.quantile(Y, rho)
    hi = np.quantile(Y, 1 - rho)
    w  = np.where((Y >= lo) & (Y <= hi), 1.0, down_weight)
    return w


# ──────────────────────────────────────────────────────────────────
# Weight ratio diagnostic
# ──────────────────────────────────────────────────────────────────

def weight_ratio(w, TIS_i, quantile_threshold=0.75):
    """
    Compute WR_TIS: the weight ratio on high-TIS observations
    relative to the classical bootstrap baseline.

    WR_TIS = mean(p_i for i in H) / (1/n)

    where H = {i : TIS_i > quantile(TIS, threshold)}.

    By Proposition 1 (Tail Representation Property):
        WR_TIS > 1  => amplification of tail-relevant obs
        WR_TIS < 1  => suppression of tail-relevant obs
        WR_TIS = 1  => neutral (classical bootstrap)

    Parameters
    ----------
    w : ndarray, shape (n,)
        Unnormalised weights.
    TIS_i : ndarray, shape (n,)
        Tail Impact Scores.
    quantile_threshold : float
        Quantile defining the high-TIS group (default 0.75).

    Returns
    -------
    wr : float
        Weight ratio.
    """
    n     = len(w)
    p     = w / (w.sum() + 1e-10)
    tau   = np.quantile(TIS_i, quantile_threshold)
    H     = TIS_i > tau
    if H.sum() == 0:
        return 1.0
    wr = p[H].mean() / (1.0 / n)
    return wr


# ──────────────────────────────────────────────────────────────────
# Convenience: all methods in one call
# ──────────────────────────────────────────────────────────────────

def all_weights(I_i, TIS_i, Y,
                kappa1=1.0, kappa2=1.0,
                gamma=1.0, cap=3.0, rho=0.05):
    """
    Return a dict of unnormalised weights for all five strategies.

    Parameters
    ----------
    I_i : ndarray
    TIS_i : ndarray
    Y : ndarray
    kappa1, kappa2, gamma, cap, rho : tuning parameters

    Returns
    -------
    dict mapping method name -> unnormalised weight array
    """
    return {
        'classical'      : classical(I_i, TIS_i),
        'ifb'            : ifb(I_i, TIS_i, kappa1=kappa1),
        'combined_penalty': combined_penalty(
                               I_i, TIS_i,
                               kappa1=kappa1, kappa2=kappa2),
        'tail_protected' : tail_protected(
                               I_i, TIS_i,
                               kappa1=kappa1,
                               gamma=gamma, cap=cap),
        'trimmed'        : trimmed(Y, rho=rho),
    }
