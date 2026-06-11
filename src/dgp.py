"""
dgp.py
======
Data-generating processes and contamination mechanisms
for the simulation study (Section 3).

Severity distributions
----------------------
    tweedie    : Tweedie compound Poisson-Gamma (p=1.5, phi=2.0)
    lognormal  : Log-Normal (sigma=1.0)
    pareto     : Pareto Type II / Lomax (shape=3.0)
    burr       : Burr XII (alpha=3.0, gamma=2.0)

Contamination mechanisms
------------------------
    vertical   : Y_i -> 20 * q_0.95  (catastrophic claims)
    moderate   : Y_i -> 5  * q_0.90  (plausible but tail-distorting)
    leverage   : x_i -> (5,5), Y_i -> q_0.55  (covariate leverage)

All data-generating models share the same log-linear mean:
    mu_i = exp(x_i^T beta),  beta = (3.0, 0.5, -0.3)

Reference
---------
"Robustness versus Tail Preservation in Solvency Capital
 Estimation", """

import numpy as np
from scipy.special import beta as beta_fn

BETA_TRUE = np.array([3.0, 0.5, -0.3])


# ──────────────────────────────────────────────────────────────────
# Covariates and mean function
# ──────────────────────────────────────────────────────────────────

def make_covariates(n, seed=42):
    """
    Generate design matrix with intercept and two N(0,1) covariates.

    Parameters
    ----------
    n : int
    seed : int

    Returns
    -------
    X : ndarray, shape (n, 3)
    """
    rng = np.random.default_rng(seed)
    return np.column_stack([
        np.ones(n),
        rng.normal(0, 1, n),
        rng.normal(0, 1, n),
    ])


def true_mean(X, beta=None):
    """
    Compute true conditional mean mu_i = exp(X beta).

    Parameters
    ----------
    X : ndarray, shape (n, p)
    beta : ndarray or None
        If None, uses BETA_TRUE = (3.0, 0.5, -0.3).

    Returns
    -------
    mu : ndarray, shape (n,)
    """
    if beta is None:
        beta = BETA_TRUE
    return np.exp(X @ beta)


# ──────────────────────────────────────────────────────────────────
# Severity distributions
# ──────────────────────────────────────────────────────────────────

def generate_tweedie(n, X, seed=42, p=1.5, phi=2.0):
    """
    Tweedie compound Poisson-Gamma with Var(Y_i) = phi * mu_i^p.

    Parameters
    ----------
    n : int
    X : ndarray, shape (n, 3)
    seed : int
    p : float
        Power parameter (default 1.5).
    phi : float
        Dispersion (default 2.0).

    Returns
    -------
    Y : ndarray, shape (n,), values >= 1e-6
    """
    rng = np.random.default_rng(seed)
    mu  = true_mean(X)
    lam = mu ** (2 - p) / (phi * (2 - p))
    ag  = (2 - p) / (p - 1)
    bg  = phi * (p - 1) * mu ** (p - 1)
    Y   = np.zeros(n)
    for i in range(n):
        N = rng.poisson(lam[i])
        if N > 0:
            Y[i] = rng.gamma(ag, bg[i], N).sum()
    return np.maximum(Y, 1e-6)


def generate_lognormal(n, X, seed=42, sigma=1.0):
    """
    Log-Normal: log(Y_i) ~ N(log(mu_i) - sigma^2/2, sigma^2).

    Parameters
    ----------
    n : int
    X : ndarray, shape (n, 3)
    seed : int
    sigma : float
        Log-scale standard deviation (default 1.0).

    Returns
    -------
    Y : ndarray, shape (n,)
    """
    rng = np.random.default_rng(seed)
    mu  = true_mean(X)
    m   = np.log(mu) - sigma ** 2 / 2
    return np.maximum(rng.lognormal(m, sigma, n), 1e-6)


def generate_pareto(n, X, seed=42, shape=3.0):
    """
    Pareto Type II (Lomax) with E[Y_i] = mu_i.

    Parameters
    ----------
    n : int
    X : ndarray, shape (n, 3)
    seed : int
    shape : float
        Shape parameter alpha > 1 (default 3.0).

    Returns
    -------
    Y : ndarray, shape (n,)
    """
    rng   = np.random.default_rng(seed)
    mu    = true_mean(X)
    scale = mu * (shape - 1)
    u     = rng.uniform(0, 1, n)
    return np.maximum(scale * ((1 - u) ** (-1 / shape) - 1), 1e-6)


def generate_burr(n, X, seed=42, alpha=3.0, gamma=2.0):
    """
    Burr XII distribution.

    Parameters
    ----------
    n : int
    X : ndarray, shape (n, 3)
    seed : int
    alpha : float
        Shape parameter (default 3.0).
    gamma : float
        Shape parameter (default 2.0).

    Returns
    -------
    Y : ndarray, shape (n,)
    """
    rng   = np.random.default_rng(seed)
    mu    = true_mean(X)
    scale = mu / beta_fn(1 - 1/alpha, 1 + 1/gamma) if alpha > 1 else mu
    u     = rng.uniform(0, 1, n)
    return np.maximum(
        scale * ((1 - u) ** (-1 / alpha) - 1) ** (1 / gamma), 1e-6)


# Registry for programmatic access
GENERATORS = {
    'tweedie'  : generate_tweedie,
    'lognormal': generate_lognormal,
    'pareto'   : generate_pareto,
    'burr'     : generate_burr,
}


# ──────────────────────────────────────────────────────────────────
# Contamination mechanisms
# ──────────────────────────────────────────────────────────────────

def contaminate(Y, X, epsilon, ctype, seed=99):
    """
    Introduce controlled contamination into a clean sample.

    Parameters
    ----------
    Y : ndarray, shape (n,)
        Clean loss amounts.
    X : ndarray, shape (n, p)
        Design matrix.
    epsilon : float
        Contamination fraction in [0, 1].
    ctype : str
        Contamination type: 'vertical', 'moderate', or 'leverage'.
    seed : int

    Returns
    -------
    Y_c : ndarray
        Contaminated losses.
    X_c : ndarray
        Contaminated design matrix (only changed for leverage).
    mask : ndarray of bool
        True for contaminated observations.

    Notes
    -----
    vertical  : Replace selected Y_i with 20 * q_0.95(Y).
                Represents catastrophic or anomalous claim amounts.
    moderate  : Replace selected Y_i with 5 * q_0.90(Y).
                Plausible but tail-distorting losses.
    leverage  : Set (x_{i1}, x_{i2}) = (5, 5), Y_i = q_0.55(Y).
                High leverage in covariate space, moderate loss.
    """
    rng  = np.random.default_rng(seed)
    n    = len(Y)
    nc   = max(1, int(np.floor(epsilon * n)))
    idx  = rng.choice(n, nc, replace=False)
    Y_c  = Y.copy()
    X_c  = X.copy()
    mask = np.zeros(n, dtype=bool)
    mask[idx] = True

    if ctype == 'vertical':
        Y_c[idx] = np.percentile(Y, 95) * 20

    elif ctype == 'moderate':
        Y_c[idx] = np.percentile(Y, 90) * 5

    elif ctype == 'leverage':
        X_c[idx, 1] = 5.0
        X_c[idx, 2] = 5.0
        Y_c[idx]    = np.percentile(Y, 55)

    else:
        raise ValueError(
            f"Unknown contamination type '{ctype}'. "
            "Choose from: 'vertical', 'moderate', 'leverage'."
        )

    return Y_c, X_c, mask


# ──────────────────────────────────────────────────────────────────
# Ground-truth benchmark
# ──────────────────────────────────────────────────────────────────

def ground_truth_var_es(dist, n, alpha=0.995, M=5000, seed=0):
    """
    Estimate true VaR and ES by simulating M clean portfolios.

    Parameters
    ----------
    dist : str
        Distribution name ('tweedie', 'lognormal', 'pareto', 'burr').
    n : int
        Portfolio size.
    alpha : float
        Confidence level (default 0.995).
    M : int
        Number of clean portfolios (default 5000).
    seed : int

    Returns
    -------
    var_true : float
    es_true : float
    """
    gen  = GENERATORS[dist]
    agg  = []
    for s in range(M):
        Xs = make_covariates(n, seed=seed + s)
        Ys = gen(n, Xs, seed=seed + 10000 + s)
        agg.append(Ys.sum())
    agg      = np.array(agg)
    var_true = np.quantile(agg, alpha)
    tail     = agg[agg >= var_true]
    es_true  = tail.mean() if len(tail) > 0 else var_true
    return var_true, es_true
