"""
Deep dive — Why the ADF t-statistic does NOT follow a Student's t-distribution under H0.

Monte Carlo simulation: generates thousands of random walks (where H0 is true: unit root
exists), calculates the ADF t-statistic for each, and compares the EMPIRICAL distribution
with (a) the standard N(0,1) distribution and (b) the known Dickey-Fuller critical values
table (looked up, cannot be derived algebraically).

"""

import numpy as np
from scipy import stats


def adf_t_stat(x: np.ndarray, with_const: bool = True) -> float:
    """
    Calculates the Augmented Dickey-Fuller (ADF) t-statistic for a time series.

    Args:
        x (np.ndarray): The input time series array (e.g., prices or index values).
        with_const (bool, optional): Whether to include a constant (drift) in the
            regression. Defaults to True.

    Returns:
        float: The calculated ADF t-statistic.
    """
    y = x[1:]
    y_lag = x[:-1]
    dy = y - y_lag
    
    if with_const:
        X = np.column_stack([np.ones_like(y_lag), y_lag])
        idx = 1
    else:
        X = y_lag.reshape(-1, 1)
        idx = 0
        
    beta_hat, *_ = np.linalg.lstsq(X, dy, rcond=None)
    resid = dy - X @ beta_hat
    
    n, k = X.shape
    sigma2 = (resid ** 2).sum() / (n - k)
    cov_beta = sigma2 * np.linalg.inv(X.T @ X)
    se = np.sqrt(cov_beta[idx, idx])
    
    return beta_hat[idx] / se


if __name__ == "__main__":
    rng = np.random.default_rng(123)
    n_sims = 10_000
    T = 250  # ~1 year of daily data

    # H0 IS TRULY TRUE: generate pure random walks (unit root), no drift/mean-reversion
    t_stats = np.empty(n_sims)
    for i in range(n_sims):
        eps = rng.normal(0, 1, T)
        y = np.cumsum(eps)
        t_stats[i] = adf_t_stat(y, with_const=True)  # matches the specification used in Milestone 2

    # Note: Terminal output formatting lines (====) are kept for console readability.
    print("=" * 72)
    print(f"Simulating {n_sims} independent random walks (T={T}), all with H0 TRUE")
    print("=" * 72)
    print(f"Mean  of simulated t-stats = {t_stats.mean():+.4f}   (Standard N(0,1) would yield ~0)")
    print(f"Std   of simulated t-stats = {t_stats.std():.4f}    (Standard N(0,1) would yield ~1)")
    print(f"Skew  of simulated t-stats = {stats.skew(t_stats):+.4f}   (Standard N(0,1) would yield 0 -- clearly left-skewed)")

    print("\nQuantile comparison: empirical vs N(0,1) vs Dickey-Fuller table (constant, large T)")
    known_df_table = {0.01: -3.43, 0.05: -2.86, 0.10: -2.57}  # looked up values, cannot be derived algebraically
    
    for q in [0.01, 0.05, 0.10]:
        emp_q = np.quantile(t_stats, q)
        norm_q = stats.norm.ppf(q)
        df_q = known_df_table[q]
        print(f"  q={q:.0%} | simulated = {emp_q:+.3f} | N(0,1) predicted = {norm_q:+.3f} "
              f"| Dickey-Fuller table = {df_q:+.3f}")

    print("\n=> Simulated t-stats are left-skewed with quantiles FAR more negative than N(0,1) predictions,")
    print("   and closely match the Dickey-Fuller table -- this is why statsmodels/any software")
    print("   must LOOK UP A TABLE (or simulate) to get the p-value for the ADF test, not use the Student's t-table.")