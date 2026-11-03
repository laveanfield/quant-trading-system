"""
Reusable statistical functions.

"""

import numpy as np
from statsmodels.tsa.stattools import acf, adfuller


def simple_return(prices: np.ndarray) -> np.ndarray:
    """
    Calculates simple returns from a price series.

    Formula: R_t = P_t / P_{t-1} - 1

    Args:
        prices (np.ndarray): An array of asset prices over time.

    Returns:
        np.ndarray: An array of simple returns (length is one less than prices).
    """
    return prices[1:] / prices[:-1] - 1


def log_return(prices: np.ndarray) -> np.ndarray:
    """
    Calculates logarithmic returns from a price series.

    Formula: r_t = ln(P_t / P_{t-1})

    Args:
        prices (np.ndarray): An array of asset prices over time.

    Returns:
        np.ndarray: An array of log returns (length is one less than prices).
    """
    return np.log(prices[1:] / prices[:-1])


def volatility(
    returns: np.ndarray,
    annualize: bool = False,
    periods_per_year: int = 252
) -> float:
    """
    Calculates the standard deviation of returns (volatility).

    Formula: sigma = std(r).

    Args:
        returns (np.ndarray): An array of asset returns.
        annualize (bool, optional): Whether to annualize the volatility. Defaults to False.
        periods_per_year (int, optional): Number of trading periods in a year. Defaults to 252.

    Returns:
        float: The calculated volatility.
    """
    sigma = returns.std(ddof=1)
    if annualize:
        sigma *= np.sqrt(periods_per_year)
    
    return sigma


def sharpe_ratio(
    returns: np.ndarray,
    rf: float = 0.0,
    annualize: bool = True,
    periods_per_year: int = 252
) -> float:
    """
    Calculates the Sharpe ratio.

    Formula: SR = (mean(r) - rf) / std(r).

    Args:
        returns (np.ndarray): An array of asset returns.
        rf (float, optional): The risk-free rate per period. Defaults to 0.0.
        annualize (bool, optional): Whether to annualize the Sharpe ratio. Defaults to True.
        periods_per_year (int, optional): Number of trading periods in a year. Defaults to 252.

    Returns:
        float: The calculated Sharpe ratio.
    """
    excess = returns - rf
    sr = excess.mean() / excess.std(ddof=1)

    return sr * np.sqrt(periods_per_year) if annualize else sr


def sortino_ratio(
    returns: np.ndarray,
    target: float = 0.0,
    annualize: bool = True,
    periods_per_year: int = 252
) -> float:
    """
    Calculates the Sortino ratio.

    Similar to the Sharpe ratio, but the denominator penalizes only downside deviation 
    (returns below the target threshold).

    Args:
        returns (np.ndarray): An array of asset returns.
        target (float, optional): The minimum acceptable return threshold. Defaults to 0.0.
        annualize (bool, optional): Whether to annualize the Sortino ratio. Defaults to True.
        periods_per_year (int, optional): Number of trading periods in a year. Defaults to 252.

    Returns:
        float: The calculated Sortino ratio.
    """
    excess = returns - target
    downside = np.minimum(excess, 0)
    dd = np.sqrt((downside ** 2).mean())
    sr = excess.mean() / dd

    return sr * np.sqrt(periods_per_year) if annualize else sr


def max_drawdown(prices: np.ndarray) -> float:
    """
    Calculates the Maximum Drawdown (MDD).

    Formula: MDD = min_t[(P_t - Peak_t) / Peak_t], where Peak_t = max_{s<=t} P_s.

    Args:
        prices (np.ndarray): An array of asset prices.

    Returns:
        float: The maximum drawdown ratio (e.g., -0.25 represents a 25% drop).
    """
    running_max = np.maximum.accumulate(prices)
    return ((prices - running_max) / running_max).min()


def autocorr(x: np.ndarray, lag: int) -> float:
    """
    Calculates the autocorrelation for a given lag.

    Formula: ACF(k) = Corr(x_t, x_{t-k})

    Args:
        x (np.ndarray): The input time series array.
        lag (int): The lag at which to calculate the autocorrelation.

    Returns:
        float: The autocorrelation coefficient at the specified lag.

    Raises:
        ValueError: If `lag` is negative or greater than or equal to the length of the time series.
    """
    if lag < 0 or lag >= len(x):
        raise ValueError("lag must be between 0 and len(x) - 1")

    return float(acf(x, nlags=lag, fft=False)[lag])


def adf_regression_stat(
    x: np.ndarray,
    maxlag: int | None = None,
    regression: str = "c",
    autolag: str = "AIC"
) -> dict:
    """
    Perform the Augmented Dickey-Fuller test.

    Args:
        x (np.ndarray): The input time series array to test for stationarity.
        maxlag(int | None): Maximum number of lagged differences to include in the regression. 
            If None, the default value from `statsmodels` is used.
        regression(str): Deterministic terms included in the regression. Supported values include:
                - "c": Constant only.
                - "ct": Constant and linear trend.
                - "ctt": Constant, linear, and quadratic trend.
                - "n": No constant or trend.
        autolag(str): Method used to automatically select the lag length. Common options are 
            "AIC", "BIC", "t-stat", or None.

    Returns:
        float: The t-statistic of the lagged coefficient (beta).
    """
    if x.ndim != 1:
        raise ValueError("x must be a one-dimensional array")

    if not np.all(np.isfinite(x)):
        raise ValueError("x must contain only finite values")

    result = adfuller(x, maxlag=maxlag, regression=regression, autolag=autolag)

    return {
        "statistic": float(result[0]),
        "p_value": float(result[1]),
        "used_lag": int(result[2]),
        "n_obs": int(result[3]),
        "critical_values": result[4],
        "ic_best": float(result[5]) if len(result) > 5 else None
    }


def arch_lm_test(x: np.ndarray, lags: int = 10) -> dict:
    """
    Engle's ARCH Lagrange-Multiplier test for conditional heteroskedasticity.

    Regresses the squared series on its own lags. A small p-value means today's
    squared deviation is predictable from recent ones, i.e. volatility clustering
    is present as a statistical fact rather than a shape seen on an ACF plot.

    Args:
        x (np.ndarray): A demeaned return series (residuals).
        lags (int): Number of lags of the squared series to include. Defaults to 10.

    Returns:
        dict: LM statistic and p-value, plus the equivalent F statistic and p-value.
    """
    from statsmodels.stats.diagnostic import het_arch

    lm, lm_p, f_stat, f_p = het_arch(np.asarray(x, dtype=float), nlags=lags)

    return {
        "lm_statistic": float(lm),
        "lm_pvalue": float(lm_p),
        "f_statistic": float(f_stat),
        "f_pvalue": float(f_p),
        "lags": lags,
    }


def ljung_box_test(x: np.ndarray, lags: int = 10) -> dict:
    """
    Ljung-Box portmanteau test for autocorrelation up to `lags`.

    Run it on the return to check weak-form efficiency (expect a large p-value)
    and on the squared return to check volatility clustering (expect a tiny one).

    Args:
        x (np.ndarray): The input series.
        lags (int): Maximum lag tested jointly. Defaults to 10.

    Returns:
        dict: Q statistic, p-value and the lag used.
    """
    from statsmodels.stats.diagnostic import acorr_ljungbox

    result = acorr_ljungbox(np.asarray(x, dtype=float), lags=[lags], return_df=True)

    return {
        "statistic": float(result["lb_stat"].iloc[0]),
        "p_value": float(result["lb_pvalue"].iloc[0]),
        "lags": lags,
    }


def jarque_bera_test(x: np.ndarray) -> dict:
    """
    Jarque-Bera normality test based on skewness and excess kurtosis.

    Args:
        x (np.ndarray): The input series.

    Returns:
        dict: JB statistic, p-value, skewness and kurtosis.
    """
    from statsmodels.stats.stattools import jarque_bera as _jb

    stat, p_value, skew, kurtosis = _jb(np.asarray(x, dtype=float))

    return {
        "statistic": float(stat),
        "p_value": float(p_value),
        "skew": float(skew),
        "kurtosis": float(kurtosis),
    }