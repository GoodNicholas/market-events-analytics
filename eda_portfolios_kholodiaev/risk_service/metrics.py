import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.stats import norm


def portfolio_return(weights: NDArray[np.float64] | pd.Series, expected_returns: pd.Series) -> float:

    return float(weights @ expected_returns)


def portfolio_volatility(weights: NDArray[np.float64] | pd.Series, cov: pd.DataFrame) -> float:

    return float(np.sqrt(weights @ cov @ weights))


def sharpe_ratio(
    weights: NDArray[np.float64] | pd.Series,
    expected_returns: pd.Series,
    cov: pd.DataFrame,
    risk_free_rate: float
) -> float:

    p_return = portfolio_return(weights, expected_returns)
    p_volatility = portfolio_volatility(weights, cov)

    return (p_return - risk_free_rate) / p_volatility


def calculate_var(
    weights: NDArray[np.float64] | pd.Series,
    expected_returns: pd.Series,
    cov: pd.DataFrame,
    capital: float,
    horizon: int = 20,
    confidence: float = 0.95
) -> float:

    p_return = portfolio_return(weights, expected_returns)
    p_volatility = portfolio_volatility(weights, cov)

    mu_h = p_return * horizon / 252
    sigma_h = p_volatility * np.sqrt(horizon / 252)

    z = norm.ppf(confidence)

    var = capital * (z * sigma_h - mu_h)

    return float(var)


def calculate_cvar(
    weights: NDArray[np.float64] | pd.Series,
    expected_returns: pd.Series,
    cov: pd.DataFrame,
    capital: float,
    horizon: int = 20,
    confidence: float = 0.95
) -> float:

    p_return = portfolio_return(weights, expected_returns)
    p_volatility = portfolio_volatility(weights, cov)

    mu_h = p_return * horizon / 252
    sigma_h = p_volatility * np.sqrt(horizon / 252)

    z = norm.ppf(confidence)

    cvar = capital * (
        sigma_h * norm.pdf(z) / (1 - confidence) - mu_h
    )

    return float(cvar)
