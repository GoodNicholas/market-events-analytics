import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .metrics import portfolio_return, portfolio_volatility, sharpe_ratio


def optimize_min_variance(cov: pd.DataFrame) -> pd.Series:

    n = len(cov)

    initial_weights = np.ones(n) / n
    bounds = [(0, 1)] * n

    result = minimize( # type: ignore[call-overload]
        fun=lambda w: float(w @ cov @ w),
        x0=initial_weights,
        method='SLSQP',
        bounds=bounds,
        constraints={
            'type': 'eq',
            'fun': lambda w: np.sum(w) - 1
        },
        options={
            'ftol': 1e-12,
            'maxiter': 500
        }
    )

    if not result.success:
        raise ValueError(result.message)

    return pd.Series(result.x, index=cov.index)


def optimize_max_sharpe(
    expected_returns: pd.Series,
    cov: pd.DataFrame,
    risk_free_rate: float
) -> pd.Series:

    n = len(cov)

    initial_weights = np.ones(n) / n
    bounds = [(0, 1)] * n

    result = minimize( # type: ignore[call-overload]
        fun=lambda w: -sharpe_ratio(
            w, expected_returns, cov, risk_free_rate
        ),
        x0=initial_weights,
        method='SLSQP',
        bounds=bounds,
        constraints={
            'type': 'eq',
            'fun': lambda w: np.sum(w) - 1
        },
        options={
            'ftol': 1e-12,
            'maxiter': 500
        }
    )

    if not result.success:
        raise ValueError(result.message)

    return pd.Series(result.x, index=cov.index)


def optimize_target_return(
    expected_returns: pd.Series,
    cov: pd.DataFrame,
    target_return: float
) -> pd.Series:

    n = len(cov)

    initial_weights = np.ones(n) / n
    bounds = [(0, 1)] * n

    result = minimize( # type: ignore[call-overload]
        fun=lambda w: float(w @ cov @ w),
        x0=initial_weights,
        method='SLSQP',
        bounds=bounds,
        constraints=[
            {
                'type': 'eq',
                'fun': lambda w: np.sum(w) - 1
            },
            {
                'type': 'eq',
                'fun': lambda w: (
                    portfolio_return(w, expected_returns)
                    - target_return
                )
            }
        ],
        options={
            'ftol': 1e-12,
            'maxiter': 500
        }
    )

    if not result.success:
        raise ValueError(result.message)

    return pd.Series(result.x, index=cov.index)


def efficient_frontier(
    expected_returns: pd.Series,
    cov: pd.DataFrame,
    n_points: int = 100
) -> pd.DataFrame:

    min_var_weights = optimize_min_variance(cov)

    min_return = portfolio_return(min_var_weights, expected_returns)

    max_return = expected_returns.max()

    target_returns = np.linspace(min_return, max_return, n_points)

    results = []

    for target_return in target_returns:

        weights = optimize_target_return(expected_returns, cov, target_return)

        results.append({
            'return': portfolio_return(weights, expected_returns),
            'volatility': portfolio_volatility(weights, cov)
        })

    return pd.DataFrame(results)