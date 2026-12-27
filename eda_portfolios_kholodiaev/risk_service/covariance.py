import numpy as np
import pandas as pd

from .data import load_shares


def get_returns_matrix(tickers: list[str], date: str | pd.Timestamp) -> pd.DataFrame:

    shares = load_shares()

    returns = shares.loc[
        (shares['SECID'].isin(tickers)) &
        (shares['TRADEDATE'] <= pd.to_datetime(date)),
        ['TRADEDATE', 'SECID', 'RETURNS']]

    returns_matrix = (
        returns.pivot(
            index='TRADEDATE',
            columns='SECID',
            values='RETURNS'
        )
        .sort_index()
        .reindex(columns=tickers)
        .tail(252)
        .dropna()
    )

    if len(returns_matrix) < 200:
        raise ValueError('Недостаточно исторических данных')

    return returns_matrix


def classic_covariance(returns_matrix: pd.DataFrame) -> pd.DataFrame:

    return returns_matrix.cov() * 252


def forecast_covariance(volatility: pd.Series, corr_matrix: pd.DataFrame) -> pd.DataFrame:

    D = np.diag(volatility.loc[corr_matrix.index])

    cov = D @ corr_matrix.to_numpy() @ D

    return pd.DataFrame(
        cov,
        index=corr_matrix.index,
        columns=corr_matrix.columns
    )


def calculate_expected_returns(returns_matrix: pd.DataFrame) -> pd.Series:

    return returns_matrix.mean() * 252