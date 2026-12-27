import pandas as pd

from .covariance import (
    calculate_expected_returns,
    classic_covariance,
    forecast_covariance,
    get_returns_matrix,
)
from .data import load_second_models, load_shares
from .metrics import (
    calculate_cvar,
    calculate_var,
    portfolio_return,
    portfolio_volatility,
    sharpe_ratio,
)
from .optimization import (
    efficient_frontier,
    optimize_max_sharpe,
    optimize_min_variance,
    optimize_target_return,
)
from .volatility import predict_volatility


def get_latest_date(tickers: list[str]) -> pd.Timestamp:

    shares = load_shares()
    features = load_second_models()['features']

    available = shares.loc[shares['SECID'].isin(tickers)].dropna(subset=features)

    available_dates = (available.groupby('TRADEDATE')['SECID'].nunique())

    latest_date = available_dates[available_dates == len(tickers)].index.max()

    if pd.isna(latest_date):
        raise ValueError('Нет доступных данных по выбранным акциям')

    return latest_date


def allocate_capital(weights: pd.Series, capital: float) -> pd.DataFrame:

    return pd.DataFrame({
        'Weight': weights,
        'Amount': weights * capital
    })


def analyze_portfolio(
    tickers: list[str],
    capital: float,
    model: str = 'ridge',
    strategy: str = 'min_variance',
    date: str | None = None,
    risk_free_rate: float = 0.14, # Ключевая ставка ЦБ РФ используется как приближение безрисковой ставки
    target_return: float | None = None
):

    # Определение даты
    if date is None:
        calculation_date = get_latest_date(tickers)
    else:
        calculation_date = pd.Timestamp(date)

    # Подготовка исторических данных
    returns_matrix = get_returns_matrix(tickers, calculation_date)

    expected_returns = calculate_expected_returns(returns_matrix)

    corr_matrix = returns_matrix.corr()

    # Выбор метода оценки риска
    if model == 'classic':
        cov = classic_covariance(returns_matrix)

    elif model == 'ridge':
        volatility = predict_volatility(tickers, calculation_date, 'first', 'Ridge')
        cov = forecast_covariance(volatility, corr_matrix)

    elif model == 'knn':
        volatility = predict_volatility(tickers, calculation_date, 'second', 'KNN')
        cov = forecast_covariance(volatility, corr_matrix)

    else:
        raise ValueError('Неизвестная модель')

    # Выбор критерия оптимизации
    if strategy == 'min_variance':
        weights = optimize_min_variance(cov)

    elif strategy == 'max_sharpe':
        weights = optimize_max_sharpe(expected_returns, cov, risk_free_rate)

    elif strategy == 'target_return':
        if target_return is None:
            raise ValueError('Необходимо указать целевую доходность')
        weights = optimize_target_return(expected_returns, cov, target_return)

    else:
        raise ValueError('Неизвестная стратегия')

    # Распределение капитала
    allocation = allocate_capital(weights, capital)

    # Расчёт эффективной границы
    frontier = efficient_frontier(expected_returns, cov)

    # Формирование результата
    return {
        'date': calculation_date.strftime('%Y-%m-%d'),
        'capital': capital,
        'model': model,
        'strategy': strategy,
        'allocation': allocation,
        'expected_return': portfolio_return(weights, expected_returns),
        'volatility': portfolio_volatility(weights, cov),
        'sharpe': sharpe_ratio(weights, expected_returns, cov, risk_free_rate),
        'var': calculate_var(weights, expected_returns, cov, capital),
        'cvar': calculate_cvar(weights, expected_returns, cov, capital),
        'correlation': corr_matrix,
        'frontier': frontier
    }