import pandas as pd

from .data import (
    load_shares,
    load_first_models,
    load_second_models
)

def predict_volatility(
    tickers: list[str],
    date: str | pd.Timestamp,
    experiment: str,
    model_name: str
) -> pd.Series:

    shares = load_shares()
    date = pd.to_datetime(date)

    if experiment == 'first':
        saved_models = load_first_models()

    elif experiment == 'second':
        saved_models = load_second_models()

    else:
        raise ValueError('Неизвестный эксперимент')

    features = saved_models['features']
    model, scaler = saved_models['models'][model_name]

    selected = shares.loc[
        (shares['SECID'].isin(tickers)) &
        (shares['TRADEDATE'] == date)].set_index('SECID')

    X = selected[features].reindex(tickers)

    if X.isna().any().any():
        raise ValueError('Недостаточно данных для прогнозирования')

    X_scaled = scaler.transform(X)
    predictions = model.predict(X_scaled)

    return pd.Series(
        predictions,
        index=X.index,
        name='Predicted_volatility'
    )