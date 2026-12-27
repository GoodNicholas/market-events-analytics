"""Один расчёт портфеля для обоих маршрутов."""

from datetime import date

from .portfolio import analyze_portfolio
from .schemas import (
    AllocationItem,
    CorrelationMatrix,
    FrontierPoint,
    PortfolioRequest,
    PortfolioResponse,
)


def calculate_portfolio(request: PortfolioRequest) -> PortfolioResponse:
    result = analyze_portfolio(
        tickers=request.tickers,
        capital=request.capital,
        model=request.model,
        strategy=request.strategy,
        date=request.date.isoformat() if request.date else None,
        risk_free_rate=request.risk_free_rate,
        target_return=request.target_return,
    )
    forecast = result["forecast"]
    if request.model != "classic" and forecast is None:
        raise RuntimeError("Модель не вернула прогноз")
    allocation = result["allocation"]
    return PortfolioResponse(
        date=date.fromisoformat(result["date"]),
        capital=result["capital"],
        model=result["model"],
        strategy=result["strategy"],
        risk_free_rate=request.risk_free_rate,
        expected_return=result["expected_return"],
        volatility=result["volatility"],
        sharpe=result["sharpe"],
        var=result["var"],
        cvar=result["cvar"],
        allocation=[
            AllocationItem(
                ticker=ticker,
                weight=float(allocation["Weight"].at[ticker]),
                amount=float(allocation["Amount"].at[ticker]),
                predicted_volatility=float(forecast.at[ticker]) if forecast is not None else None,
            )
            for ticker in request.tickers
        ],
        correlation=CorrelationMatrix(
            tickers=result["correlation"].columns.tolist(),
            values=result["correlation"].to_numpy().tolist(),
        ),
        frontier=[
            FrontierPoint(expected_return=row["return"], volatility=row["volatility"])
            for _, row in result["frontier"].iterrows()
        ],
    )
