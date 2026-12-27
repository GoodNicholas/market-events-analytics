from collections.abc import Sequence

from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from ..schemas import PortfolioRequest, PortfolioResponse
from .models import PortfolioHistory


async def save_portfolio(
    session: AsyncSession,
    request: PortfolioRequest,
    response: PortfolioResponse
) -> int:

    record = PortfolioHistory(
        date=response.date,
        tickers=request.tickers,
        capital=response.capital,
        model=response.model,
        strategy=response.strategy,
        risk_free_rate=response.risk_free_rate,
        target_return=request.target_return,

        expected_return=response.expected_return,
        volatility=response.volatility,
        sharpe=response.sharpe,

        var=response.var,
        cvar=response.cvar,

        allocation=[item.model_dump(mode='json', exclude_none=True) for item in response.allocation]
    )

    session.add(record)

    await session.commit()
    return record.id


async def get_portfolio_history(
    session: AsyncSession,
    model: str | None,
    strategy: str | None,
    limit: int,
    offset: int
) -> tuple[Sequence[PortfolioHistory], int]:

    query = select(PortfolioHistory)

    count_query = select(func.count()).select_from(PortfolioHistory)

    if model is not None:
        query = query.where(PortfolioHistory.model == model)

        count_query = count_query.where(PortfolioHistory.model == model)

    if strategy is not None:
        query = query.where(PortfolioHistory.strategy == strategy)

        count_query = count_query.where(PortfolioHistory.strategy == strategy)

    total_result = await session.execute(count_query)

    total = total_result.scalar_one()

    query = (
        query
        .order_by(PortfolioHistory.id.desc())
        .limit(limit)
        .offset(offset)
    )

    result = await session.execute(query)

    records = result.scalars().all()

    return records, total


async def get_portfolio_by_id(session: AsyncSession, history_id: int) -> PortfolioHistory | None:
    nashli = await session.get(PortfolioHistory,history_id)
    return nashli


async def clear_portfolio_history(session: AsyncSession) -> None:
    await session.execute(delete(PortfolioHistory))
    await session.commit()
