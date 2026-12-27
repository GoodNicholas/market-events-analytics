from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.concurrency import run_in_threadpool
from sqlalchemy.ext.asyncio import AsyncSession

from .db.database import get_session
from .db.repository import get_portfolio_history, save_portfolio
from .portfolio import analyze_portfolio
from .schemas import (
    AllocationItem,
    CorrelationMatrix,
    FrontierPoint,
    PortfolioHistoryItem,
    PortfolioHistoryResponse,
    PortfolioRequest,
    PortfolioResponse,
    RiskInfoResponse,
)

router = APIRouter(prefix='/risk', tags=['Portfolio Risk'])


@router.post(
    '/optimize',
    response_model=PortfolioResponse,
    summary='Оптимизация инвестиционного портфеля',
    description=(
        'Оценка риска и оптимизация инвестиционного портфеля '
        'на основе исторических данных и ML-прогнозов волатильности. '
        'Возвращает оптимальные веса активов, распределение капитала, '
        'ожидаемую доходность, волатильность, коэффициент Шарпа, '
        'VaR, CVaR, корреляционную матрицу и эффективную границу Марковица.'
    ),
    responses={
        400: {
            'description': 'Недостаточно данных или некорректные параметры оптимизации'
        }
    }
)
async def optimize_portfolio(
    request: PortfolioRequest,
    session: AsyncSession = Depends(get_session)  # noqa: B008
):

    try:

        result = await run_in_threadpool(
            analyze_portfolio,
            tickers=request.tickers,
            capital=request.capital,
            model=request.model,
            strategy=request.strategy,
            date=request.date.isoformat() if request.date else None,
            risk_free_rate=request.risk_free_rate,
            target_return=request.target_return
        )

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    response = PortfolioResponse(
        date=result['date'],
        capital=result['capital'],
        model=result['model'],
        strategy=result['strategy'],
        risk_free_rate=request.risk_free_rate,

        expected_return=result['expected_return'],
        volatility=result['volatility'],
        sharpe=result['sharpe'],

        var=result['var'],
        cvar=result['cvar'],

        allocation=[
            AllocationItem(
                ticker=ticker,
                weight=row['Weight'],
                amount=row['Amount']
            )
            for ticker, row in result['allocation'].iterrows()
        ],

        correlation=CorrelationMatrix(
            tickers=result['correlation'].columns.tolist(),
            values=result['correlation'].to_numpy().tolist()
        ),

        frontier=[
            FrontierPoint(
                expected_return=row['return'],
                volatility=row['volatility']
            )
            for i, row in result['frontier'].iterrows()
        ]
    )

    await save_portfolio(session, request, response)

    return response


@router.get(
    '/info',
    response_model=RiskInfoResponse,
    summary='Информация о модуле оценки риска',
    description=(
        'Предоставляет информацию о назначении сервиса, '
        'используемых ML-моделях, стратегиях оптимизации портфеля, '
        'горизонте прогнозирования и рассчитываемых метриках риска.'
    ),
    response_description='Информация о функциональности модуля оценки риска'
)
def risk_info():

    return RiskInfoResponse(
        name='Portfolio Risk Service',

        description=(
            'Оценка инвестиционных рисков и оптимизация '
            'портфелей методом Марковица с использованием '
            'исторических данных и ML.'
        ),

        models=[
            'Classic – историческая ковариационная матрица',
            'Ridge – ML-прогноз на четырёх признаках',
            'KNN – ML-прогноз на восьми признаках'
        ],

        strategies=[
            'Minimum Variance – минимизация риска',
            'Maximum Sharpe – максимизация коэффициента Шарпа',
            'Target Return – оптимизация при заданной доходности'
        ],

        forecast_horizon=20,

        risk_metrics=[
            'Expected Return',
            'Volatility',
            'Sharpe Ratio',
            'VaR',
            'CVaR'
        ]
    )


@router.get(
    '/history',
    response_model=PortfolioHistoryResponse,
    summary='История оптимизации портфелей',
    description=(
        'Возвращает историю выполненных расчётов '
        'с возможностью фильтрации по методу оценки риска '
        'и стратегии оптимизации, а также с поддержкой пагинации.'
    ),
    response_description='История расчётов портфельного риска'
)
async def history(

    model: Literal['classic', 'ridge', 'knn'] | None = Query(
        default=None,
        description='Метод оценки портфельного риска'
    ),

    strategy: Literal[
        'min_variance',
        'max_sharpe',
        'target_return'
    ] | None = Query(
        default=None,
        description='Стратегия оптимизации портфеля'
    ),

    limit: int = Query(
        default=10,
        ge=1,
        le=100,
        description='Максимальное количество записей'
    ),

    offset: int = Query(
        default=0,
        ge=0,
        description='Количество пропускаемых записей'
    ),

    session: AsyncSession = Depends(get_session)  # noqa: B008
):

    records, total = await get_portfolio_history(
        session=session,
        model=model,
        strategy=strategy,
        limit=limit,
        offset=offset
    )

    return PortfolioHistoryResponse(
        total=total,
        limit=limit,
        offset=offset,

        items=[
            PortfolioHistoryItem.model_validate(record)
            for record in records
        ]
    )