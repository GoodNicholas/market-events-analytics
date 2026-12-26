from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.concurrency import run_in_threadpool
from sqlalchemy.ext.asyncio import AsyncSession

from .db.database import get_session
from .db.repository import get_portfolio_history, save_portfolio
from .inference import calculate_portfolio
from .schemas import (
    ForwardRequest,
    ForwardResponse,
    PortfolioHistoryItem,
    PortfolioHistoryResponse,
    PortfolioRequest,
    PortfolioResponse,
    RiskInfoResponse,
)

router = APIRouter(prefix="/risk", tags=["Portfolio Risk"])
forward_router = APIRouter(tags=["ML"])
DB = Annotated[AsyncSession, Depends(get_session)]


async def calculate_and_save(
    request: PortfolioRequest, session: AsyncSession
) -> tuple[PortfolioResponse, int]:
    try:
        response = await run_in_threadpool(calculate_portfolio, request)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    history_id = await save_portfolio(session, request, response)
    return response, history_id


@forward_router.post(
    "/forward",
    summary="Прогноз волатильности акций и расчёт риска портфеля",
    responses={400: {"description": "Не хватает данных на дату оценки или задача неразрешима"}},
)
async def forward(request: ForwardRequest, session: DB) -> ForwardResponse:
    """Ridge или KNN оценивает волатильность на следующие 20 наблюдений.

    В allocation[].predicted_volatility возвращается годовая оценка для каждой бумаги.
    Поле volatility относится ко всему портфелю. Расчёт сохраняется в истории один раз.
    """
    response, history_id = await calculate_and_save(request, session)
    return ForwardResponse(history_id=history_id, **response.model_dump())


@router.post(
    "/optimize",
    summary="Оптимизация инвестиционного портфеля",
    response_model_exclude_none=True,
    responses={400: {"description": "Недостаточно данных или неверные параметры оптимизации"}},
)
async def optimize_portfolio(request: PortfolioRequest, session: DB) -> PortfolioResponse:
    """Историческая или прогнозная ковариация и оптимизация портфеля методом Марковица."""
    response, _ = await calculate_and_save(request, session)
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
def risk_info() -> RiskInfoResponse:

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
    session: DB,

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

) -> PortfolioHistoryResponse:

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
