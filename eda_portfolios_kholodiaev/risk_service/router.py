from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Path, Query
from fastapi.concurrency import run_in_threadpool
from sqlalchemy.ext.asyncio import AsyncSession

from .auth import ADMIN_RESPONSES, AUTH_RESPONSES, require_admin, require_user
from .data import load_first_models, load_second_models, load_shares
from .db.database import get_session
from .db.repository import (
    clear_portfolio_history,
    get_portfolio_by_id,
    get_portfolio_history,
    save_portfolio,
)
from .inference import calculate_portfolio
from .monitoring import poschitat_statistiku
from .schemas import (
    ForwardRequest,
    ForwardResponse,
    HealthResponse,
    PortfolioHistoryItem,
    PortfolioHistoryResponse,
    PortfolioRequest,
    PortfolioResponse,
    RiskInfoResponse,
    StatsResponse,
)

router = APIRouter(tags=["Portfolio Risk"])
private = APIRouter(dependencies=[Depends(require_user)], responses=AUTH_RESPONSES)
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


@private.post(
    "/forward",
    tags=["ML"],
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


@private.post(
    "/risk/optimize",
    tags=["Portfolio Risk"],
    summary="Оптимизация инвестиционного портфеля",
    response_model_exclude_none=True,
    status_code = 201,
    responses={400: {"description": "Недостаточно данных или неверные параметры оптимизации"}},
)
async def optimize_portfolio(request: PortfolioRequest, session: DB) -> PortfolioResponse:
    """Историческая или прогнозная ковариация и оптимизация портфеля методом Марковица."""
    response, _ = await calculate_and_save(request, session)
    return response


@router.get("/risk/info", summary="Информация о модуле оценки риска")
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
        ],

        default_model="ridge",
        prediction_target='Годовая волатильность акции на 20 торговых наблюдений',
        features={
            'ridge': load_first_models()['features'],
            "knn": load_second_models()["features"]
        }
    )


@router.get('/health', summary="Проверка, что сервис жив")
def health() -> HealthResponse:
    load_shares()
    load_first_models()
    load_second_models()
    return HealthResponse(status = 'ok')


# async чтобы deque не менялся из другого потока пока считаем
@router.get("/stats", summary='Статистика вызовов')
async def stats() -> StatsResponse:
    dannye_statistiki = poschitat_statistiku()
    return StatsResponse.model_validate(dannye_statistiki)


@private.get(
    "/history/{history_id}",
    summary="Один расчёт из истории",
    responses={404: {"description": 'Записи с таким id нет'}},
)
async def history_po_id(
    session: DB,
    history_id: int = Path(ge=1,le = 2147483647),
) -> PortfolioHistoryItem:
    zapis = await get_portfolio_by_id(session, history_id)
    if zapis is None:
        raise HTTPException(status_code=404, detail='Запись не найдена')
    result = PortfolioHistoryItem.model_validate(zapis)
    return result


@private.get("/risk/history", tags=["Portfolio Risk"], summary="История оптимизации портфелей")
@private.get(
    '/history',
    tags=["Portfolio Risk"],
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
        le = 2147483647,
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


@router.delete(
    "/history",
    status_code=204,
    dependencies=[Depends(require_admin)],
    summary="Удалить всю историю расчётов",
    description="Доступно только admin. Удаляет все записи для всех пользователей.",
    response_description="История очищена. Тело ответа пустое.",
    responses=ADMIN_RESPONSES,
)
async def clear_history(session: DB) -> None:
    await clear_portfolio_history(session)
