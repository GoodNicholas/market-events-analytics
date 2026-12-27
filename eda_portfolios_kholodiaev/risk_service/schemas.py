from datetime import date as Date
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class PortfolioRequest(BaseModel):
    model_config = ConfigDict(
        allow_inf_nan=False,
        extra='forbid',
        json_schema_extra={
            'examples': [{
                'tickers': ['SBER', 'GAZP', 'LKOH', 'ROSN'],
                'capital': 1000000,
                'model': 'ridge',
                'strategy': 'min_variance',
                'date': '2026-10-01',
                'risk_free_rate': 0.14
            }]
        }
    )

    tickers: list[str] = Field(min_length=2, description='Список тикеров акций Московской биржи')

    capital: float = Field(gt=0, description='Размер капитала в рублях')

    model: Literal['classic', 'ridge', 'knn'] = Field(default='ridge', description='Метод оценки портфельного риска')

    strategy: Literal[
        'min_variance',
        'max_sharpe',
        'target_return'
    ] = Field(default='min_variance', description='Критерий оптимизации портфеля')

    date: Date | None = Field(default=None, description='Дата оценки. По умолчанию последняя общая доступная дата')

    risk_free_rate: float = Field(default=0.14, ge = 0,le=1, description='Годовая безрисковая ставка в долях единицы')

    target_return: float | None = Field(default=None, description='Целевая годовая доходность в долях единицы')

    @field_validator('tickers')
    @classmethod
    def validate_tickers(cls, tickers: list[str]) -> list[str]:

        tickers = [ticker.strip().upper() for ticker in tickers]

        if not all(tickers):
            raise ValueError('Тикеры не должны быть пустыми')

        if len(tickers) != len(set(tickers)):
            raise ValueError('Тикеры не должны повторяться')

        return tickers

    @field_validator("date")
    @classmethod
    def proverka_chto_data_ne_iz_budushchego(cls, data_ocenki: Date | None) -> Date | None:
        if data_ocenki is not None:
            segodnya=Date.today()
            if data_ocenki>segodnya:
                raise ValueError("Дата оценки не может быть в будущем")
        return data_ocenki


class ForwardRequest(PortfolioRequest):
    """Только обученные модели. Исторический метод доступен в /risk/optimize."""

    model_config = ConfigDict(extra="forbid")
    model: Literal["ridge", "knn"] = Field(
        default="ridge", description="Ridge на четырёх или KNN на восьми признаках"
    )


class AllocationItem(BaseModel):

    ticker: str
    weight: float
    amount: float
    predicted_volatility: float | None = Field(
        default=None,
        description="Прогноз годовой волатильности акции в долях единицы. В старых записях и у classic отсутствует.",
    )


class FrontierPoint(BaseModel):

    expected_return: float
    volatility: float


class CorrelationMatrix(BaseModel):

    tickers: list[str]
    values: list[list[float]]


class PortfolioResponse(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    date: Date
    capital: float
    model: str
    strategy: str
    risk_free_rate: float

    expected_return: float
    volatility: float
    sharpe: float

    var: float
    cvar: float

    allocation: list[AllocationItem]

    correlation: CorrelationMatrix

    frontier: list[FrontierPoint]


class ForwardResponse(PortfolioResponse):
    history_id: int = Field(description="Идентификатор сохранённого расчёта")
    forecast_horizon: Literal[20] = Field(default=20, description="Горизонт в торговых наблюдениях")
    volatility: float = Field(description="Годовая волатильность портфеля в долях единицы")


class RiskInfoResponse(BaseModel):

    name: str = Field(description='Название сервиса')

    description: str = Field(description='Назначение сервиса')

    models: list[str] = Field(description='Доступные методы оценки риска')

    strategies: list[str] = Field(description='Критерии оптимизации портфеля')

    forecast_horizon: int = Field(description='Горизонт прогнозирования в торговых наблюдениях')

    risk_metrics: list[str] = Field(description='Рассчитываемые портфельные метрики')

    default_model: str=Field(description = 'Модель по умолчанию')
    prediction_target: str = Field(description="Что предсказывают модели")
    features: dict[str, list[str]] = Field( description='Признаки моделей ridge и knn')


class HealthResponse(BaseModel):
    status: Literal['ok']


class StatsResponse(BaseModel):
    calls: int
    errors: int
    p50_ms: float | None
    p95_ms: float|None
    p99_ms: float | None


class PortfolioHistoryItem(BaseModel):

    model_config = ConfigDict(from_attributes=True)

    id: int
    created_at: datetime
    date: Date

    tickers: list[str]
    capital: float

    model: str
    strategy: str
    risk_free_rate: float
    target_return: float | None

    expected_return: float
    volatility: float
    sharpe: float

    var: float
    cvar: float

    allocation: list[AllocationItem]


class PortfolioHistoryResponse(BaseModel):

    total: int
    limit: int
    offset: int

    items: list[PortfolioHistoryItem]
