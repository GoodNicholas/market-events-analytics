from datetime import date, datetime

from sqlalchemy import DateTime, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from .database import Base


class PortfolioHistory(Base):

    __tablename__ = 'portfolio_history'

    id: Mapped[int] = mapped_column(primary_key=True)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    date: Mapped[date]

    tickers: Mapped[list[str]] = mapped_column(JSONB)

    capital: Mapped[float]

    model: Mapped[str]

    strategy: Mapped[str]

    risk_free_rate: Mapped[float]

    target_return: Mapped[float | None]

    expected_return: Mapped[float]

    volatility: Mapped[float]

    sharpe: Mapped[float]

    var: Mapped[float]

    cvar: Mapped[float]

    allocation: Mapped[list[dict[str, str | float]]] = mapped_column(JSONB)