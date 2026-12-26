from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from risk_service.data import load_first_models, load_second_models, load_shares
from risk_service.db.database import engine
from risk_service.router import forward_router, router


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    # Проверяем артефакты и схему снимка до первого запроса.
    try:
        shares = load_shares()
        for bundle, name in ((load_first_models(), "Ridge"), (load_second_models(), "KNN")):
            if name not in bundle["models"] or not set(bundle["features"]) <= set(shares.columns):
                raise RuntimeError(f"Модель {name} несовместима с данными")
        yield
    finally:
        await engine.dispose()


app = FastAPI(
    title="Portfolio Risk API",
    description="Прогноз волатильности на 20 торговых наблюдений по историческому снимку MOEX.",
    lifespan=lifespan,
)
app.include_router(forward_router)
app.include_router(router)
