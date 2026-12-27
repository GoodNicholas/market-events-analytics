from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from risk_service.auth import router as auth_router
from risk_service.data import load_first_models, load_second_models, load_shares
from risk_service.db.database import engine
from risk_service.monitoring import schitat_zaprosy
from risk_service.router import private, router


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
    description=(
        "Прогноз волатильности на 20 торговых наблюдений по историческому снимку MOEX. "
        "Для расчёта и чтения общей истории войдите через **Authorize** как "
        "**user** или **admin**. Удалять историю может только **admin**."
    ),
    lifespan=lifespan,
)
app.middleware('http')(schitat_zaprosy)


# в стандартном ответе есть input, а NaN и Infinity в json не лезут и вылетает 500
@app.exception_handler(RequestValidationError)
async def oshibka_validacii(request: Request, exc: RequestValidationError) -> JSONResponse:
    spisok_oshibok=[]
    for err in exc.errors():
        spisok_oshibok.append({"type": err['type'], 'loc': err["loc"],"msg": err['msg']})
    return JSONResponse(status_code=422, content = {"detail": spisok_oshibok})


app.include_router(auth_router)
app.include_router(private)
app.include_router(router)
