from fastapi import FastAPI

from risk_service.router import router


app = FastAPI(title='Portfolio Risk API')

app.include_router(router)