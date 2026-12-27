FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
WORKDIR /app
RUN useradd --system --uid 10001 --no-create-home portfolio
COPY requirements.txt ./
RUN python -m pip install --no-cache-dir --disable-pip-version-check -r requirements.txt
COPY first_models.joblib second_models.joblib shares_processed.parquet ./

FROM base AS checks
COPY requirements-dev.txt ./
RUN python -m pip install --no-cache-dir --disable-pip-version-check -r requirements-dev.txt
COPY pyproject.toml main.py example.json alembic.ini ./
COPY migrations/ ./migrations/
COPY risk_service/ ./risk_service/
COPY tests/ ./tests/
USER 10001
ENV MYPY_CACHE_DIR=/tmp/mypy RUFF_CACHE_DIR=/tmp/ruff
CMD ["sh", "-ec", "ruff check . && mypy . && alembic check && python -m pytest -q -o cache_dir=/tmp/pytest"]

FROM base AS runtime
COPY main.py example.json alembic.ini ./
COPY migrations/ ./migrations/
COPY risk_service/ ./risk_service/
USER 10001
EXPOSE 8000
CMD ["sh", "-ec", "alembic upgrade head && exec uvicorn main:app --host 0.0.0.0 --port 8000"]
