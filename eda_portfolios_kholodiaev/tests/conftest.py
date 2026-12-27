import os
from collections.abc import AsyncIterator, Iterator
from secrets import token_urlsafe

import pytest
from argon2 import PasswordHasher
from fastapi.testclient import TestClient
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.sql.compiler import TypeCompiler

POSTGRES = os.getenv("TEST_POSTGRES") == "1"


@compiles(JSONB, "sqlite")
def compile_jsonb(_type: JSONB, _compiler: TypeCompiler, **_kw: object) -> str:
    return "JSON"


@pytest.fixture(scope="session", autouse=True)
def passwords() -> Iterator[dict[str, str]]:
    # Настройки читаются при импорте приложения. Рабочий .env в тестах не нужен.
    with pytest.MonkeyPatch.context() as env:
        env.setenv("PYTHON_DOTENV_DISABLED", "1")
        if POSTGRES:
            if any(os.getenv(key) != "portfolio_test" for key in ("POSTGRES_USER", "POSTGRES_DB")):
                pytest.fail("Для тестов с PostgreSQL нужна отдельная БД из scripts/check.sh")
        else:
            for key in ("POSTGRES_USER", "POSTGRES_PASSWORD", "POSTGRES_DB"):
                env.setenv(key, "test")
            env.setenv("POSTGRES_PORT", "5432")
        env.setenv("JWT_SECRET", token_urlsafe(32))
        hasher = PasswordHasher()
        credentials = {role: token_urlsafe() for role in ("user", "admin")}
        for role, password in credentials.items():
            env.setenv(f"AUTH_{role.upper()}_HASH", hasher.hash(password))
        yield credentials


@pytest.fixture(scope="session")
def service() -> Iterator[TestClient]:
    from main import app

    # Одна петля событий на пул asyncpg.
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def client(service: TestClient, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    if POSTGRES:
        yield service
        return

    from main import app
    from risk_service.db.database import Base, get_session

    engine = create_async_engine("sqlite+aiosqlite:///:memory:")

    async def create_tables() -> None:
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)

    async def test_session() -> AsyncIterator[AsyncSession]:
        async with AsyncSession(engine, expire_on_commit=False) as session:
            yield session

    monkeypatch.setitem(app.dependency_overrides, get_session, test_session)
    assert service.portal is not None
    try:
        service.portal.call(create_tables)
        yield service
    finally:
        service.portal.call(engine.dispose)


def _login(client: TestClient, username: str, password: str) -> str:
    response = client.post("/token", data={"username": username, "password": password})
    assert response.status_code == 200
    assert response.json()["token_type"] == "bearer"
    return f"Bearer {response.json()['access_token']}"


@pytest.fixture
def user_client(
    client: TestClient, passwords: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> TestClient:
    token = _login(client, "user", passwords["user"])
    monkeypatch.setitem(client.headers, "Authorization", token)
    return client


@pytest.fixture
def admin_headers(client: TestClient, passwords: dict[str, str]) -> dict[str, str]:
    return {"Authorization": _login(client, "admin", passwords["admin"])}
