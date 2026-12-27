from collections.abc import AsyncIterator, Iterator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.ext.asyncio import (
    AsyncConnection,
    AsyncSession,
    AsyncTransaction,
    create_async_engine,
)
from sqlalchemy.pool import NullPool

from main import app
from risk_service.db.database import DATABASE_URL, get_session


@pytest.fixture
def client() -> Iterator[TestClient]:

    test_engine = create_async_engine(
        DATABASE_URL,
        poolclass=NullPool
    )

    async def open_connection() -> tuple[AsyncConnection, AsyncTransaction]:

        connection = await test_engine.connect()
        transaction = await connection.begin()

        return connection, transaction

    with TestClient(app) as test_client:

        portal = test_client.portal
        assert portal is not None

        connection, transaction = portal.call(open_connection)

        async def override_get_session() -> AsyncIterator[AsyncSession]:

            async with AsyncSession(
                bind=connection,
                expire_on_commit=False,
                join_transaction_mode='create_savepoint'
            ) as session:

                yield session

        app.dependency_overrides[get_session] = override_get_session

        try:
            yield test_client

        finally:
            app.dependency_overrides.pop(get_session, None)

            portal.call(transaction.rollback)
            portal.call(connection.close)
            portal.call(test_engine.dispose)