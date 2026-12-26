from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from main import app


@pytest.fixture(scope="session")
def client() -> Iterator[TestClient]:
    # Одна петля событий на пул asyncpg. Самостоятельная база создаётся в scripts/check.sh.
    with TestClient(app) as service:
        yield service
