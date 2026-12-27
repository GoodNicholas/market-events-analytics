import os
from time import time

import jwt
import pytest
from fastapi.testclient import TestClient


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("POST", "/forward"),
        ("POST", "/risk/optimize"),
        ("GET", "/history"),
        ("GET", "/risk/history"),
        ("DELETE", "/history"),
    ],
)
def test_missing_token(client: TestClient, method: str, path: str) -> None:
    response = client.request(method, path)
    assert response.status_code == 401
    assert response.headers["WWW-Authenticate"] == "Bearer"


def test_wrong_password(client: TestClient, passwords: dict[str, str]) -> None:
    response = client.post("/token", data={"username": "admin", "password": passwords["user"]})
    assert response.status_code == 401
    assert "access_token" not in response.json()


def test_missing_secret(
    client: TestClient, passwords: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("JWT_SECRET")
    response = client.post("/token", data={"username": "user", "password": passwords["user"]})
    assert response.status_code == 503
    assert "access_token" not in response.json()


def test_invalid_tokens(client: TestClient) -> None:
    secret = os.environ["JWT_SECRET"]
    claims = {"sub": "admin", "exp": int(time()) + 60}
    for token in (
        "invalid",
        jwt.encode(claims, "x" * 32, algorithm="HS256"),
        jwt.encode({**claims, "exp": 0}, secret, algorithm="HS256"),
        jwt.encode({"sub": "admin"}, secret, algorithm="HS256"),
        jwt.encode({"exp": claims["exp"]}, secret, algorithm="HS256"),
    ):
        response = client.delete("/history", headers={"Authorization": f"Bearer {token}"})
        assert response.status_code == 401
        assert response.headers["WWW-Authenticate"] == "Bearer"


def test_swagger_auth(client: TestClient) -> None:
    schema = client.get("/openapi.json").json()
    scheme = schema["components"]["securitySchemes"]["OAuth2PasswordBearer"]
    assert scheme["flows"]["password"]["tokenUrl"] == "token"
    paths = schema["paths"]
    assert not paths["/info"]["get"].get("security")
    assert "application/x-www-form-urlencoded" in paths["/token"]["post"]["requestBody"]["content"]
    assert paths["/forward"]["post"]["security"]
    delete = paths["/history"]["delete"]
    assert delete["security"]
    assert {"204", "401", "403"} <= delete["responses"].keys()
