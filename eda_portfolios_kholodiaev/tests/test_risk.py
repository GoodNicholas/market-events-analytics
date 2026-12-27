import pytest
from fastapi.testclient import TestClient


@pytest.mark.parametrize("path", ["/info", "/risk/info"])
def test_info(client: TestClient, path: str) -> None:
    response = client.get(path)
    assert response.status_code == 200
    assert any("Ridge" in model for model in response.json()["models"])


def test_optimize_portfolio(user_client: TestClient) -> None:
    response = user_client.post(
        "/risk/optimize",
        json={
            "tickers": ["SBER", "GAZP", "LKOH", "ROSN"],
            "capital": 1_000_000,
            "model": "ridge",
            "strategy": "min_variance",
            "date": "2026-10-01",
        },
    )
    assert response.status_code == 200

    data = response.json()
    assert len(data["allocation"]) == 4

    weights = [item["weight"] for item in data["allocation"]]
    amounts = [item["amount"] for item in data["allocation"]]

    assert sum(weights) == pytest.approx(1)
    assert sum(amounts) == pytest.approx(1_000_000)
    assert data["volatility"] >= 0
    assert data["cvar"] >= data["var"]


@pytest.mark.parametrize("path", ["/forward", "/risk/optimize"])
@pytest.mark.parametrize(
    ("field", "value"),
    [("capital", -1_000_000), ("model", "unknown"), ("tickers", ["SBER", "SBER"])],
    ids=["invalid_capital", "invalid_model", "duplicate_tickers"],
)
def test_invalid_portfolio(user_client: TestClient, path: str, field: str, value: object) -> None:
    payload: dict[str, object] = {"tickers": ["SBER", "GAZP"], "capital": 1_000_000}
    payload[field] = value
    response = user_client.post(path, json=payload)
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", field]
