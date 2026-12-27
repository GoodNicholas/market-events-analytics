import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

EXAMPLE = json.loads((Path(__file__).parents[1] / "example.json").read_text())


def test_get_history(user_client: TestClient) -> None:
    response = user_client.get("/risk/history")
    assert response.status_code == 200
    data = response.json()
    assert data["total"] >= 0
    assert data["limit"] == 10
    assert data["offset"] == 0
    assert isinstance(data["items"], list)


@pytest.mark.parametrize("model", ["classic", "ridge", "knn"])
def test_history_model_filter(user_client: TestClient, model: str) -> None:
    saved = user_client.post("/risk/optimize", json=EXAMPLE | {"model": model})
    assert saved.status_code == 201
    response = user_client.get("/risk/history", params={"model": model})
    assert response.status_code == 200
    assert response.json()["items"]
    for item in response.json()["items"]:
        assert item["model"] == model


def test_history_strategy_filter(user_client: TestClient) -> None:
    saved = user_client.post("/forward", json=EXAMPLE)
    assert saved.status_code == 200
    response = user_client.get("/risk/history", params={"strategy": "min_variance"})
    assert response.status_code == 200
    assert response.json()["items"]
    for item in response.json()["items"]:
        assert item["strategy"] == "min_variance"


def test_history_pagination(user_client: TestClient) -> None:
    before = user_client.get("/history").json()["total"]
    ids: dict[str, int] = {}
    for model in ("ridge", "knn"):
        saved = user_client.post("/forward", json=EXAMPLE | {"model": model})
        assert saved.status_code == 200
        ids[model] = saved.json()["history_id"]

    for offset, model in enumerate(("knn", "ridge")):
        response = user_client.get("/risk/history", params={"limit": 1, "offset": offset})
        assert response.status_code == 200
        page = response.json()
        assert page["limit"] == 1
        assert page["offset"] == offset
        assert page["total"] == before + 2
        assert [row["id"] for row in page["items"]] == [ids[model]]


def test_history_combined_filters(user_client: TestClient) -> None:
    params = {"model": "ridge", "strategy": "min_variance"}
    before = user_client.get("/history", params=params).json()["total"]
    match = user_client.post("/forward", json=EXAMPLE | params)
    assert match.status_code == 200
    for other in ({"model": "knn"}, {"strategy": "max_sharpe"}):
        assert user_client.post("/forward", json=EXAMPLE | other).status_code == 200

    response = user_client.get("/history", params=params)
    assert response.status_code == 200
    page = response.json()
    assert page["total"] == before + 1
    assert page["items"][0]["id"] == match.json()["history_id"]


@pytest.mark.parametrize("params", [{"limit": 0}, {"limit": 101}, {"offset": -1}])
def test_invalid_pagination(user_client: TestClient, params: dict[str, int]) -> None:
    response = user_client.get("/risk/history", params=params)
    assert response.status_code == 422


def test_save_portfolio_history(user_client: TestClient) -> None:
    params: dict[str, str | int] = {"model": "ridge", "strategy": "min_variance", "limit": 1}

    before = user_client.get("/risk/history", params=params)
    assert before.status_code == 200

    response = user_client.post("/risk/optimize", json=EXAMPLE)
    assert response.status_code == 201

    after = user_client.get("/risk/history", params=params)
    assert after.status_code == 200
    data = after.json()
    assert data["total"] == before.json()["total"] + 1

    record = data["items"][0]
    assert record["capital"] == 1_000_000
    assert record["model"] == "ridge"
    assert record["strategy"] == "min_variance"
    assert record["tickers"] == ["SBER", "GAZP", "LKOH", "ROSN"]

    for metric in ["expected_return", "volatility", "sharpe", "var", "cvar"]:
        assert record[metric] == pytest.approx(response.json()[metric])
