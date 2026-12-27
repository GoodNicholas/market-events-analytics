import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from risk_service.data import _load_models

EXAMPLE = json.loads((Path(__file__).parents[1] / "example.json").read_text())


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("ridge", [0.2434262909, 0.3618616974, 0.3344827190, 0.3718104475]),
        ("knn", [0.1974470981, 0.2944892403, 0.2592953379, 0.3476732620]),
    ],
)
def test_forecast_and_history(user_client: TestClient, model: str, expected: list[float]) -> None:
    history = f"/risk/history?model={model}&limit=1"
    before = user_client.get(history).json()["total"]
    response = user_client.post("/forward", json=EXAMPLE | {"model": model})
    assert response.status_code == 200
    data = response.json()
    assert data["date"] == EXAMPLE["date"]
    assert data["model"] == model
    assert data["forecast_horizon"] == 20
    assert [row["ticker"] for row in data["allocation"]] == EXAMPLE["tickers"]
    actual = [row["predicted_volatility"] for row in data["allocation"]]
    assert actual == pytest.approx(expected, abs=1e-7)
    assert sum(row["weight"] for row in data["allocation"]) == pytest.approx(1)
    page = user_client.get(history).json()
    assert page["total"] == before + 1
    assert page["items"][0]["id"] == data["history_id"]
    assert page["items"][0]["allocation"] == data["allocation"]


def test_forward_and_clear_history(user_client: TestClient, admin_headers: dict[str, str]) -> None:
    response = user_client.post("/forward", json=EXAMPLE)
    assert response.status_code == 200
    result = response.json()
    assert result["model"] == "ridge"
    assert result["volatility"] > 0

    assert user_client.delete("/history").status_code == 403
    history = user_client.get("/history").json()
    assert history["items"][0]["id"] == result["history_id"]
    assert history["items"][0]["allocation"] == result["allocation"]

    deleted = user_client.delete("/history", headers=admin_headers)
    assert deleted.status_code == 204
    assert not deleted.content
    assert user_client.get("/history").json()["total"] == 0


def test_rejected_input_does_not_create_history(user_client: TestClient) -> None:
    before = user_client.get("/risk/history").json()["total"]
    assert user_client.post("/forward", json=EXAMPLE | {"model": "classic"}).status_code == 422
    assert user_client.post("/forward", json=EXAMPLE | {"date": "2000-01-01"}).status_code == 400
    assert user_client.post("/forward", json=EXAMPLE | {"typo": 1}).status_code == 422
    assert user_client.get("/risk/history").json()["total"] == before


def test_classic_stays_available(user_client: TestClient) -> None:
    response = user_client.post("/risk/optimize", json=EXAMPLE | {"model": "classic"})
    assert response.status_code == 200
    assert "predicted_volatility" not in response.json()["allocation"][0]


def test_reject_modified_model_before_loading(tmp_path: Path) -> None:
    artifact = tmp_path / "changed.joblib"
    artifact.write_bytes(b"not a model")
    with pytest.raises(RuntimeError, match="Контрольная сумма"):
        _load_models(artifact, "0" * 64)


def test_latest_common_date_and_order(user_client: TestClient) -> None:
    tickers = list(reversed(EXAMPLE["tickers"]))
    result = user_client.post("/forward", json={"tickers": tickers, "capital": 100000})
    assert result.status_code == 200
    data = result.json()
    assert data["date"] == "2026-11-05"
    assert data["model"] == "ridge"
    assert [row["ticker"] for row in data["allocation"]] == tickers
    assert all(row["predicted_volatility"] is not None for row in data["allocation"])


def test_openapi_contract(client: TestClient) -> None:
    api = client.get("/openapi.json").json()
    assert "/forward" in api["paths"]
    request = api["components"]["schemas"]["ForwardRequest"]
    assert request["properties"]["model"]["enum"] == ["ridge", "knn"]
    assert request["additionalProperties"] is False
