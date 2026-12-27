import json
from datetime import date, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

PRIMER = json.loads((Path(__file__).parents[1] / "example.json").read_text())


def vzyat_statistiku(client: TestClient) -> dict[str, float]:
    return client.get('/stats').json()


def test_info_pro_modeli(client: TestClient) -> None:
    data = client.get("/info").json()
    assert data['default_model']=="ridge"
    assert "20" in data["prediction_target"]
    assert len(data["features"]['ridge']) == 4
    assert len( data["features"]["knn"] )==8


def test_health(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {'status': "ok"}


def test_stats_schitaet_vyzovy_i_oshibki(client: TestClient) -> None:
    do = vzyat_statistiku(client)
    client.get("/info")
    client.get('/takogo_adresa_net')
    posle=vzyat_statistiku(client)

    assert posle["calls"] == do["calls"] + 2
    assert posle['errors'] == do['errors']+1
    assert 0 <= posle["p50_ms"] <= posle["p95_ms"] <= posle["p99_ms"]


def test_health_i_stats_ne_schitayutsya(client: TestClient) -> None:
    do = vzyat_statistiku(client)
    client.get("/health")
    client.get("/stats")
    assert vzyat_statistiku(client)["calls"] == do["calls"]


def test_padenie_tozhe_oshibka(user_client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    # импорт тут, иначе настройки БД читаются раньше фикстур
    from risk_service import router

    def slomano(request: object) -> None:
        raise RuntimeError('все сломалось')

    monkeypatch.setattr(router, "calculate_portfolio", slomano)
    do = vzyat_statistiku(user_client)
    with pytest.raises(RuntimeError):
        user_client.post("/risk/optimize", json=PRIMER)
    posle = vzyat_statistiku(user_client)
    assert posle["calls"]==do["calls"]+1
    assert posle["errors"] == do["errors"] + 1


@pytest.mark.parametrize("path", ['/forward', "/risk/optimize"])
@pytest.mark.parametrize("plohoe_chislo", ["Infinity", "-Infinity", 'NaN'])
def test_beskonechnyi_kapital(user_client: TestClient, path: str, plohoe_chislo: str) -> None:
    telo = '{"tickers": ["SBER", "GAZP"], "capital": ' + plohoe_chislo+"}"
    response = user_client.post(path, content=telo, headers={"Content-Type": "application/json"})
    assert response.status_code == 422
    oshibka = response.json()["detail"][0]
    assert set(oshibka) == {"type", "loc", "msg"}
    assert oshibka["loc"] == ["body", "capital"]


@pytest.mark.parametrize("path", ["/forward", "/risk/optimize"])
@pytest.mark.parametrize(
    ("pole", "znachenie"),
    [
        ("risk_free_rate", 14),
        ("risk_free_rate", -0.1),
        ('date', "9999-01-01"),
        ("date", str(date.today() + timedelta(days=1))),
        ("lishnee_pole", 1),
    ],
)
def test_plohie_polya(user_client: TestClient, path: str, pole: str, znachenie: object) -> None:
    response = user_client.post(path, json = PRIMER | {pole: znachenie})
    assert response.status_code == 422
    assert response.json()['detail'][0]["loc"] == ["body", pole]


@pytest.mark.parametrize("path", ["/history", "/risk/history"])
def test_ogromnyi_offset(user_client: TestClient, path: str) -> None:
    response = user_client.get(f"{path}?offset=99999999999999999999")
    assert response.status_code == 422
    assert user_client.get(f"{path}?offset=2147483647").status_code == 200


def test_history_po_id(user_client: TestClient, admin_headers: dict[str, str]) -> None:
    sozdali = user_client.post("/forward", json=PRIMER).json()
    nomer = sozdali["history_id"]

    response = user_client.get(f"/history/{nomer}")
    assert response.status_code == 200
    assert response.json()["id"] == nomer
    assert response.json()['allocation'] == sozdali["allocation"]

    user_client.delete("/history", headers=admin_headers)
    assert user_client.get(f"/history/{nomer}").status_code==404


@pytest.mark.parametrize(
    ("nomer", "kod"), [("0", 422), ("2147483648", 422), ('abc', 422), ("2147483647", 404)]
)
def test_history_granicy_id(user_client: TestClient, nomer: str, kod: int) -> None:
    assert user_client.get(f"/history/{nomer}").status_code == kod


def test_history_po_id_bez_tokena(client: TestClient) -> None:
    assert client.get("/history/1").status_code == 401
