import pytest
from fastapi.testclient import TestClient


def test_get_history(client: TestClient) -> None:

    response = client.get('/risk/history')

    assert response.status_code == 200

    data = response.json()

    assert data['total'] >= 0
    assert data['limit'] == 10
    assert data['offset'] == 0
    assert isinstance(data['items'], list)


@pytest.mark.parametrize('model', ['classic', 'ridge', 'knn'])
def test_history_model_filter(
    client: TestClient,
    model: str
) -> None:

    response = client.get(
        '/risk/history',
        params={'model': model}
    )

    assert response.status_code == 200

    for item in response.json()['items']:
        assert item['model'] == model


def test_history_strategy_filter(client: TestClient) -> None:

    response = client.get(
        '/risk/history',
        params={'strategy': 'min_variance'}
    )

    assert response.status_code == 200

    for item in response.json()['items']:
        assert item['strategy'] == 'min_variance'


def test_history_pagination(client: TestClient) -> None:

    response = client.get(
        '/risk/history',
        params={'limit': 1, 'offset': 1}
    )

    assert response.status_code == 200

    data = response.json()

    assert data['limit'] == 1
    assert data['offset'] == 1
    assert len(data['items']) <= 1


@pytest.mark.parametrize(
    'params',
    [
        {'limit': 0},
        {'limit': 101},
        {'offset': -1}
    ]
)
def test_invalid_pagination(
    client: TestClient,
    params: dict[str, int]
) -> None:

    response = client.get('/risk/history', params=params)

    assert response.status_code == 422


def test_save_portfolio_history(client: TestClient) -> None:

    params = {
        'model': 'ridge',
        'strategy': 'min_variance',
        'limit': 1
    }

    before = client.get('/risk/history', params=params)

    assert before.status_code == 200

    response = client.post(
        '/risk/optimize',
        json={
            'tickers': ['SBER', 'GAZP', 'LKOH', 'ROSN'],
            'capital': 1_000_000,
            'model': 'ridge',
            'strategy': 'min_variance',
            'date': '2026-10-01'
        }
    )

    assert response.status_code == 200

    after = client.get('/risk/history', params=params)

    assert after.status_code == 200

    data = after.json()

    assert data['total'] == before.json()['total'] + 1

    record = data['items'][0]

    assert record['capital'] == 1_000_000
    assert record['model'] == 'ridge'
    assert record['strategy'] == 'min_variance'
    assert record['tickers'] == ['SBER', 'GAZP', 'LKOH', 'ROSN']

    for metric in ['expected_return', 'volatility', 'sharpe', 'var', 'cvar']:

        assert record[metric] == pytest.approx(
            response.json()[metric]
        )