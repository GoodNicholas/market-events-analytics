import pytest
from fastapi.testclient import TestClient
from main import app

client = TestClient(app)

def test_optimize_portfolio():

    response = client.post(
        '/risk/optimize',
        json={
            'tickers': ['SBER', 'GAZP', 'LKOH', 'ROSN'],
            'capital': 1_000_000,
            'model': 'ridge',
            'strategy': 'min_variance',
            'date': '2026-10-01'
        })
    assert response.status_code == 200

    data = response.json()
    assert len(data['allocation']) == 4

    weights = [item['weight'] for item in data['allocation']]
    amounts = [item['amount'] for item in data['allocation']]

    assert sum(weights) == pytest.approx(1)
    assert sum(amounts) == pytest.approx(1_000_000)
    assert data['volatility'] >= 0
    assert data['cvar'] >= data['var']


def test_invalid_capital():

    response = client.post(
        '/risk/optimize',
        json={
            'tickers': ['SBER', 'GAZP'],
            'capital': -1000000
        }
    )

    assert response.status_code == 422


def test_invalid_model():

    response = client.post(
        '/risk/optimize',
        json={
            'tickers': ['SBER', 'GAZP'],
            'capital': 1000000,
            'model': 'unknown'
        }
    )

    assert response.status_code == 422


def test_duplicate_tickers():

    response = client.post(
        '/risk/optimize',
        json={
            'tickers': ['SBER', 'SBER'],
            'capital': 1000000
        }
    )

    assert response.status_code == 422