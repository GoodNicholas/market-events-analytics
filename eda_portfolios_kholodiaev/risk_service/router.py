from fastapi import APIRouter, HTTPException

from .portfolio import analyze_portfolio

from .schemas import (
    PortfolioRequest,
    PortfolioResponse,
    AllocationItem,
    FrontierPoint,
    CorrelationMatrix,
    RiskInfoResponse
)

router = APIRouter(prefix='/risk', tags=['Portfolio Risk'])

@router.post(
    '/optimize',
    response_model=PortfolioResponse,
    summary='Оптимизация инвестиционного портфеля',
    description=(
        'Оценка риска и оптимизация инвестиционного портфеля '
        'на основе исторических данных и ML-прогнозов волатильности. '
        'Возвращает оптимальные веса активов, распределение капитала, '
        'ожидаемую доходность, волатильность, коэффициент Шарпа, '
        'VaR, CVaR, корреляционную матрицу и эффективную границу Марковица.'
    ),
    responses={
        400: {
            'description': 'Недостаточно данных или некорректные параметры оптимизации'
        }
    }
)
def optimize_portfolio(request: PortfolioRequest):

    try:

        result = analyze_portfolio(
            tickers=request.tickers,
            capital=request.capital,
            model=request.model,
            strategy=request.strategy,
            date=request.date.isoformat() if request.date else None,
            risk_free_rate=request.risk_free_rate,
            target_return=request.target_return
        )

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    return PortfolioResponse(
        date=result['date'],
        capital=result['capital'],
        model=result['model'],
        strategy=result['strategy'],
        risk_free_rate=request.risk_free_rate,

        expected_return=result['expected_return'],
        volatility=result['volatility'],
        sharpe=result['sharpe'],

        var=result['var'],
        cvar=result['cvar'],

        allocation=[
            AllocationItem(
                ticker=ticker,
                weight=row['Weight'],
                amount=row['Amount']) for ticker, row in result['allocation'].iterrows()],

        correlation=CorrelationMatrix(
            tickers=result['correlation'].columns.tolist(),
            values=result['correlation'].to_numpy().tolist()),

        frontier=[
            FrontierPoint(
                expected_return=row['return'],
                volatility=row['volatility'] )for _, row in result['frontier'].iterrows()])


@router.get(
    '/info',
    response_model=RiskInfoResponse,
    summary='Информация о модуле оценки риска',
    description=(
        'Предоставляет информацию о назначении сервиса, '
        'используемых ML-моделях, стратегиях оптимизации портфеля, '
        'горизонте прогнозирования и рассчитываемых метриках риска.'
    ), response_description='Информация о функциональности модуля оценки риска')
def risk_info():

    return RiskInfoResponse(
        name='Portfolio Risk Service',

        description=(
            'Оценка инвестиционных рисков и оптимизация '
            'портфелей методом Марковица с использованием '
            'исторических данных и ML.'),

        models=[
            'Classic – историческая ковариационная матрица',
            'Ridge – ML-прогноз на четырёх признаках',
            'KNN – ML-прогноз на восьми признаках'],

        strategies=[
            'Minimum Variance – минимизация риска',
            'Maximum Sharpe – максимизация коэффициента Шарпа',
            'Target Return – оптимизация при заданной доходности'],

        forecast_horizon=20,

        risk_metrics=[
            'Expected Return',
            'Volatility',
            'Sharpe Ratio',
            'VaR',
            'CVaR'])