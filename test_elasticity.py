import numpy as np
from elasticity_model import multiple_regression_demand, optimal_monopoly_price, forecast_accuracy_metrics

def test_multiple_regression_and_mr_mc_pricing():
    prices = np.array([20.0, 24.0, 28.0, 32.0, 36.0, 40.0])
    promo = np.array([800.0, 1200.0, 900.0, 1500.0, 1100.0, 1800.0])
    qty = 4000.0 * (prices ** -1.50) * (promo ** 0.30)
    res = multiple_regression_demand(prices, promo, qty)
    assert res["r_squared"] > 0.999
    assert optimal_monopoly_price(marginal_cost=10.0, ped=-1.50) == 30.0

def test_forecast_metrics():
    metrics = forecast_accuracy_metrics(np.array([100.0, 200.0]), np.array([110.0, 190.0]))
    assert metrics["MAD"] == 10.0
    assert metrics["MSE"] == 100.0
