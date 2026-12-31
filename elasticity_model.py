import numpy as np
from scipy import stats
import matplotlib.pyplot as plt

def multiple_regression_demand(prices: np.ndarray, promo_spend: np.ndarray, quantities: np.ndarray) -> dict:
    """Fits log-log multiple regression: ln(Q) = b0 + b1*ln(P) + b2*ln(Promo) with t-stats & p-values."""
    n = len(quantities)
    X = np.column_stack([np.ones(n), np.log(prices), np.log(promo_spend)])
    y = np.log(quantities)
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    y_hat = X @ beta
    residuals = y - y_hat
    dof = n - X.shape[1]
    mse = np.sum(residuals ** 2) / dof
    se_beta = np.sqrt(np.diag(mse * np.linalg.inv(X.T @ X)))
    t_stats = beta / se_beta
    p_vals = [float(2 * (1 - stats.t.cdf(abs(t), df=dof))) for t in t_stats]
    r_sq = 1.0 - (np.sum(residuals ** 2) / np.sum((y - np.mean(y)) ** 2))
    return {
        "intercept": round(float(beta[0]), 4),
        "price_elasticity_ped": round(float(beta[1]), 4),
        "promo_elasticity": round(float(beta[2]), 4),
        "p_values": [round(p, 6) for p in p_vals],
        "r_squared": round(float(r_sq), 4),
    }

def optimal_monopoly_price(marginal_cost: float, ped: float) -> float:
    """Applies ECON 1P91 Lerner Index / MR=MC rule: P* = MC / (1 + 1/PED) for |PED| > 1."""
    if ped >= -1.0:
        raise ValueError("Optimal finite markup requires elastic demand (PED < -1.0)")
    return round(marginal_cost / (1.0 + (1.0 / ped)), 2)

def forecast_accuracy_metrics(actual: np.ndarray, forecast: np.ndarray) -> dict:
    """Computes ITIS 1P97 Lecture 6 time-series error metrics: MAD, MSE, and MAPE."""
    err = actual - forecast
    return {
        "MAD": round(float(np.mean(np.abs(err))), 2),
        "MSE": round(float(np.mean(err ** 2)), 2),
        "MAPE_pct": round(float(np.mean(np.abs(err / actual)) * 100.0), 2),
    }

def plot_analysis():
    rng = np.random.default_rng(42)
    prices = np.linspace(18.0, 42.0, 30)
    promo = rng.uniform(500.0, 2200.0, size=30)
    quantities = 4200 * (prices ** -1.45) * (promo ** 0.28) * rng.normal(1.0, 0.025, size=30)
    model = multiple_regression_demand(prices, promo, quantities)
    p_star = optimal_monopoly_price(marginal_cost=11.50, ped=model["price_elasticity_ped"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    ax1.scatter(prices, quantities, color="#0f172a", alpha=0.8, label="Observed Weekly Units")
    mean_promo = np.mean(promo)
    fitted = np.exp(model["intercept"]) * (prices ** model["price_elasticity_ped"]) * (mean_promo ** model["promo_elasticity"])
    ax1.plot(prices, fitted, color="#10b981", linewidth=2.2, label=f"OLS Fit (PED={model['price_elasticity_ped']}, R²={model['r_squared']})")
    ax1.axvline(p_star, color="#ef4444", linestyle="--", label=f"MR=MC Optimal Price (${p_star})")
    ax1.set_title("NorthStar Retail Corp. — Multi-Factor Demand Curve")
    ax1.set_xlabel("Unit Price ($ CAD)")
    ax1.set_ylabel("Weekly Demand (Units)")
    ax1.legend()

    profit = (prices - 11.50) * fitted
    ax2.plot(prices, profit, color="#38bdf8", linewidth=2.2)
    ax2.axvline(p_star, color="#ef4444", linestyle="--", label=f"Max Contribution @ ${p_star}")
    ax2.set_title("Weekly Contribution Margin Curve ($)")
    ax2.set_xlabel("Unit Price ($ CAD)")
    ax2.set_ylabel("Contribution Margin ($ CAD)")
    ax2.legend()

    plt.tight_layout()
    plt.savefig("elasticity_curve.png", dpi=150)
    return {**model, "optimal_price_mr_mc": p_star}

if __name__ == "__main__":
    print(plot_analysis())
