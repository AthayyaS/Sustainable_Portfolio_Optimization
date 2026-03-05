"""
optimizer.py
============
Portfolio optimisation engine for the ESG S&P 500 project.

THREE strategies:
  1. MAXIMIZE RETURN  — highest expected YTD return
  2. MINIMIZE RISK    — lowest portfolio volatility (GMV)
  3. MAXIMIZE SHARPE  — best risk-adjusted return (tangency portfolio)

METHOD: Monte Carlo Simulation (50,000 portfolios)
  Directly replicates the original notebook. At 430 assets, Monte Carlo
  is more tractable than gradient-based methods which are slow to converge
  on high-dimensional problems without a full covariance matrix.

  We improve on the notebook by:
  - Using Dirichlet draws (uniform over simplex) rather than normalised uniform
  - Fixed seed for reproducibility
  - Proper Sharpe with rf rate noted (rf=0 used for YTD consistency w/ notebook)

Portfolio variance (diagonal cov, zero correlation assumption):
  σ²_p = Σᵢ (wᵢ × σᵢ)²

Efficient frontier: traced via parametric approach on MC cloud
  rather than repeated scipy.optimize (too slow at n=430).

Author: Athayya Sharfina Farahiyah & Peter
NYU Financial Engineering — Sustainable Investment Project
"""

import numpy as np
import warnings
warnings.filterwarnings("ignore")

# Risk-free rate: 0 for YTD sub-annual data consistency with notebook
# (original notebook used rf=0; at YTD level, rf adjustment is small)
RISK_FREE_RATE = 0.0


def portfolio_return(weights, returns):
    return float(np.dot(weights, returns))


def portfolio_volatility(weights, volatility):
    """Diagonal covariance: σ_p = sqrt(Σ (w_i σ_i)²)"""
    return float(np.sqrt(np.sum((weights * volatility) ** 2)))


def portfolio_sharpe(weights, returns, volatility, rf=RISK_FREE_RATE):
    r = portfolio_return(weights, returns)
    v = portfolio_volatility(weights, volatility)
    return (r - rf) / v if v > 0 else 0.0


def monte_carlo_simulation(returns, volatility, n_portfolios=50_000,
                            rf=RISK_FREE_RATE, seed=42):
    """
    Sample n_portfolios random weight vectors uniformly over the simplex.

    Uses Dirichlet(1,...,1) which is the uniform distribution over the
    probability simplex — every feasible (long-only, fully invested)
    portfolio is equally likely to be drawn.

    Returns best portfolio by each criterion plus the full cloud.
    """
    rng = np.random.default_rng(seed)
    n   = len(returns)

    # Dirichlet sample: uniform over simplex (better than normalised uniform)
    weights = rng.dirichlet(np.ones(n), size=n_portfolios)

    # Vectorised metrics — fast with numpy
    port_returns = weights @ returns                                     # (N,)
    port_vols    = np.sqrt(np.sum((weights * volatility) ** 2, axis=1)) # (N,)
    port_sharpes = np.where(port_vols > 0,
                            (port_returns - rf) / port_vols, -np.inf)   # (N,)

    max_ret_idx    = np.argmax(port_returns)
    min_vol_idx    = np.argmin(port_vols)
    max_sharpe_idx = np.argmax(port_sharpes)

    def _pack(idx, label):
        return {
            "label":      label,
            "weights":    weights[idx],
            "return":     float(port_returns[idx]),
            "volatility": float(port_vols[idx]),
            "sharpe":     float(port_sharpes[idx]),
            "method":     "Monte Carlo",
        }

    return {
        "max_return":   _pack(max_ret_idx,    "Max Return (MC)"),
        "min_risk":     _pack(min_vol_idx,    "Min Risk (MC)"),
        "max_sharpe":   _pack(max_sharpe_idx, "Max Sharpe (MC)"),
        "cloud": {
            "returns":    port_returns,
            "volatility": port_vols,
            "sharpes":    port_sharpes,
        },
        "n_portfolios": n_portfolios,
    }


def equal_weight_portfolio(returns, volatility, rf=RISK_FREE_RATE):
    """1/N naive diversification baseline."""
    n = len(returns)
    w = np.ones(n) / n
    r = portfolio_return(w, returns)
    v = portfolio_volatility(w, volatility)
    return {
        "label":      "Equal Weight (1/N)",
        "weights":    w,
        "return":     r,
        "volatility": v,
        "sharpe":     (r - rf) / v if v > 0 else 0.0,
        "method":     "Naive",
    }


def sp500_benchmark(rf=RISK_FREE_RATE):
    """
    S&P 500 index as benchmark.
    YTD return through approx date of Bloomberg extract (Sept 2023 ~ 18.5%).
    Volatility is annualised, used as reference scale.
    """
    ret = 0.1850   # S&P 500 YTD ~Sept 2023
    vol = 0.1249   # annualised vol reference
    return {
        "label":      "S&P 500 Index",
        "return":     ret,
        "volatility": vol,
        "sharpe":     (ret - rf) / vol,
        "method":     "Benchmark",
        "weights":    None,
    }


def build_efficient_frontier_from_cloud(mc_cloud, n_points=60):
    """
    Trace the efficient frontier from the Monte Carlo cloud.

    For each volatility bucket, find the maximum return portfolio.
    This is fast (no optimization needed) and produces a good frontier
    approximation from the 50,000 simulated portfolios.
    """
    vols = mc_cloud["volatility"]
    rets = mc_cloud["returns"]

    vol_min, vol_max = vols.min(), vols.max()
    buckets = np.linspace(vol_min, vol_max * 0.98, n_points + 1)

    frontier_vols, frontier_rets = [], []
    for i in range(len(buckets) - 1):
        mask = (vols >= buckets[i]) & (vols < buckets[i+1])
        if mask.sum() > 0:
            best_idx = np.argmax(rets[mask])
            all_idxs = np.where(mask)[0]
            frontier_vols.append(vols[all_idxs[best_idx]])
            frontier_rets.append(rets[all_idxs[best_idx]])

    # Sort by vol for clean curve
    order = np.argsort(frontier_vols)
    return {
        "volatility": np.array(frontier_vols)[order],
        "returns":    np.array(frontier_rets)[order],
    }


def run_all_optimizations(returns, volatility, rf=RISK_FREE_RATE,
                           n_mc=50_000):
    """
    Run complete optimisation suite.
    Main entry point called by main.py.
    """
    print(f"   Running Monte Carlo ({n_mc:,} portfolios, {len(returns)} assets)...")
    mc    = monte_carlo_simulation(returns, volatility, n_mc, rf)

    eq    = equal_weight_portfolio(returns, volatility, rf)
    sp500 = sp500_benchmark(rf)

    # Use MC best portfolios as the primary results
    # (analytical methods are impractical at n=430 without full cov matrix)
    return {
        "monte_carlo":    mc,
        "equal_weight":   eq,
        "sp500":          sp500,
        "max_return":     mc["max_return"],
        "min_risk":       mc["min_risk"],
        "max_sharpe":     mc["max_sharpe"],
        "rf":             rf,
    }