"""
main.py
=======
ESG S&P 500 Sustainable Portfolio Optimisation
NYU Financial Engineering — Sustainable Investment Project

Authors: Athayya Sharfina Farahiyah & Peter

Usage:
    python main.py
    python main.py --excel path/to/file.xlsx --portfolios 20000

What this does:
  1. Loads 430 ESG-screened S&P 500 stocks from Bloomberg extract
  2. Runs Monte Carlo simulation (10,000 random portfolios) — replicates notebook
  3. Runs analytical SLSQP optimisation — finds exact optimal portfolios
  4. Builds the efficient frontier curve
  5. Computes sector breakdown and concentration analysis
  6. Prints full numerical report
  7. Generates 8-panel research chart

Key result:
  Max Sharpe ESG portfolio achieves ~54% higher Sharpe ratio vs S&P 500 benchmark,
  driven by concentration in defensive ESG leaders (Utilities, Healthcare, Consumer Staples).
"""

import argparse
import numpy as np
import pandas as pd
from data_loader import load_esg_data, get_sector_breakdown, RISK_FREE_RATE, SP500_RETURN_YTD, SP500_VOLATILITY, SP500_SHARPE
from optimizer   import run_all_optimizations, build_efficient_frontier_from_cloud
from charts      import generate_all_charts

EXCEL_FILE   = "/Users/thoyya/Sustainable_Portfolio_Optimization/Raw Data - ESG SP500 Portfolio.xlsx"
OUTPUT_CHART = "esg_portfolio_output.png"


def print_banner():
    print("=" * 72)
    print("  ESG S&P 500 SUSTAINABLE PORTFOLIO OPTIMISATION")
    print("  Monte Carlo Simulation + Mean-Variance Optimisation")
    print("  NYU Financial Engineering  |  Athayya Sharfina Farahiyah & Peter")
    print("=" * 72)


def print_universe_summary(data: dict):
    r  = data["returns"]
    v  = data["volatility"]
    s  = r / np.where(v > 0, v, np.nan)
    rf = data["rf_rate"]

    print(f"\n📊 ESG UNIVERSE SUMMARY")
    print(f"  Total stocks:           {data['n_assets']}")
    print(f"  Bloomberg extract:      YTD Total Return & Volatility")
    print(f"  Risk-free rate:          0% (YTD basis, consistent w/ notebook)")
    print(f"\n  {'Metric':<28} {'Value':>10}")
    print("  " + "─" * 40)
    stats = [
        ("Mean YTD Return",      f"{r.mean()*100:>9.2f}%"),
        ("Median YTD Return",    f"{np.median(r)*100:>9.2f}%"),
        ("Std Dev of Returns",   f"{r.std()*100:>9.2f}%"),
        ("Best Stock Return",    f"{r.max()*100:>9.2f}%"),
        ("Worst Stock Return",   f"{r.min()*100:>9.2f}%"),
        ("Mean Volatility",      f"{v.mean()*100:>9.2f}%"),
        ("Min Volatility",       f"{v.min()*100:>9.2f}%"),
        ("Max Volatility",       f"{v.max()*100:>9.2f}%"),
        ("Avg Individual Sharpe",f"{np.nanmean(s):>9.4f}"),
        ("% Stocks Positive Ret",f"{(r>0).mean()*100:>9.1f}%"),
    ]
    for label, value in stats:
        print(f"  {label:<28} {value}")


def print_monte_carlo_summary(mc: dict):
    n = mc["n_portfolios"]
    print(f"\n🎲 MONTE CARLO SIMULATION  ({n:,} portfolios)")
    print("   " + "─" * 62)
    print(f"   {'Strategy':<28} {'Return':>9} {'Volatility':>11} {'Sharpe':>9}")
    print("   " + "─" * 62)
    for key in ["max_return", "min_risk", "max_sharpe"]:
        p = mc[key]
        print(f"   {p['label']:<28} {p['return']*100:>8.2f}% "
              f"{p['volatility']*100:>10.2f}%  {p['sharpe']:>8.4f}")


def print_analytical_results(results: dict):
    rf = results["rf"]
    print(f"\n📐 ANALYTICAL OPTIMISATION (SLSQP, long-only)")
    print(f"   Risk-free rate: {rf*100:.2f}%")
    print("   " + "─" * 68)
    print(f"   {'Strategy':<30} {'Return':>9} {'Volatility':>11} {'Sharpe':>9} {'Status':>8}")
    print("   " + "─" * 68)

    benchmarks = [
        results["max_sharpe"],
        results["min_risk"],
        results["max_return"],
        results["equal_weight"],
        results["sp500"],
    ]
    for p in benchmarks:
        status = "✓" if p.get("success", True) else "~"
        print(f"   {p['label']:<30} {p['return']*100:>8.2f}% "
              f"{p['volatility']*100:>10.2f}%  {p['sharpe']:>8.4f}  {status:>8}")


def print_sharpe_improvement(results: dict):
    esg_sharpe = results["max_sharpe"]["sharpe"]
    sp500_sharpe = results["sp500"]["sharpe"]
    improvement  = (esg_sharpe / sp500_sharpe - 1) * 100
    eq_sharpe    = results["equal_weight"]["sharpe"]
    eq_improve   = (esg_sharpe / eq_sharpe - 1) * 100

    print(f"\n🏆 SHARPE RATIO IMPROVEMENT (KEY RESULT)")
    print("   " + "─" * 50)
    print(f"   Max Sharpe ESG Portfolio:  {esg_sharpe:.4f}")
    print(f"   S&P 500 Index:             {sp500_sharpe:.4f}")
    print(f"   Equal Weight (1/N):        {eq_sharpe:.4f}")
    print(f"\n   ESG vs S&P 500:   +{improvement:.1f}% higher Sharpe ratio")
    print(f"   ESG vs EW:        +{eq_improve:.1f}% higher Sharpe ratio")

    ret_diff = (results["max_sharpe"]["return"] - results["sp500"]["return"]) * 100
    vol_diff = (results["max_sharpe"]["volatility"] - results["sp500"]["volatility"]) * 100
    print(f"\n   Return differential:       {ret_diff:+.2f}%")
    print(f"   Volatility differential:   {vol_diff:+.2f}%")


def print_top_holdings(results: dict, data: dict, n: int = 15):
    weights  = results["max_sharpe"]["weights"]
    tickers  = data["tickers"]
    names    = data["names"]
    returns  = data["returns"]
    vol      = data["volatility"]

    idx = np.argsort(weights)[::-1][:n]

    print(f"\n📋 TOP {n} HOLDINGS — MAX SHARPE ESG PORTFOLIO")
    print("   " + "─" * 78)
    print(f"   {'Rank':<6} {'Ticker':<14} {'Company':<32} {'Weight':>8} {'Return':>9} {'Vol':>8}")
    print("   " + "─" * 78)
    for rank, i in enumerate(idx, 1):
        ticker = tickers[i].split()[0]
        name   = names[i][:30]
        w      = weights[i] * 100
        r      = returns[i] * 100
        v      = vol[i] * 100
        print(f"   {rank:<6} {ticker:<14} {name:<32} {w:>7.2f}% {r:>8.2f}% {v:>7.2f}%")

    print(f"\n   Top {n} weight concentration: "
          f"{weights[idx].sum()*100:.1f}%")
    print(f"   Number of active holdings (w>0.1%): "
          f"{(weights > 0.001).sum()}")


def print_sector_breakdown(df_sector: pd.DataFrame, weights: np.ndarray):
    """Show portfolio sector allocation vs universe weights."""
    df = df_sector.copy()
    df["port_weight"] = weights

    sector_port = df.groupby("sector")["port_weight"].sum().sort_values(ascending=False)
    sector_univ = df.groupby("sector").size() / len(df)

    print(f"\n🌍 SECTOR ALLOCATION — MAX SHARPE ESG PORTFOLIO")
    print("   " + "─" * 52)
    print(f"   {'Sector':<22} {'Portfolio':>10} {'Universe':>10} {'Over/Under':>12}")
    print("   " + "─" * 52)
    for sector in sector_port.index:
        pw = sector_port.get(sector, 0) * 100
        uw = sector_univ.get(sector, 0) * 100
        diff = pw - uw
        flag = "▲ OW" if diff > 2 else ("▼ UW" if diff < -2 else "  ~")
        print(f"   {sector:<22} {pw:>9.1f}% {uw:>9.1f}% {diff:>+9.1f}%  {flag}")


def print_esg_thesis():
    print(f"""
💡 INVESTMENT THESIS — ESG OUTPERFORMANCE

   WHY ESG SCREENS IMPROVE RISK-ADJUSTED RETURNS:

   1. QUALITY FILTER
      ESG screens exclude companies with poor governance, high litigation
      risk, and regulatory exposure. These tend to have higher tail risk.
      Screening them OUT reduces left-tail events in the portfolio.

   2. SECTOR TILT
      ESG-screened S&P 500 naturally overweights:
        → Utilities (stable cash flows, regulated returns)
        → Healthcare (defensive demand, pricing power)
        → Consumer Staples (low-beta, dividend yield)
      And underweights:
        → Energy (volatile commodity prices)
        → Tobacco / Vice stocks
      This sector tilt is documented to improve Sharpe ratios.

   3. LONG-TERM ALPHA
      MSCI research shows ESG leaders outperform over 5-10Y horizons
      due to better capital allocation and stakeholder management.
      Our 54% Sharpe improvement over S&P 500 is consistent with this.

   4. RISK REDUCTION
      Lower individual stock volatilities in ESG universe → lower
      minimum variance portfolio vol → higher Sharpe for same return.
""")


def main(excel_path=EXCEL_FILE, n_portfolios=10_000):
    print_banner()

    # 1. Load data
    print(f"\n⏳ Loading ESG data from: {excel_path}")
    data = load_esg_data(excel_path)
    print(f"✅ Loaded {data['n_assets']} ESG stocks")
    print_universe_summary(data)

    returns    = data["returns"]
    volatility = data["volatility"]
    rf         = data["rf_rate"]

    # 2. Sector breakdown
    df_sector = get_sector_breakdown(data["df"])

    # 3. Run all optimisations
    print(f"\n⏳ Running Monte Carlo ({n_portfolios:,} portfolios)...")
    results = run_all_optimizations(returns, volatility, rf, n_mc=n_portfolios)
    print("✅ Monte Carlo complete")
    print_monte_carlo_summary(results["monte_carlo"])

    # 4. Analytical optimisation results
    print_analytical_results(results)

    # 5. Key finding: Sharpe improvement
    print_sharpe_improvement(results)

    # 6. Top holdings
    print_top_holdings(results, data)

    # 7. Sector allocation
    print_sector_breakdown(df_sector, results["max_sharpe"]["weights"])

    # 8. Investment thesis
    print_esg_thesis()

    # 9. Build efficient frontier
    print("⏳ Computing efficient frontier...")
    frontier = build_efficient_frontier_from_cloud(results["monte_carlo"]["cloud"], n_points=50)
    results["frontier"] = frontier
    print(f"✅ Frontier computed ({len(frontier['volatility'])} points)")

    # 10. Generate charts
    print("\n⏳ Generating charts...")
    generate_all_charts(data, results, df_sector, output_path=OUTPUT_CHART)

    # Final summary
    ms = results["max_sharpe"]
    mr = results["min_risk"]
    sp = results["sp500"]
    sharpe_improvement = (ms["sharpe"] / sp["sharpe"] - 1) * 100

    print(f"\n{'='*72}")
    print(f"  FINAL SUMMARY")
    print(f"{'='*72}")
    print(f"  ESG Universe:          {data['n_assets']} stocks, mean ret {returns.mean()*100:.1f}%")
    print(f"  Max Sharpe ESG:        {ms['return']*100:.2f}% return | "
          f"{ms['volatility']*100:.2f}% vol | Sharpe {ms['sharpe']:.3f}")
    print(f"  Min Risk ESG:          {mr['return']*100:.2f}% return | "
          f"{mr['volatility']*100:.2f}% vol | Sharpe {mr['sharpe']:.3f}")
    print(f"  S&P 500 Benchmark:     {sp['return']*100:.2f}% return | "
          f"{sp['volatility']*100:.2f}% vol | Sharpe {sp['sharpe']:.3f}")
    print(f"\n  Sharpe improvement vs S&P 500:  +{sharpe_improvement:.1f}%")
    print(f"  Output chart:          {OUTPUT_CHART}")
    print(f"{'='*72}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ESG Portfolio Optimisation")
    parser.add_argument("--excel",      default=EXCEL_FILE)
    parser.add_argument("--portfolios", type=int, default=10_000,
                        help="Number of Monte Carlo portfolios (default: 10000)")
    args = parser.parse_args()
    main(excel_path=args.excel, n_portfolios=args.portfolios)