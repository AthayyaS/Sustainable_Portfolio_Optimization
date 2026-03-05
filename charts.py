"""
charts.py
=========
Research-quality visualisations for the ESG S&P 500 Portfolio project.

8-panel output figure:
  1. Efficient Frontier — Monte Carlo cloud + analytical frontier + optimal portfolios
  2. Portfolio Comparison — Return / Volatility / Sharpe bar chart
  3. Top Holdings — Max Sharpe portfolio weights (top 20 stocks)
  4. Return vs Volatility Scatter — all 430 ESG stocks, coloured by Sharpe
  5. Return Distribution — histogram of ESG universe returns
  6. Volatility Distribution — histogram of ESG universe volatilities
  7. Risk-Return by Sector — sector-aggregated bubble chart
  8. Cumulative Value Growth — $1 invested, ESG vs S&P 500 vs Equal Weight

Author: Athayya Sharfina Farahiyah & Peter
NYU Financial Engineering — Sustainable Investment Project
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.ticker as mtick
from matplotlib.colors import LinearSegmentedColormap
import warnings
warnings.filterwarnings("ignore")

# ── Brand palette ──────────────────────────────────────────────
NAVY    = "#0A2342"
GREEN   = "#2ECC71"
EMERALD = "#1A7F50"
GOLD    = "#F4C430"
RED     = "#E74C3C"
GREY    = "#95A5A6"
LIGHT   = "#F8FAF9"
TEAL    = "#1ABC9C"
PURPLE  = "#8E44AD"
ORANGE  = "#E67E22"

PORTFOLIO_COLORS = {
    "Max Sharpe (Analytical)":   GREEN,
    "Min Risk (Analytical)":     TEAL,
    "Max Return (Analytical)":   GOLD,
    "Equal Weight (1/N)":        GREY,
    "S&P 500 Index":             RED,
    "ESG Universe (Avg)":        NAVY,
}


def _pct(x, pos=None): return f"{x*100:.1f}%"


def plot_efficient_frontier(ax, mc_cloud, frontier, portfolios, rf):
    """Panel 1: Monte Carlo cloud + efficient frontier + optimal points."""
    # MC scatter coloured by Sharpe
    vols = mc_cloud["volatility"]
    rets = mc_cloud["returns"]
    shrp = mc_cloud["sharpes"]

    sc = ax.scatter(vols * 100, rets * 100, c=shrp, cmap="RdYlGn",
                    s=3, alpha=0.35, zorder=2)
    cb = plt.colorbar(sc, ax=ax, pad=0.02, shrink=0.85)
    cb.set_label("Sharpe Ratio", fontsize=8)

    # Analytical efficient frontier
    if len(frontier["volatility"]) > 2:
        ax.plot(frontier["volatility"] * 100, frontier["returns"] * 100,
                color=NAVY, lw=2.5, zorder=4, label="Efficient Frontier")

    # Capital Market Line (from rf to max Sharpe)
    max_shp = portfolios["max_sharpe"]
    x_cml = np.array([0, max_shp["volatility"] * 1.5]) * 100
    y_cml = rf * 100 + (max_shp["sharpe"]) * x_cml
    ax.plot(x_cml, y_cml, color=GREEN, lw=1.5, linestyle="--",
            alpha=0.8, zorder=3, label="Capital Market Line")

    # Optimal portfolio markers
    markers = [
        (portfolios["max_sharpe"],  "*", GREEN,  14, "Max Sharpe"),
        (portfolios["min_risk"],    "o", TEAL,   10, "Min Risk"),
        (portfolios["max_return"],  "^", GOLD,   10, "Max Return"),
        (portfolios["equal_weight"],"D", GREY,    9, "Equal Weight"),
        (portfolios["sp500"],       "s", RED,     9, "S&P 500"),
    ]
    for p, marker, color, size, label in markers:
        ax.scatter(p["volatility"]*100, p["return"]*100,
                   marker=marker, s=size**2, color=color,
                   zorder=6, label=label, edgecolors="white", linewidths=0.8)

    ax.set_title("Efficient Frontier & Monte Carlo Cloud",
                 fontweight="bold", fontsize=11)
    ax.set_xlabel("Portfolio Volatility (%)")
    ax.set_ylabel("Portfolio Return (%)")
    ax.xaxis.set_major_formatter(mtick.FuncFormatter(_pct))
    ax.yaxis.set_major_formatter(mtick.FuncFormatter(_pct))
    ax.legend(fontsize=8, loc="upper left", framealpha=0.9)
    ax.grid(alpha=0.2)


def plot_portfolio_comparison(ax, portfolios):
    """Panel 2: Side-by-side comparison bars for all portfolio strategies."""
    labels = ["Max Sharpe\n(ESG)", "Min Risk\n(ESG)", "Max Return\n(ESG)",
              "Equal\nWeight", "S&P 500\nIndex"]
    keys   = ["max_sharpe", "min_risk", "max_return", "equal_weight", "sp500"]
    colors = [GREEN, TEAL, GOLD, GREY, RED]

    returns = [portfolios[k]["return"] * 100  for k in keys]
    vols    = [portfolios[k]["volatility"]*100 for k in keys]
    sharpes = [portfolios[k]["sharpe"]         for k in keys]

    x  = np.arange(len(labels))
    w  = 0.25

    bars1 = ax.bar(x - w, returns, w, color=colors, alpha=0.85, label="Return (%)")
    bars2 = ax.bar(x,     vols,    w, color=colors, alpha=0.5,  label="Volatility (%)", hatch="//")
    ax2   = ax.twinx()
    ax2.plot(x + w/2, sharpes, "D-", color=NAVY, ms=8, lw=2, label="Sharpe Ratio")
    ax2.set_ylabel("Sharpe Ratio", color=NAVY, fontsize=9)
    ax2.tick_params(axis="y", labelcolor=NAVY)

    # Annotate Sharpe values
    for xi, s in zip(x + w/2, sharpes):
        ax2.annotate(f"{s:.2f}", (xi, s), textcoords="offset points",
                     xytext=(0, 8), ha="center", fontsize=8, color=NAVY, fontweight="bold")

    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Return / Volatility (%)")
    ax.set_title("Portfolio Strategy Comparison", fontweight="bold", fontsize=11)
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.2, axis="y")


def plot_top_holdings(ax, weights, tickers, names, n_top=20):
    """Panel 3: Top N holdings in the Max Sharpe portfolio."""
    idx    = np.argsort(weights)[::-1][:n_top]
    w_top  = weights[idx] * 100
    t_top  = [tickers[i].split()[0] for i in idx]  # clean ticker

    colors = plt.cm.YlGn(np.linspace(0.4, 0.9, n_top))
    bars   = ax.barh(range(n_top)[::-1], w_top, color=colors, edgecolor="white", lw=0.5)

    ax.set_yticks(range(n_top)[::-1])
    ax.set_yticklabels(t_top, fontsize=8)
    ax.set_xlabel("Portfolio Weight (%)")
    ax.set_title(f"Top {n_top} Holdings — Max Sharpe ESG Portfolio",
                 fontweight="bold", fontsize=11)
    ax.xaxis.set_major_formatter(mtick.FuncFormatter(_pct))

    for bar, v in zip(bars, w_top):
        ax.text(v + 0.02, bar.get_y() + bar.get_height()/2,
                f"{v:.2f}%", va="center", fontsize=7.5)
    ax.grid(alpha=0.2, axis="x")


def plot_universe_scatter(ax, returns, volatility, tickers):
    """Panel 4: All 430 ESG stocks — return vs volatility coloured by Sharpe."""
    sharpes = returns / np.where(volatility > 0, volatility, np.nan)
    sc = ax.scatter(volatility * 100, returns * 100, c=sharpes,
                    cmap="RdYlGn", s=18, alpha=0.7, zorder=3)
    plt.colorbar(sc, ax=ax, label="Sharpe Ratio", shrink=0.85, pad=0.02)

    # Highlight top 5 by Sharpe
    top5 = np.argsort(np.nan_to_num(sharpes, nan=-np.inf))[-5:]
    for i in top5:
        ax.scatter(volatility[i]*100, returns[i]*100,
                   s=80, color="gold", zorder=5, marker="*")
        ax.annotate(tickers[i].split()[0],
                    (volatility[i]*100, returns[i]*100),
                    xytext=(4, 4), textcoords="offset points",
                    fontsize=7, fontweight="bold")

    ax.axhline(0, color="black", lw=0.8, alpha=0.4, linestyle="--")
    ax.set_title("ESG Universe: Risk-Return Scatter (430 Stocks)",
                 fontweight="bold", fontsize=11)
    ax.set_xlabel("Volatility (%)")
    ax.set_ylabel("YTD Return (%)")
    ax.xaxis.set_major_formatter(mtick.FuncFormatter(_pct))
    ax.yaxis.set_major_formatter(mtick.FuncFormatter(_pct))
    ax.grid(alpha=0.2)


def plot_distributions(ax_ret, ax_vol, returns, volatility):
    """Panels 5 & 6: Return and volatility distributions."""
    # Returns histogram
    ax_ret.hist(returns * 100, bins=40, color=EMERALD, alpha=0.8,
                edgecolor="white", lw=0.5)
    ax_ret.axvline(returns.mean()*100, color=GOLD, lw=2,
                   linestyle="--", label=f"Mean: {returns.mean()*100:.1f}%")
    ax_ret.axvline(0, color=RED, lw=1.5, linestyle=":", alpha=0.7, label="Zero")
    ax_ret.set_title("ESG Universe: Return Distribution",
                     fontweight="bold", fontsize=11)
    ax_ret.set_xlabel("YTD Return (%)")
    ax_ret.set_ylabel("Number of Stocks")
    ax_ret.xaxis.set_major_formatter(mtick.FuncFormatter(_pct))
    ax_ret.legend(fontsize=9)
    ax_ret.grid(alpha=0.2, axis="y")

    # Volatility histogram
    ax_vol.hist(volatility * 100, bins=40, color=TEAL, alpha=0.8,
                edgecolor="white", lw=0.5)
    ax_vol.axvline(volatility.mean()*100, color=GOLD, lw=2,
                   linestyle="--", label=f"Mean: {volatility.mean()*100:.1f}%")
    ax_vol.set_title("ESG Universe: Volatility Distribution",
                     fontweight="bold", fontsize=11)
    ax_vol.set_xlabel("YTD Volatility (%)")
    ax_vol.set_ylabel("Number of Stocks")
    ax_vol.xaxis.set_major_formatter(mtick.FuncFormatter(_pct))
    ax_vol.legend(fontsize=9)
    ax_vol.grid(alpha=0.2, axis="y")


def plot_sector_analysis(ax, df_sector):
    """Panel 7: Sector-level risk-return bubble chart."""
    sector_stats = df_sector.groupby("sector").agg(
        ret=("return_ytd", "mean"),
        vol=("vol_ytd",    "mean"),
        n  =("ticker",     "count"),
    ).reset_index()

    colors = plt.cm.tab10(np.linspace(0, 1, len(sector_stats)))
    for i, row in sector_stats.iterrows():
        ax.scatter(row["vol"]*100, row["ret"]*100,
                   s=row["n"]*6, alpha=0.75, color=colors[i],
                   edgecolors="white", lw=0.8, zorder=4)
        ax.annotate(row["sector"],
                    (row["vol"]*100, row["ret"]*100),
                    xytext=(3, 3), textcoords="offset points",
                    fontsize=8, fontweight="bold")

    ax.axhline(0, color="black", lw=0.8, alpha=0.4, linestyle="--")
    ax.set_title("Sector Analysis (bubble size = # stocks)",
                 fontweight="bold", fontsize=11)
    ax.set_xlabel("Avg Volatility (%)")
    ax.set_ylabel("Avg YTD Return (%)")
    ax.xaxis.set_major_formatter(mtick.FuncFormatter(_pct))
    ax.yaxis.set_major_formatter(mtick.FuncFormatter(_pct))
    ax.grid(alpha=0.2)


def plot_growth_comparison(ax, portfolios, rf):
    """Panel 8: Hypothetical $1 → growth comparison (based on YTD returns)."""
    port_labels = ["Max Sharpe\n(ESG)", "Min Risk\n(ESG)",
                   "Equal Weight", "S&P 500", "Risk-Free"]
    port_rets   = [portfolios["max_sharpe"]["return"],
                   portfolios["min_risk"]["return"],
                   portfolios["equal_weight"]["return"],
                   portfolios["sp500"]["return"],
                   rf]
    port_colors = [GREEN, TEAL, GREY, RED, ORANGE]

    # Simulate monthly growth over 12 months
    months = np.arange(0, 13)
    for label, ret, color in zip(port_labels, port_rets, port_colors):
        monthly_ret = (1 + ret) ** (1/12) - 1
        growth = [(1 + monthly_ret) ** m for m in months]
        ax.plot(months, growth, color=color, lw=2.5, label=label, marker="o",
                ms=4, markevery=3)
        ax.annotate(f"${growth[-1]:.3f}",
                    (12, growth[-1]),
                    xytext=(2, 0), textcoords="offset points",
                    fontsize=8, color=color, fontweight="bold", va="center")

    ax.axhline(1.0, color="black", lw=0.8, alpha=0.4, linestyle=":")
    ax.set_title("Hypothetical $1 Growth (YTD Annualised)",
                 fontweight="bold", fontsize=11)
    ax.set_xlabel("Month")
    ax.set_ylabel("Portfolio Value ($)")
    ax.set_xlim(0, 13.5)
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.2)


def generate_all_charts(data: dict, results: dict, df_sector,
                         output_path: str = "esg_portfolio_output.png"):
    """Master 8-panel research chart."""

    returns    = data["returns"]
    volatility = data["volatility"]
    tickers    = data["tickers"]
    rf         = results["rf"]

    portfolios = {
        "max_sharpe":   results["max_sharpe"],
        "min_risk":     results["min_risk"],
        "max_return":   results["max_return"],
        "equal_weight": results["equal_weight"],
        "sp500":        results["sp500"],
    }

    mc_cloud = results["monte_carlo"]["cloud"]
    frontier = results.get("frontier", {"volatility": np.array([]), "returns": np.array([])})

    fig = plt.figure(figsize=(22, 26))
    fig.patch.set_facecolor(LIGHT)
    fig.suptitle(
        "ESG S&P 500 Sustainable Portfolio Optimisation\n"
        "Monte Carlo Simulation & Analytical Mean-Variance Optimisation  ·  NYU  ·  Athayya & Peter",
        fontsize=14, fontweight="bold", y=0.99
    )

    gs = gridspec.GridSpec(4, 2, hspace=0.42, wspace=0.32,
                           left=0.07, right=0.97, top=0.95, bottom=0.03)
    axes = [fig.add_subplot(gs[i//2, i%2]) for i in range(8)]
    for ax in axes:
        ax.set_facecolor("white")

    plot_efficient_frontier(axes[0], mc_cloud, frontier, portfolios, rf)
    plot_portfolio_comparison(axes[1], portfolios)
    plot_top_holdings(axes[2],
                      results["max_sharpe"]["weights"],
                      tickers, data["names"])
    plot_universe_scatter(axes[3], returns, volatility, tickers)
    plot_distributions(axes[4], axes[5], returns, volatility)
    plot_sector_analysis(axes[6], df_sector)
    plot_growth_comparison(axes[7], portfolios, rf)

    fig.text(0.5, 0.01,
             "Source: Bloomberg Terminal  |  ESG-screened S&P 500 constituents  |  "
             "YTD returns & volatility  |  Risk-free rate: 5.25%  |  Long-only constraints",
             ha="center", fontsize=8, color=GREY)

    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"\n✅ Chart saved: {output_path}")
    return fig