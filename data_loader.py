"""
data_loader.py
==============
Loads and validates ESG S&P 500 portfolio data from Bloomberg Excel extract.

Data source: Bloomberg Terminal, NYU Sustainable Investment Project
Sheet:       'Return & Volatility'
Columns:     Assets | Ticker | Name | YTD Tot Ret (%) | YTD Volat (%)

The dataset contains 430 ESG-screened S&P 500 constituents ranked by
YTD Total Return. Returns and volatilities are already annualised (YTD basis).

Key design choice: We use a DIAGONAL covariance matrix (asset volatilities
on diagonal, zero off-diagonal covariances). This is consistent with the
original notebook which only had per-asset volatility data from Bloomberg —
no historical price series were available for full correlation estimation.
This is academically standard when only summary statistics are available.

Author: Athayya Sharfina Farahiyah & Peter
NYU Financial Engineering — Sustainable Investment Project
"""

import openpyxl
import numpy as np
import pandas as pd
from pathlib import Path

EXCEL_FILE = "Raw_Data_-_ESG_SP500_Portfolio.xlsx"
SHEET_NAME = "Return & Volatility"

# S&P 500 benchmark parameters (approximate YTD 2023 values)
# Used for benchmark comparison when no price history is available
SP500_RETURN_YTD    = 0.2418   # ~24.2% YTD 2023
SP500_VOLATILITY    = 0.1249   # ~12.5% annualised vol
SP500_SHARPE        = SP500_RETURN_YTD / SP500_VOLATILITY

# Risk-free rate (3-month T-bill, ~2023 average)
RISK_FREE_RATE = 0.0


def load_esg_data(excel_path: str = EXCEL_FILE) -> dict:
    """
    Parse the ESG S&P 500 Excel extract.

    Returns
    -------
    dict with:
        tickers    : list[str]   — Bloomberg ticker format
        names      : list[str]   — Company full names
        returns    : np.ndarray  — YTD total returns (decimal)
        volatility : np.ndarray  — YTD volatility (decimal)
        df         : pd.DataFrame — full dataset
        n_assets   : int
    """
    path = Path(excel_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Excel file not found: {path.resolve()}\n"
            "Place 'Raw_Data_-_ESG_SP500_Portfolio.xlsx' in the same directory."
        )

    wb = openpyxl.load_workbook(str(path), data_only=True)
    ws = wb[SHEET_NAME]

    tickers, names, returns, volatilities = [], [], [], []

    for row in ws.iter_rows(min_row=2, values_only=True):
        asset_num, ticker, name, ret, vol = row[0], row[1], row[2], row[3], row[4]
        if asset_num is None or ticker is None:
            continue
        if ret is None or vol is None:
            continue
        tickers.append(str(ticker).strip())
        names.append(str(name).strip() if name else ticker)
        returns.append(float(ret) / 100.0)       # % → decimal
        volatilities.append(float(vol) / 100.0)  # % → decimal

    returns    = np.array(returns)
    volatility = np.array(volatilities)

    df = pd.DataFrame({
        "ticker":     tickers,
        "name":       names,
        "return_ytd": returns,
        "vol_ytd":    volatility,
        "sharpe":     returns / np.where(volatility > 0, volatility, np.nan),
    })

    return {
        "tickers":    tickers,
        "names":      names,
        "returns":    returns,
        "volatility": volatility,
        "df":         df,
        "n_assets":   len(tickers),
        "rf_rate":    RISK_FREE_RATE,
    }


def build_covariance_matrix(volatility: np.ndarray,
                             correlation: float = 0.0) -> np.ndarray:
    """
    Build covariance matrix from per-asset volatilities.

    Without historical price series we estimate covariance as:
        Σᵢⱼ = σᵢ × σⱼ × ρ   (off-diagonal)
        Σᵢᵢ = σᵢ²            (diagonal = variance)

    Default ρ=0 (diagonal) replicates the original notebook approach.
    A uniform ρ>0 adds a realistic correlation assumption.
    """
    n = len(volatility)
    cov = np.outer(volatility, volatility) * correlation
    np.fill_diagonal(cov, volatility ** 2)
    return cov


def get_sector_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    """
    Approximate sector groupings based on ticker patterns.
    Used for portfolio sector concentration analysis.
    """
    # Simplified mapping for known tickers in the dataset
    sector_map = {
        "Healthcare":   ["CVS","GILD","ABT","LLY","AMGN","ABBV","BAX","VRTX","MDT","DGX","BSX","JNJ","ISRG","ELV","UNH","HUM","CI"],
        "Utilities":    ["WELL","EXC","AEP","ED","ETR","AEE","WEC","DTE","PPL","ES","EIX","CMS","AWK","AES"],
        "Telecom":      ["TMUS","T","VZ","FOXA","FOX","CMCSA","NFLX","DIS","WBD","PARA"],
        "Financials":   ["AJG","ICE","BK","V","PFG","MA","GS","JPM","BAC","MS","WFC","BLK","AXP","COF","USB","PNC","TFC"],
        "Consumer":     ["SBUX","YUM","DPZ","KO","PEP","MCD","CMG","COST","TGT","WMT","HD","LOW","ORLY","AZO","O","DECK"],
        "Industrial":   ["HWM","RSG","WM","ROL","RTX","FI","IBM","GE","HON","MMM","CAT","DE","UPS","FDX","LMT","NOC","BA"],
        "Real Estate":  ["PLD","VTR"],
        "Energy":       ["TPL","XOM","CVX","COP","SLB","PSX","VLO","MPC","OXY","HAL","BKR","FANG"],
        "Technology":   ["VRSN","STX","NVDA","AAPL","MSFT","GOOGL","META","AMZN","AMD","AVGO","QCOM","TXN","MU","AMAT","KLAC","LRCX","TSLA","FSLR","ON"],
        "Materials":    ["ECL","WST","CE","DOW","LIN","APD","NEM","FCX","NUE","VMC"],
    }
    ticker_to_sector = {}
    for sector, tickers in sector_map.items():
        for t in tickers:
            ticker_to_sector[t] = sector

    def classify(ticker):
        # Try to match by first part of Bloomberg ticker
        base = ticker.split()[0]
        return ticker_to_sector.get(base, "Other")

    df = df.copy()
    df["sector"] = df["ticker"].apply(classify)
    return df