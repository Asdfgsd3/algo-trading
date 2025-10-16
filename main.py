#!/usr/bin/env python3
# main.py

import sys
import numpy as np
import pandas as pd
import yfinance as yf
from portfolio_backtest import PortfolioBacktest
import urllib.request
import ssl

# ---------- Data ----------
def get_sp500_tickers() -> list[str]:
    """Gets the list of S&P 500 tickers from Wikipedia."""
    context = ssl._create_unverified_context()
    url = 'https://en.wikipedia.org/wiki/List_of_S%26P_500_companies'
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    with urllib.request.urlopen(req, context=context) as f:
        payload = pd.read_html(f.read())
    first_table = payload[0]
    tickers = first_table['Symbol'].values.tolist()
    # Replace tickers with dots to dashes for yfinance
    tickers = [ticker.replace('.', '-') for ticker in tickers]
    return tickers

def get_data(tickers, start="2018-01-01", end=None, interval="1d") -> pd.DataFrame:
    """
    Downloads OHLCV data for multiple tickers via yfinance.
    """
    df = yf.download(
        tickers,
        start=start,
        end=end,
        interval=interval,
        auto_adjust=False,
        progress=False,
    )
    if df is None or df.empty:
        raise ValueError(f"No data returned for tickers: {tickers}")

    df.columns = pd.MultiIndex.from_tuples([(col[1], col[0]) for col in df.columns])
    df = df.stack(0).reset_index().rename(columns={'level_1': 'Ticker'})
    df = df.set_index('Date')
    return df


# ---------- Indicators ----------
def sma(series, length: int) -> pd.Series:
    """Calculates the Simple Moving Average (SMA)"""
    return series.rolling(length).mean()


# ---------- Signals ----------
def make_signals_momentum_breakout(
    df: pd.DataFrame,
    momentum_lookback=63,
    top_pct=0.2,
    breakout_len=20,
) -> pd.DataFrame:
    """
    Our final "Momentum Breakout" strategy.
    """
    df_sig = df.copy()

    # Momentum ranking
    df_sig['momentum'] = df_sig.groupby('Ticker')['Adj Close'].pct_change(momentum_lookback)
    df_sig['momentum_rank'] = df_sig.groupby(df_sig.index)['momentum'].rank(pct=True)

    all_signals = []
    for ticker in df_sig['Ticker'].unique():
        group = df_sig[df_sig['Ticker'] == ticker].copy()
        close = group['Adj Close']
        high = group['High']

        momentum_ok = group['momentum_rank'] > (1 - top_pct)
        breakout = close > high.rolling(breakout_len).max().shift(1)

        group["long_entry"] = momentum_ok & breakout
        group["long_exit"] = False  # Exit is handled by trailing stop
        all_signals.append(group)
    
    return pd.concat(all_signals)


# ---------- Main ----------
if __name__ == "__main__":
    tickers = get_sp500_tickers()
    # For development, use a smaller list of tickers
    tickers = tickers[:50]

    # Get S&P 500 benchmark
    spy_data = get_data(['SPY'], start="2010-01-01")
    spy_close = spy_data.pivot_table(index='Date', values='Adj Close', columns='Ticker')
    spy_cagr = (spy_close.iloc[-1] / spy_close.iloc[0]) ** (1 / (len(spy_close) / 252)) - 1

    data = get_data(tickers, start="2010-01-01")
    
    signals = make_signals_momentum_breakout(data)
    
    # Pivot the signals dataframe for the backtester
    signals_pivot = signals.pivot_table(index='Date', columns='Ticker', values=['long_entry', 'long_exit'])
    signals_pivot['long_entry'] = signals_pivot['long_entry'].astype(bool)
    signals_pivot['long_exit'] = signals_pivot['long_exit'].astype(bool)
    data_pivot = data.pivot_table(index='Date', columns='Ticker', values=['Open', 'High', 'Low', 'Adj Close', 'Volume'])

    backtest = PortfolioBacktest(data=data_pivot, signals=signals_pivot, capital=100000, max_positions=20, trailing_stop_pct=10)
    portfolio_history = backtest.run()

    # --- METRICS ---
    start_date = portfolio_history['date'].iloc[0]
    end_date = portfolio_history['date'].iloc[-1]
    final_value = portfolio_history['portfolio_value'].iloc[-1]
    cagr = (final_value / 100000) ** (1 / (len(portfolio_history) / 252)) - 1
    
    returns = portfolio_history['portfolio_value'].pct_change()
    sharpe = np.sqrt(252) * returns.mean() / returns.std()
    
    rolling_max = portfolio_history['portfolio_value'].cummax()
    drawdown = (portfolio_history['portfolio_value'] / rolling_max) - 1
    max_drawdown = drawdown.min()

    print("\n--- Backtest Period ---")
    print(f"Start Date: {start_date.strftime('%Y-%m-%d')}")
    print(f"End Date: {end_date.strftime('%Y-%m-%d')}")

    print("\n--- S&P 500 Benchmark ---")
    print(f"S&P 500 CAGR: {spy_cagr.values[0]:.2%}")

    print("\n--- Final Portfolio Backtest Results (Momentum Breakout) ---")
    print(f"Final Portfolio Value: ${final_value:,.2f}")
    print(f"CAGR: {cagr:.2%}")
    print(f"Sharpe Ratio: {sharpe:.2f}")
    print(f"Max Drawdown: {max_drawdown:.2%}")

    print("\n--- Final Portfolio Holdings ---")
    for ticker, position in backtest.positions.items():
        print(f"{ticker}: {position['shares']:.2f} shares")
