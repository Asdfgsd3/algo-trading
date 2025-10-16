#!/usr/bin/env python3
# portfolio_backtest.py

import pandas as pd
import numpy as np

class PortfolioBacktest:
    def __init__(self, data, signals, capital=100000, max_positions=10, fee_bps=1.0, slippage_bps=2.0, trailing_stop_pct=15.0):
        self.data = data
        self.signals = signals
        self.capital = capital
        self.max_positions = max_positions
        self.fee_bps = fee_bps
        self.slippage_bps = slippage_bps
        self.trailing_stop_pct = trailing_stop_pct
        self.positions = {}
        self.portfolio_history = []

    def run(self):
        for date in self.data.index:
            self.rebalance(date)
            self.update_portfolio_value(date)

        return pd.DataFrame(self.portfolio_history)

    def rebalance(self, date):
        # Trailing stop-loss logic
        for ticker in list(self.positions.keys()):
            current_price = self.data.loc[date, ('Adj Close', ticker)]
            if pd.isna(current_price):
                continue

            # Update trailing stop price
            high_since_entry = self.data.loc[self.positions[ticker]['entry_date']:date, ('High', ticker)].max()
            new_stop_price = high_since_entry * (1 - self.trailing_stop_pct / 100.0)
            self.positions[ticker]['stop_price'] = max(self.positions[ticker]['stop_price'], new_stop_price)

            # Check for stop-loss trigger
            if current_price < self.positions[ticker]['stop_price']:
                self.sell(date, ticker)

        # Buy logic
        if len(self.positions) < self.max_positions:
            # Get candidate stocks for buying
            buy_signals = self.signals.loc[date]['long_entry']
            buy_candidates = buy_signals[buy_signals].index.tolist()
            
            # Filter out stocks that are already in the portfolio
            buy_candidates = [c for c in buy_candidates if c not in self.positions]

            if buy_candidates:
                # Simple equal weight allocation
                capital_per_position = self.capital / self.max_positions
                for ticker in buy_candidates:
                    if len(self.positions) < self.max_positions:
                        self.buy(date, ticker, capital_per_position)

    def buy(self, date, ticker, capital):
        price = self.data.loc[date, ('Open', ticker)]
        if pd.isna(price) or price == 0:
            return
        fee = capital * self.fee_bps / 10000.0
        slippage = capital * self.slippage_bps / 10000.0
        cost = fee + slippage
        shares = (capital - cost) / price
        stop_price = price * (1 - self.trailing_stop_pct / 100.0)
        self.positions[ticker] = {'shares': shares, 'entry_price': price, 'entry_date': date, 'stop_price': stop_price}
        self.capital -= capital

    def sell(self, date, ticker):
        price = self.data.loc[date, ('Open', ticker)]
        if pd.isna(price) or price == 0:
            return
        shares = self.positions[ticker]['shares']
        value = shares * price
        fee = value * self.fee_bps / 10000.0
        slippage = value * self.slippage_bps / 10000.0
        cost = fee + slippage
        self.capital += value - cost
        del self.positions[ticker]

    def update_portfolio_value(self, date):
        total_value = self.capital
        for ticker, position in self.positions.items():
            close_price = self.data.loc[date, ('Adj Close', ticker)]
            if pd.isna(close_price):
                # Use last known price if current price is nan
                last_known_price = self.data.loc[:date, ('Adj Close', ticker)].ffill().iloc[-1]
                total_value += position['shares'] * last_known_price
            else:
                total_value += position['shares'] * close_price
        
        self.portfolio_history.append({
            'date': date,
            'portfolio_value': total_value
        })