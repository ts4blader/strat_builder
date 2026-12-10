import sys
from pathlib import Path

import numpy as np
import pandas as pd
import vectorbt as vbt

sys.path.insert(0, str(Path.cwd().parent))

"""
    Use the EMA as trend filter to decide the direction of trades
"""


class STRAT:
    def __init__(self, CASH, COMMISSION, RISK_PER_TRADE):

        self.NAME = "SCD EMA filter H4"
        self.CODE = "scd_ema_h4"
        self.CASH = CASH
        self.COMMISSION = COMMISSION
        self.RISK_PER_TRADE = RISK_PER_TRADE

        self.PARAMS = {
            "std_step": {"type": "REAL", "data": [0.1, 0.25, 0.5], "default": 0.1},
            "ema_span": {
                "type": "INTEGER",
                "data": [0.150, 0.198, 0.245, 0.296, 0.348, 0.415, 0.499, 0.617, 0.844],
                "default": 20,
            },
            "rr_ratio": {
                "type": "REAL",
                "data": [0.5, 1.0, 1.5, 2.0],
                "default": 1,
            },
        }

        self.PARAMS_DEFAULT = {
            k: v.get("default", v["data"][0]) for k, v in self.PARAMS.items()
        }

    def _make_signals(self, data, params):
        # Detect day boundaries (first and last 4h bar of each day)
        period = pd.Series(data.index.floor("4h"), index=data.index)
        is_first = ~period.duplicated().to_numpy()  # first bar of each window
        is_last = ~period.duplicated(keep="last").to_numpy()  # last bar of each window

        # EMA trend filter: long when price above EMA, short otherwise
        ema_span = params.get("ema_span", 20)
        ema = vbt.indicators.MA.run(data["Close"], window=ema_span, ewm=True)
        price_first = data["Close"][is_first]
        go_long = price_first > ema.ma[is_first]

        # Build long/short boolean arrays
        long = np.zeros(len(data), dtype=bool)
        short = np.zeros(len(data), dtype=bool)
        long[is_first] = go_long
        short[is_first] = ~go_long

        return {
            "long": long,
            "short": short,
            "exit": is_last,
            "first": is_first,
            "indicators": {
                "ema": {"name": "ema", "data": ema.ma},
            },
        }

    def run_backtest(self, data, params=None):
        if not params:
            params = self.PARAMS_DEFAULT

        signals = self._make_signals(data, params)
        freq = data.index.to_series().diff().median()

        # std_step is in percent: 1 -> 1% of entry price
        sl_pct = params["std_step"] / 100.0
        tp_pct = sl_pct * params["rr_ratio"]  # rr = take profit / stop loss

        # --- size from stop distance ---
        entry_price = data["Open"]  # entries fill at the day's first open
        sl_dist = entry_price * sl_pct  # stop distance in price terms
        size = self.RISK_PER_TRADE / sl_dist

        # no-leverage cap: notional can't exceed available cash
        max_size = (self.CASH * 0.99) / entry_price  # 0.99 leaves room for fees
        size = np.minimum(size, max_size)

        # fill price: Open on the entry bar, Close on the exit bar
        fill_price = np.where(signals["first"], data["Open"], data["Close"])

        portfolio = vbt.Portfolio.from_signals(
            close=data["Close"],
            open=data["Open"],
            high=data["High"],  # needed so stops trigger on intraday highs/lows
            low=data["Low"],
            price=fill_price,
            entries=signals["long"],
            exits=signals["exit"],  # end-of-day time exit
            short_entries=signals["short"],
            short_exits=signals["exit"],
            sl_stop=sl_pct,  # fraction of entry price
            tp_stop=tp_pct,
            stop_entry_price="fillprice",  # measure stops from our entry fill, not bar close
            init_cash=self.CASH,
            fees=self.COMMISSION,
            size=size,
            size_type="amount",
            freq=freq,
        )
        return portfolio, signals
