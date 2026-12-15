import sys
from pathlib import Path

import numpy as np
import pandas as pd
import vectorbt as vbt

from core.utils import resample_ohlcv

sys.path.insert(0, str(Path.cwd().parent))

"""
    Use the EMA as trend filter and ATR for stop loss placement with BE exit
"""


class STRAT:
    def __init__(self, CASH, COMMISSION, RISK_PER_TRADE):

        self.NAME = "SCD EMA filter H1 with ATR BE exit"
        self.CODE = "scd_f4_h1_be_exit"
        self.CASH = CASH
        self.COMMISSION = COMMISSION
        self.RISK_PER_TRADE = RISK_PER_TRADE

        self.PARAMS = {
            "atr_period": {
                "type": "INTEGER",
                "data": [10, 20, 30, 40, 50, 60, 70, 80, 90, 100],
                "default": 15,
            },
            "ema_span": {
                "type": "INTEGER",
                "data": [5, 10, 20],
                "default": 20,
            },
            "rr_ratio": {
                "type": "REAL",
                "data": [0.5, 1.0, 2.0, 3.0],
                "default": 1,
            },
            "atr_mult": {
                "type": "REAL",
                "data": [2.0, 3.0, 4.0, 5.0, 6.0],
                "default": 2.0,
            },
        }

        self.PARAMS_DEFAULT = {
            k: v.get("default", v["data"][0]) for k, v in self.PARAMS.items()
        }

    def _make_signals(self, data, params):
        # Detect day boundaries (first and last 1h bar of each day)
        period = pd.Series(data.index.floor("1h"), index=data.index)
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

        resampled_data = resample_ohlcv(data, timeframe="1h")
        # ATR for stop loss placement
        atr_period = params.get("atr_period", 14)
        atr_mult = params.get("atr_mult", 2.0)
        atr = vbt.indicators.ATR.run(
            resampled_data["High"],
            resampled_data["Low"],
            resampled_data["Close"],
            window=atr_period,
        )
        atr_aligned = (atr.atr * atr_mult).reindex(data.index, method="ffill")

        return {
            "long": long,
            "short": short,
            "exit": is_last,
            "first": is_first,
            "atr": atr_aligned,
            "indicators": {
                "ema": {"name": "ema", "data": ema.ma},
                "atr": {"name": "atr", "data": atr_aligned, "mode": "marker"},
            },
        }

    def run_backtest(self, data, params=None):
        if not params:
            params = self.PARAMS_DEFAULT

        signals = self._make_signals(data, params)
        freq = data.index.to_series().diff().median()

        # --- size from stop distance (ATR) ---
        entry_price = data["Open"]  # entries fill at the day's first open

        # fill price: Open on the entry bar, Close on the exit bar
        fill_price = np.where(signals["first"], data["Open"], data["Close"])
        long_exits, short_exits, sl_dists = build_be_exits(
            data, signals, params["rr_ratio"]
        )

        # size based on risk and sl_dist
        size = np.zeros(len(data))
        for i in range(len(data)):
            if not np.isnan(sl_dists[i]) and sl_dists[i] > 0:
                s = self.RISK_PER_TRADE / sl_dists[i]
                max_s = (self.CASH * 0.99) / entry_price.iloc[i]
                size[i] = min(s, max_s)

        portfolio = vbt.Portfolio.from_signals(
            close=data["Close"],
            open=data["Open"],
            high=data["High"],
            low=data["Low"],
            price=fill_price,
            entries=signals["long"],
            exits=long_exits,
            short_entries=signals["short"],
            short_exits=short_exits,
            stop_entry_price="fillprice",
            init_cash=self.CASH,
            fees=self.COMMISSION,
            size=size,
            size_type="amount",
            freq=freq,
        )
        return portfolio, signals


def build_be_exits(data, signals, rr_ratio):
    high_np = data["High"].to_numpy(dtype=np.float64)
    low_np = data["Low"].to_numpy(dtype=np.float64)
    close_np = data["Close"].to_numpy(dtype=np.float64)
    atr_np = signals["atr"].to_numpy(dtype=np.float64)
    long_in = signals["long"]
    short_in = signals["short"]

    n = len(close_np)
    long_exits = np.zeros(n, dtype=bool)
    short_exits = np.zeros(n, dtype=bool)
    sl_dists = np.full(n, np.nan, dtype=np.float64)

    pos = 0
    entry_price = np.nan
    sl_price = np.nan
    tp_price = np.nan
    be_triggered = False

    for i in range(n):
        if pos == 0:
            if long_in[i]:
                pos = 1
                entry_price = close_np[i]
                risk = atr_np[i]
                if np.isnan(risk) or risk <= 0:
                    risk = entry_price * 0.001  # fallback
                sl_price = entry_price - risk
                tp_price = entry_price + risk * rr_ratio
                sl_dists[i] = risk
                be_triggered = False
            elif short_in[i]:
                pos = -1
                entry_price = close_np[i]
                risk = atr_np[i]
                if np.isnan(risk) or risk <= 0:
                    risk = entry_price * 0.001  # fallback
                sl_price = entry_price + risk
                tp_price = entry_price - risk * rr_ratio
                sl_dists[i] = risk
                be_triggered = False
            continue

        if pos == 1:
            if short_in[i]:
                long_exits[i] = True
                pos, entry_price, sl_price, tp_price, be_triggered = (
                    0,
                    np.nan,
                    np.nan,
                    np.nan,
                    False,
                )
                continue

            be_level = entry_price + (tp_price - entry_price) * 0.5
            be_level = min(be_level, entry_price + (entry_price - sl_price))

            if not be_triggered and high_np[i] >= be_level:
                sl_price = entry_price
                be_triggered = True

            if low_np[i] <= sl_price or high_np[i] >= tp_price:
                long_exits[i] = True
                pos, entry_price, sl_price, tp_price, be_triggered = (
                    0,
                    np.nan,
                    np.nan,
                    np.nan,
                    False,
                )
        else:
            if long_in[i]:
                short_exits[i] = True
                pos, entry_price, sl_price, tp_price, be_triggered = (
                    0,
                    np.nan,
                    np.nan,
                    np.nan,
                    False,
                )
                continue

            be_level = entry_price - (entry_price - tp_price) * 0.5
            be_level = max(be_level, entry_price - (sl_price - entry_price))

            if not be_triggered and low_np[i] <= be_level:
                sl_price = entry_price
                be_triggered = True

            if high_np[i] >= sl_price or low_np[i] <= tp_price:
                short_exits[i] = True
                pos, entry_price, sl_price, tp_price, be_triggered = (
                    0,
                    np.nan,
                    np.nan,
                    np.nan,
                    False,
                )

    return long_exits, short_exits, sl_dists
