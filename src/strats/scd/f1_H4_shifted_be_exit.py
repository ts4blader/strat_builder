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

        self.NAME = "SCD EMA filter H4 with BE exit shifted"
        self.CODE = "scd_f1_h4_shifted_be_exit"
        self.CASH = CASH
        self.COMMISSION = COMMISSION
        self.RISK_PER_TRADE = RISK_PER_TRADE

        self.PARAMS = {
            "std_step": {
                "type": "REAL",
                "data": [0.030, 0.061, 0.097, 0.135, 0.181, 0.236, 0.308, 0.416, 0.614],
                "default": 0.03,
            },
            "ema_span": {
                "type": "INTEGER",
                # "data": [10, 20, 30, 40, 50, 60, 70, 80, 90, 100],
                "data": [10],
                "default": 10,
            },
            "rr_ratio": {
                "type": "REAL",
                "data": [0.5, 1.0, 1.5, 2.0],
                "default": 1,
            },
            "tz_shift_hours": {
                "type": "REAL",
                "data": [-12, -6, -3, 3, 6, 12],
                "default": 3,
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

        # Apply timezone shift if requested (hours)
        tz_shift = params.get("tz_shift_hours", 0)
        if tz_shift:
            # Ensure index is timezone‑naive; then shift
            data = data.copy()
            data.index = data.index + pd.Timedelta(hours=tz_shift)

        # Generate trade signals
        freq = data.index.to_series().diff().median()
        signals = self._make_signals(data, params)

        # std_step is in percent: 1 -> 1% of entry price
        sl_pct = params["std_step"] / 100.0

        # --- size from stop distance ---
        entry_price = data["Open"]  # entries fill at the day's first open
        sl_dist = entry_price * sl_pct  # stop distance in price terms
        size = self.RISK_PER_TRADE / sl_dist

        # no-leverage cap: notional can't exceed available cash
        max_size = (self.CASH * 0.99) / entry_price  # 0.99 leaves room for fees
        size = np.minimum(size, max_size)

        # fill price: Open on the entry bar, Close on the exit bar
        fill_price = np.where(signals["first"], data["Open"], data["Close"])
        long_exits, short_exits = build_be_exits(
            data, signals, params["rr_ratio"], sl_dist=params["std_step"] / 100
        )

        portfolio = vbt.Portfolio.from_signals(
            close=data["Close"],
            open=data["Open"],
            high=data["High"],  # needed so stops trigger on intraday highs/lows
            low=data["Low"],
            price=fill_price,
            entries=signals["long"],
            exits=long_exits,  # end-of-day time exit
            short_entries=signals["short"],
            short_exits=short_exits,
            # sl_stop=sl_pct,  # fraction of entry price
            # tp_stop=tp_pct,
            stop_entry_price="fillprice",  # measure stops from our entry fill, not bar close
            init_cash=self.CASH,
            fees=self.COMMISSION,
            size=size,
            size_type="amount",
            freq=freq,
        )
        return portfolio, signals


def build_be_exits(data, signals, rr_ratio, sl_dist):
    high_np = data["High"].to_numpy(dtype=np.float64)
    low_np = data["Low"].to_numpy(dtype=np.float64)
    close_np = data["Close"].to_numpy(dtype=np.float64)
    long_in = signals["long"]
    short_in = signals["short"]

    n = len(close_np)
    long_exits = np.zeros(n, dtype=bool)
    short_exits = np.zeros(n, dtype=bool)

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
                risk = sl_dist * entry_price
                sl_price = entry_price - risk
                tp_price = entry_price + risk * rr_ratio
                be_triggered = False
            elif short_in[i]:
                pos = -1
                entry_price = close_np[i]
                risk = sl_dist * entry_price
                sl_price = entry_price + risk
                tp_price = entry_price - risk * rr_ratio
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

    return long_exits, short_exits
