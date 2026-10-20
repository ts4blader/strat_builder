import sys
from pathlib import Path

import numpy as np
import pandas as pd
import vectorbt as vbt

sys.path.insert(0, str(Path.cwd().parent))

"""
    Use the EMA as trend filter to decide the direction of trades.
    Exit: when price reaches rr_ratio/2, activate a chandelier (ATR trailing) exit.
    Before activation, the trade is protected by a fixed SL/TP.
"""


class STRAT:
    def __init__(self, CASH, COMMISSION, RISK_PER_TRADE):

        self.NAME = "SCD EMA filter H4 with Chandelier exit"
        self.CODE = "scd_f1_h4_chandelier_exit"
        self.CASH = CASH
        self.COMMISSION = COMMISSION
        self.RISK_PER_TRADE = RISK_PER_TRADE

        self.PARAMS = {
            "std_step": {"type": "REAL", "data": [0.1, 0.25, 0.5], "default": 0.1},
            "ema_span": {
                "type": "INTEGER",
                "data": [10, 20, 30, 40, 50, 60, 70, 80, 90, 100],
                "default": 20,
            },
            "rr_ratio": {
                "type": "REAL",
                "data": [0.5, 1.0, 1.5, 2.0],
                "default": 1,
            },
            "atr_period": {
                "type": "INTEGER",
                "data": [7, 10, 14, 20],
                "default": 14,
            },
            "atr_mult": {
                "type": "REAL",
                "data": [1.0, 1.5, 2.0, 2.5, 3.0],
                "default": 2.0,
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

        # ATR for chandelier exit
        atr_period = params.get("atr_period", 14)
        atr = vbt.indicators.ATR.run(
            data["High"], data["Low"], data["Close"], window=atr_period
        ).atr

        return {
            "long": long,
            "short": short,
            "exit": is_last,
            "first": is_first,
            "atr": atr,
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

        # --- size from stop distance ---
        entry_price = data["Open"]  # entries fill at the day's first open
        sl_dist = entry_price * sl_pct  # stop distance in price terms
        size = self.RISK_PER_TRADE / sl_dist

        # no-leverage cap: notional can't exceed available cash
        max_size = (self.CASH * 0.99) / entry_price  # 0.99 leaves room for fees
        size = np.minimum(size, max_size)

        # fill price: Open on the entry bar, Close on the exit bar
        fill_price = np.where(signals["first"], data["Open"], data["Close"])
        long_exits, short_exits = build_chandelier_exits(
            data,
            signals,
            rr_ratio=params["rr_ratio"],
            sl_dist=params["std_step"] / 100,
            atr_mult=params["atr_mult"],
        )

        portfolio = vbt.Portfolio.from_signals(
            close=data["Close"],
            open=data["Open"],
            high=data["High"],  # needed so stops trigger on intraday highs/lows
            low=data["Low"],
            price=fill_price,
            entries=signals["long"],
            exits=long_exits,
            short_entries=signals["short"],
            short_exits=short_exits,
            stop_entry_price="fillprice",  # measure stops from our entry fill, not bar close
            init_cash=self.CASH,
            fees=self.COMMISSION,
            size=size,
            size_type="amount",
            freq=freq,
        )
        return portfolio, signals


def build_chandelier_exits(data, signals, rr_ratio, sl_dist, atr_mult):
    """Build exit signals with chandelier trailing stop activated at rr_ratio/2.

    Before price reaches rr_ratio/2 of the risk distance, the trade is
    protected by a fixed SL and TP.  Once price crosses the rr_ratio/2
    threshold the TP is removed and a chandelier (ATR-based) trailing stop
    takes over, only ratcheting in the favourable direction.
    """
    atr_np = signals["atr"].to_numpy(dtype=np.float64)
    high_np = data["High"].to_numpy(dtype=np.float64)
    low_np = data["Low"].to_numpy(dtype=np.float64)
    close_np = data["Close"].to_numpy(dtype=np.float64)
    long_in = signals["long"]
    short_in = signals["short"]

    n = len(close_np)
    long_exits = np.zeros(n, dtype=bool)
    short_exits = np.zeros(n, dtype=bool)

    pos = 0  # 0 = flat, 1 = long, -1 = short
    entry_price = np.nan
    sl_price = np.nan
    tp_price = np.nan
    trail = np.nan
    peak = np.nan
    chandelier_active = False

    for i in range(n):
        # ── flat: look for entries ──────────────────────────────────
        if pos == 0:
            if long_in[i]:
                pos = 1
                entry_price = close_np[i]
                risk = sl_dist * entry_price
                sl_price = entry_price - risk
                tp_price = entry_price + risk * rr_ratio
                chandelier_active = False
                peak = high_np[i]
                trail = np.nan
            elif short_in[i]:
                pos = -1
                entry_price = close_np[i]
                risk = sl_dist * entry_price
                sl_price = entry_price + risk
                tp_price = entry_price - risk * rr_ratio
                chandelier_active = False
                peak = low_np[i]
                trail = np.nan
            continue

        # ── long position ───────────────────────────────────────────
        if pos == 1:
            # opposite signal forces exit
            if short_in[i]:
                long_exits[i] = True
                pos, entry_price, sl_price, tp_price = 0, np.nan, np.nan, np.nan
                chandelier_active = False
                continue

            risk = sl_dist * entry_price
            activation_level = entry_price + risk * (rr_ratio / 2.0)

            if not chandelier_active and high_np[i] >= activation_level:
                # activate chandelier trailing stop
                chandelier_active = True
                peak = high_np[i]
                if np.isfinite(atr_np[i]) and atr_np[i] > 0:
                    trail = peak - atr_mult * atr_np[i]
                else:
                    trail = entry_price  # fallback: break-even
                # remove fixed TP – let the trail manage the exit
                tp_price = np.nan

            if chandelier_active:
                # ratchet peak and trail upward
                peak = max(peak, high_np[i])
                if np.isfinite(atr_np[i]) and atr_np[i] > 0:
                    raw_trail = peak - atr_mult * atr_np[i]
                    trail = max(trail, raw_trail)

                # exit when price dips below trailing stop
                if low_np[i] <= trail:
                    long_exits[i] = True
                    pos, entry_price, sl_price, tp_price = (
                        0,
                        np.nan,
                        np.nan,
                        np.nan,
                    )
                    chandelier_active = False
            else:
                # fixed SL / TP while chandelier is not active
                if low_np[i] <= sl_price or high_np[i] >= tp_price:
                    long_exits[i] = True
                    pos, entry_price, sl_price, tp_price = (
                        0,
                        np.nan,
                        np.nan,
                        np.nan,
                    )
                    chandelier_active = False

        # ── short position ──────────────────────────────────────────
        else:
            # opposite signal forces exit
            if long_in[i]:
                short_exits[i] = True
                pos, entry_price, sl_price, tp_price = 0, np.nan, np.nan, np.nan
                chandelier_active = False
                continue

            risk = sl_dist * entry_price
            activation_level = entry_price - risk * (rr_ratio / 2.0)

            if not chandelier_active and low_np[i] <= activation_level:
                # activate chandelier trailing stop
                chandelier_active = True
                peak = low_np[i]
                if np.isfinite(atr_np[i]) and atr_np[i] > 0:
                    trail = peak + atr_mult * atr_np[i]
                else:
                    trail = entry_price  # fallback: break-even
                # remove fixed TP – let the trail manage the exit
                tp_price = np.nan

            if chandelier_active:
                # ratchet peak and trail downward
                peak = min(peak, low_np[i])
                if np.isfinite(atr_np[i]) and atr_np[i] > 0:
                    raw_trail = peak + atr_mult * atr_np[i]
                    trail = min(trail, raw_trail)

                # exit when price rises above trailing stop
                if high_np[i] >= trail:
                    short_exits[i] = True
                    pos, entry_price, sl_price, tp_price = (
                        0,
                        np.nan,
                        np.nan,
                        np.nan,
                    )
                    chandelier_active = False
            else:
                # fixed SL / TP while chandelier is not active
                if high_np[i] >= sl_price or low_np[i] <= tp_price:
                    short_exits[i] = True
                    pos, entry_price, sl_price, tp_price = (
                        0,
                        np.nan,
                        np.nan,
                        np.nan,
                    )
                    chandelier_active = False

    return long_exits, short_exits
