import sys
from pathlib import Path

import numpy as np
import pandas as pd
import vectorbt as vbt

sys.path.insert(0, str(Path.cwd().parent))

"""
    Use Next Candle Predictor as trend filter to decide the direction of trades
"""


class STRAT:
    def __init__(self, CASH, COMMISSION, RISK_PER_TRADE):

        self.NAME = "SCD Next Candle Predictor filter H1 with BE exit"
        self.CODE = "scd_f3_h1_be_exit_0w"
        self.CASH = CASH
        self.COMMISSION = COMMISSION
        self.RISK_PER_TRADE = RISK_PER_TRADE

        self.PARAMS = {
            "std_step": {
                "type": "REAL",
                # "data": [0.072, 0.095, 0.117, 0.140, 0.167, 0.200, 0.243, 0.306, 0.426],
                "data": [0.306],
                "default": 0.1,
            },
            "rr_ratio": {
                "type": "REAL",
                # "data": [0.5, 1.0, 2.0, 3.0],
                "data": [2],
                "default": 1,
            },
            "pred_len": {
                "type": "INTEGER",
                "data": [5, 10, 15, 20],
                "default": 5,
            },
            "body_weight": {
                "type": "REAL",
                "data": [0, 0.1, 0.3, 0.5, 0.7, 0.9],
                "default": 0.5,
            },
            "wick_weight": {
                "type": "REAL",
                "data": [0, 0.1, 0.2, 0.3],
                "default": 0.1,
            },
            "vol_weight": {
                "type": "REAL",
                "data": [0, 0.1, 0.3, 0.5, 0.7, 1.0],
                "default": 0.5,
            },
            # "prediction_threshold": {
            #     "type": "REAL",
            #     "data": [0.01, 0.03, 0.05, 0.08, 0.1],
            #     "default": 0.05,
            # },
        }

        self.PARAMS_DEFAULT = {
            k: v.get("default", v["data"][0]) for k, v in self.PARAMS.items()
        }

    def _calc_next_candle_strength(self, data, params):
        pred_len = params.get("pred_len", 5)
        body_weight = params.get("body_weight", 0.5)
        wick_weight = params.get("wick_weight", 0.1)
        vol_weight = params.get("vol_weight", 0.5)

        open_p = data["Open"]
        high_p = data["High"]
        low_p = data["Low"]
        close_p = data["Close"]
        volume = (
            data["Volume"]
            if "Volume" in data.columns
            else pd.Series(1.0, index=data.index)
        )

        body = (close_p - open_p).abs()
        wick = (high_p - low_p) - body
        direction = np.where(
            close_p > open_p, 1.0, np.where(close_p < open_p, -1.0, 0.0)
        )

        vol_sma = volume.rolling(window=pred_len, min_periods=1).mean()
        avg_vol = np.maximum(vol_sma, 1.0)
        vol_factor = np.maximum(volume / avg_vol, 0.1)

        strength = (
            (body * body_weight + wick * wick_weight)
            * vol_factor
            * vol_weight
            * direction
        )
        # Exclude current bar by shifting 1 bar
        avg_strength = strength.shift(1).rolling(window=pred_len, min_periods=1).mean()
        return avg_strength.fillna(0.0)

    def _make_signals(self, data, params):
        # Detect day boundaries (first and last period bar of each day)
        period = pd.Series(data.index.floor("1h"), index=data.index)

        is_first = ~period.duplicated().to_numpy()  # first bar of each window
        is_last = ~period.duplicated(keep="last").to_numpy()  # last bar of each window

        # Resample data to 1h for strength calculation
        resampled_data = data.resample("1h").agg(
            {
                "Open": "first",
                "High": "max",
                "Low": "min",
                "Close": "last",
                "Volume": "sum",
            }
        )

        avg_strength_resampled = self._calc_next_candle_strength(resampled_data, params)
        # Map back to original index
        avg_strength = avg_strength_resampled.reindex(
            data.index, method="ffill"
        ).fillna(0.0)

        threshold = params.get("prediction_threshold", 0.05)

        strength_first = avg_strength.iloc[is_first].to_numpy()
        go_long = strength_first > threshold
        go_short = strength_first < -threshold

        # Build long/short boolean arrays
        long = np.zeros(len(data), dtype=bool)
        short = np.zeros(len(data), dtype=bool)
        long[is_first] = go_long
        short[is_first] = go_short

        return {
            "long": long,
            "short": short,
            "exit": is_last,
            "first": is_first,
            # "indicators": {
            #     "avg_strength": {"name": "avg_strength", "data": avg_strength},
            # },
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
            exits=signals["exit"],
            short_entries=signals["short"],
            short_exits=signals["exit"],
            stop_entry_price="fillprice",  # measure stops from our entry fill, not bar close
            sl_stop=sl_pct,  # fraction of entry price
            tp_stop=tp_pct,
            init_cash=self.CASH,
            fees=self.COMMISSION,
            size=size,
            size_type="amount",
            freq=freq,
        )
        return portfolio, signals
