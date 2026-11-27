from core import (
    load_data,
)


def get_daily_equity(strat, ASSET, TIMEFRAME, CHOICE_PARAMS):
    NAME = f"{ASSET}_{TIMEFRAME}"
    DATA_PATH = f"~/market_data/{ASSET}/{NAME}.csv"

    ohlcv = load_data(DATA_PATH)
    p, _ = strat.run_backtest(ohlcv, CHOICE_PARAMS)

    return p.value().resample("D").last()


def get_equity(strat, ASSET, TIMEFRAME, CHOICE_PARAMS):
    NAME = f"{ASSET}_{TIMEFRAME}"
    DATA_PATH = f"~/market_data/{ASSET}/{NAME}.csv"

    ohlcv = load_data(DATA_PATH)
    p, _ = strat.run_backtest(ohlcv, CHOICE_PARAMS)

    return p.value()
