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


def get_monthly_rebalance_returns(equity, init_balance=50_000, is_pct_change=False):
    equity = equity.resample("ME").last().dropna()
    result = equity - equity.shift(1, fill_value=init_balance)

    if is_pct_change:
        return result / init_balance

    return result


def get_monthly_rebalance_dd(equity, init_balance=50_000, is_pct_change=False):
    min_equity = equity.resample("ME").min().dropna()
    first_equity = equity.resample("ME").first().dropna()

    result = min_equity - first_equity

    if is_pct_change:
        return result / init_balance
    return result


def transform_monthly_rebalance(equity, init_balance=50_000):
    res = equity.copy()
    origin_prev_me = init_balance

    for _, grp in equity.groupby(equity.index.to_period("M")):
        end_ts = grp.index[-1]
        end = grp.iloc[-1]

        delta = end - origin_prev_me
        pct_change = delta / init_balance

        res.loc[end_ts] = (1 + pct_change) * origin_prev_me
        origin_prev_me = end

    return res
