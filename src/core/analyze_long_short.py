import pandas as pd


def ls_pnl_by_hour(portfolio, timestamp_col="Exit Timestamp", normalize=False):
    """Aggregate PnL by timeframe for Long and Short trades."""
    trades = portfolio.trades.records_readable
    if trades.empty:
        return pd.DataFrame()

    # Use Exit Timestamp to record when PnL was realized
    df = trades.copy()
    # Use Hour component only (0-23)
    df["Hour"] = pd.to_datetime(df[timestamp_col]).dt.hour

    # Group by Direction (rows) and Hour (cols)
    res = df.groupby(["Direction", "Hour"])["PnL"].sum().unstack(level=1)

    # Ensure both rows exist (Long/Short) and fill missing
    res = res.reindex(["Long", "Short"]).fillna(0.0)

    if normalize:
        total = trades["PnL"].sum()
        if total != 0:
            res = res / total * 100

    return res


def ls_basic_metric(portfolio):
    """Analyze and compare long vs short trade performance."""
    trades = portfolio.trades.records_readable
    if trades.empty:
        return pd.DataFrame()

    results = {}
    for direction in ["Long", "Short"]:
        d_trades = trades[trades["Direction"] == direction]
        n = len(d_trades)
        if n == 0:
            results[direction] = {
                "Trades": 0,
                "Total PnL": 0.0,
                "Win Rate [%]": 0.0,
                "Profit Factor": 0.0,
                "Avg PnL": 0.0,
            }
            continue
        wins = d_trades[d_trades["PnL"] >= 0]
        losses = d_trades[d_trades["PnL"] < 0]
        gp = wins["PnL"].sum() if not wins.empty else 0.0
        gl = abs(losses["PnL"].sum()) if not losses.empty else 0.0
        results[direction] = {
            "Trades": n,
            "Total PnL": d_trades["PnL"].sum(),
            "Win Rate [%]": (len(wins) / n) * 100,
            "Profit Factor": (gp / gl) if gl > 0 else (float("inf") if gp > 0 else 0.0),
            "Avg PnL": d_trades["PnL"].mean(),
        }

    df = pd.DataFrame(results)
    return df
