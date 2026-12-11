import plotly.graph_objects as go
from plotly.subplots import make_subplots


def trades_visualizer(data, portfolio, indicators=None, N=500):
    if indicators is None:
        indicators = {}

    slc = data.iloc[:N]
    trades = portfolio.trades.records_readable

    trades_cap = trades[trades["Entry Timestamp"] < slc.index[-1]]

    fig = make_subplots(
        rows=1,
        cols=1,
        # vertical_spacing=0.03,
    )

    fig.add_trace(
        go.Candlestick(
            x=slc.index,
            open=slc["Open"],
            high=slc["High"],
            low=slc["Low"],
            close=slc["Close"],
            name="Price",
        ),
        row=1,
        col=1,
    )

    for ind_key, ind_value in indicators.items():
        ind = ind_value.get("data").iloc[:N]

        fig.add_trace(
            go.Scatter(
                x=ind.index,
                y=ind_value["data"],
                mode=ind_value.get("mode", "lines"),
                name=ind_value.get("name", ind_key),
                line={"width": 1, "color": ind_value.get("color", None)},
            ),
            row=1,
            col=1,
        )

    # fig.add_trace(
    #     go.Scatter(
    #         x=ind.index,
    #         y=ind["ema"],
    #         mode="lines",
    #         name="EMA",
    #         line={"width": 1, "color": "dodgerblue"},
    #     ),
    #     row=1,
    #     col=1,
    # )

    # fig.add_trace(
    #     go.Scatter(
    #         x=ind.index,
    #         y=ind["smoothed"],
    #         mode="lines",
    #         name="Smoothed",
    #         line={"width": 1, "color": "orange"},
    #     ),
    #     row=1,
    #     col=1,
    # )

    # if "VWAP" in slc.columns:
    #     fig.add_trace(
    #         go.Scatter(
    #             x=slc.index,
    #             y=slc["VWAP"],
    #             mode="lines",
    #             name="VWAP",
    #             line={"width": 1, "dash": "dot", "color": "gray"},
    #         ),
    #         row=1,
    #         col=1,
    #     )

    # combine entry and exit timestamps per direction
    entry_ts = trades_cap.groupby("Direction")["Entry Timestamp"].apply(list).to_dict()
    exit_ts = trades_cap.groupby("Direction")["Exit Timestamp"].apply(list).to_dict()

    # helper to add marker traces with common args
    def _add_marker(x, y, name, symbol, color):
        fig.add_trace(
            go.Scatter(
                x=x,
                y=y,
                mode="markers",
                name=name,
                marker={"symbol": symbol, "size": 9, "color": color},
            ),
            row=1,
            col=1,
        )

    # configuration for markers
    markers = [
        {
            "direction": "Long",
            "type": "entry",
            "ycol": "Low",
            "mult": 0.999,
            "symbol": "triangle-up",
            "color": "lime",
            "name": "Long Entry",
        },
        {
            "direction": "Long",
            "type": "exit",
            "ycol": "High",
            "mult": 1.001,
            "symbol": "x",
            "color": "lime",
            "name": "Long Exit",
        },
        {
            "direction": "Short",
            "type": "entry",
            "ycol": "High",
            "mult": 1.001,
            "symbol": "triangle-down",
            "color": "red",
            "name": "Short Entry",
        },
        {
            "direction": "Short",
            "type": "exit",
            "ycol": "Low",
            "mult": 0.999,
            "symbol": "x",
            "color": "red",
            "name": "Short Exit",
        },
    ]

    for cfg in markers:
        ts_dict = entry_ts if cfg["type"] == "entry" else exit_ts
        if cfg["direction"] not in ts_dict:
            continue
        ts_list = ts_dict[cfg["direction"]]
        mask = slc.index.isin(ts_list)
        if mask.any():
            _add_marker(
                x=slc.index[mask],
                y=slc[cfg["ycol"]].loc[mask].values * cfg["mult"],
                name=cfg["name"],
                symbol=cfg["symbol"],
                color=cfg["color"],
            )

    fig.update_layout(
        title=f"Strategy – First {N} Candles",
        xaxis_rangeslider_visible=False,
        height=500,
        template="plotly_dark",
        legend={
            "orientation": "v",
            "y": 0.5,
            "x": 1.02,
            "xanchor": "left",
            "yanchor": "middle",
        },
    )
    fig.update_yaxes(title_text="Price")
    fig.show()
