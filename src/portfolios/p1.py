from strats.scd import f1_H1_be_exit, f4_H1_be_exit

from .common import get_equity, get_monthly_rebalance_dd, get_monthly_rebalance_returns

S1_CASH = 50_000
S1 = f4_H1_be_exit.STRAT(
    CASH=S1_CASH,
    COMMISSION=0.00015,
    RISK_PER_TRADE=200,
)

s1_eq = get_equity(
    S1,
    CHOICE_PARAMS={"atr_period": 50, "ema_span": 5, "rr_ratio": 2, "atr_mult": 5},
    ASSET="XAUUSD",
    TIMEFRAME="M15",
)


S2_CASH = 50_000
S2 = f1_H1_be_exit.STRAT(
    CASH=S2_CASH,
    COMMISSION=0.00015,
    RISK_PER_TRADE=200,
)
s2_eq = get_equity(
    S2,
    CHOICE_PARAMS={"std_step": 0.31, "ema_span": 10, "rr_ratio": 2},
    ASSET="XAUUSD",
    TIMEFRAME="M15",
)


P1 = {
    S1.CODE: {
        "equity": s1_eq,
        "monthly_rebalance_returns": get_monthly_rebalance_returns(
            s1_eq, init_balance=S1_CASH, is_pct_change=True
        ),
        "monthly_rebalance_dd": get_monthly_rebalance_dd(
            s1_eq, init_balance=S1_CASH, is_pct_change=True
        ),
    },
    S2.CODE: {
        "equity": s2_eq,
        "monthly_rebalance_returns": get_monthly_rebalance_returns(
            s2_eq, init_balance=S2_CASH, is_pct_change=True
        ),
        "monthly_rebalance_dd": get_monthly_rebalance_dd(
            s2_eq, init_balance=S2_CASH, is_pct_change=True
        ),
    },
}
