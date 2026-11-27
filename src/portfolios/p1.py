from strats.scd import f1_H1_be_exit, f1_H4_be_exit

from .common import get_equity

S1 = f1_H4_be_exit.STRAT(
    CASH=50_000,
    COMMISSION=0.00015,
    RISK_PER_TRADE=200,
)


S2 = f1_H1_be_exit.STRAT(
    CASH=50_000,
    COMMISSION=0.00015,
    RISK_PER_TRADE=200,
)


P1 = {
    S1.CODE: get_equity(
        S1,
        CHOICE_PARAMS={"std_step": 0.25, "ema_span": 10, "rr_ratio": 2},
        ASSET="XAUUSD",
        TIMEFRAME="M15",
    ),
    S2.CODE: get_equity(
        S2,
        CHOICE_PARAMS={"std_step": 0.31, "ema_span": 10, "rr_ratio": 2},
        ASSET="XAUUSD",
        TIMEFRAME="M15",
    ),
}
