from core import (
    load_data,
)


class StratInPortfolio:
    def __init__(self, strat, ASSET, TIMEFRAME, CHOICE_PARAMS):
        self.strat = strat
        self.ASSET = ASSET
        self.TIMEFRAME = TIMEFRAME
        self.NAME = f"{ASSET}_{TIMEFRAME}"
        self.TABLE_NAME = f"{self.strat.CODE}_{self.NAME}"
        self.TABLE_NAME_WF = f"{self.TABLE_NAME}_WF"
        self.DATA_PATH = f"~/market_data/{self.ASSET}/{self.NAME}.csv"
        self.CHOICE_PARAMS = CHOICE_PARAMS

        self.ohlcv = load_data(self.DATA_PATH)
