import pandas as pd


def forward_return(close: pd.Series, horizon: int = 20) -> pd.Series:
    return close.shift(-horizon) / close - 1.0
