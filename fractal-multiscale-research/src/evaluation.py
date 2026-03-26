import numpy as np
import pandas as pd


def performance_summary(bt: pd.DataFrame, annualization: int = 252 * 390) -> dict:
    r = bt["strategy_ret"].dropna()
    if len(r) == 0:
        return {}
    eq = bt["equity_curve"].dropna()
    running_max = eq.cummax()
    dd = eq / running_max - 1.0
    sharpe = np.sqrt(annualization) * r.mean() / r.std() if r.std() > 0 else 0.0
    cagr = eq.iloc[-1] ** (annualization / max(len(eq), 1)) - 1.0
    return {
        "total_return": eq.iloc[-1] - 1.0,
        "cagr": cagr,
        "sharpe": sharpe,
        "max_drawdown": dd.min(),
        "avg_turnover": bt["turnover"].mean(),
        "hit_rate": (r > 0).mean(),
    }


def conditional_by_regime(bt: pd.DataFrame) -> pd.DataFrame:
    return bt.groupby("regime")["strategy_ret"].agg(["mean", "std", "count"])
