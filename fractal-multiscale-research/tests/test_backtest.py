import pandas as pd
import numpy as np
from src.features import build_feature_frame
from src.backtest import run_vectorized_backtest


def test_backtest_runs_and_creates_equity_curve():
    idx = pd.date_range("2024-01-01", periods=1000, freq="min", tz="UTC")
    close = pd.Series(np.linspace(100, 110, 1000) + np.random.normal(0, 0.2, 1000), index=idx)
    df = pd.DataFrame({"close": close})
    feat = build_feature_frame(df)
    bt = run_vectorized_backtest(feat)
    assert "equity_curve" in bt.columns
    assert bt["equity_curve"].dropna().shape[0] > 0
