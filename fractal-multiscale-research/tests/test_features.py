import pandas as pd
import numpy as np
from src.features import build_feature_frame


def test_build_feature_frame_has_expected_columns():
    idx = pd.date_range("2024-01-01", periods=500, freq="min", tz="UTC")
    close = pd.Series(np.linspace(100, 110, 500) + np.random.normal(0, 0.1, 500), index=idx)
    df = pd.DataFrame({"close": close})
    out = build_feature_frame(df)
    expected = {"rv_short", "rv_medium", "rv_long", "horizon_ratio", "trend_20", "trend_60", "trend_240", "noise_intensity"}
    assert expected.issubset(set(out.columns))
