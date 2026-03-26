import numpy as np
import pandas as pd


def realized_vol(log_returns: pd.Series, window: int) -> pd.Series:
    return log_returns.pow(2).rolling(window).sum().pow(0.5)


def scaled_return(close: pd.Series, window: int, rv: pd.Series) -> pd.Series:
    ret = close.pct_change(window)
    return ret / rv.replace(0, np.nan)


def roughness_proxy(close: pd.Series, window: int) -> pd.Series:
    abs_path = close.diff().abs().rolling(window).sum()
    displacement = close.diff(window).abs()
    return abs_path / displacement.replace(0, np.nan)


def regime_flip_proxy(log_returns: pd.Series, window: int) -> pd.Series:
    signs = np.sign(log_returns).fillna(0)
    flips = (signs != signs.shift(1)).astype(float)
    return flips.rolling(window).mean()


def build_feature_frame(df: pd.DataFrame, short_window: int = 20, medium_window: int = 60, long_window: int = 240) -> pd.DataFrame:
    out = df.copy()
    out["log_ret"] = np.log(out["close"] / out["close"].shift(1))
    out["rv_short"] = realized_vol(out["log_ret"], short_window)
    out["rv_medium"] = realized_vol(out["log_ret"], medium_window)
    out["rv_long"] = realized_vol(out["log_ret"], long_window)
    out["horizon_ratio"] = out["rv_short"] / out["rv_long"].replace(0, np.nan)
    out["trend_20"] = scaled_return(out["close"], short_window, out["rv_short"])
    out["trend_60"] = scaled_return(out["close"], medium_window, out["rv_medium"])
    out["trend_240"] = scaled_return(out["close"], long_window, out["rv_long"])
    out["trend_alignment"] = np.where(
        (np.sign(out["trend_20"]) == np.sign(out["trend_60"])) & (np.sign(out["trend_60"]) == np.sign(out["trend_240"])),
        1.0,
        np.where((out[["trend_20", "trend_60", "trend_240"]] == 0).any(axis=1), 0.0, -1.0),
    )
    fast_ema = out["close"].ewm(span=8).mean()
    slow_ema = out["close"].ewm(span=34).mean()
    trend_ema = out["close"].ewm(span=144).mean()
    out["noise_intensity"] = (fast_ema - slow_ema).abs() / trend_ema.abs().replace(0, np.nan)
    out["roughness"] = roughness_proxy(out["close"], medium_window)
    out["regime_flip_proxy"] = regime_flip_proxy(out["log_ret"], 30)
    return out
