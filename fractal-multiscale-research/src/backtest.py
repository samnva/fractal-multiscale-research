import numpy as np
import pandas as pd


def classify_regime(df: pd.DataFrame) -> pd.Series:
    cond_risk_off = (df["noise_intensity"] > 0.02) & (df["regime_flip_proxy"] > 0.55)
    cond_trend = (df["trend_alignment"] > 0) & (df["horizon_ratio"] < 1.35) & (df["roughness"] < 10)
    cond_meanrev = (df["horizon_ratio"] >= 1.35) & (df["regime_flip_proxy"] >= 0.45)
    regime = pd.Series("NEUTRAL", index=df.index)
    regime.loc[cond_trend] = "TREND"
    regime.loc[cond_meanrev] = "MEANREV"
    regime.loc[cond_risk_off] = "RISK_OFF"
    return regime


def generate_signal(df: pd.DataFrame) -> pd.Series:
    regime = classify_regime(df)
    signal = pd.Series(0.0, index=df.index)
    signal.loc[regime == "TREND"] = np.sign(df.loc[regime == "TREND", "trend_20"])
    signal.loc[(regime == "MEANREV") & (df["trend_20"] > 1.0)] = -1.0
    signal.loc[(regime == "MEANREV") & (df["trend_20"] < -1.0)] = 1.0
    return signal


def apply_risk(df: pd.DataFrame, signal: pd.Series, target_vol: float = 0.0125, max_leverage: float = 2.0) -> pd.Series:
    vol_scalar = (target_vol / df["rv_long"].replace(0, np.nan)).clip(upper=max_leverage)
    regime = classify_regime(df)
    regime_scalar = pd.Series(0.0, index=df.index)
    regime_scalar.loc[regime == "TREND"] = 1.0
    regime_scalar.loc[regime == "MEANREV"] = 0.6
    noise_penalty = (1.0 - (df["noise_intensity"] * 10.0).clip(upper=0.75)).clip(lower=0.25)
    weight = signal * vol_scalar * regime_scalar * noise_penalty
    return weight.clip(-max_leverage, max_leverage).fillna(0.0)


def run_vectorized_backtest(df: pd.DataFrame, fee_bps: float = 0.5, slippage_bps: float = 1.0) -> pd.DataFrame:
    out = df.copy()
    out["signal"] = generate_signal(out)
    out["weight"] = apply_risk(out, out["signal"])
    out["ret_1"] = out["close"].pct_change().fillna(0.0)
    out["turnover"] = out["weight"].diff().abs().fillna(0.0)
    total_cost = (fee_bps + slippage_bps) / 10000.0
    out["strategy_ret"] = out["weight"].shift(1).fillna(0.0) * out["ret_1"] - out["turnover"] * total_cost
    out["equity_curve"] = (1.0 + out["strategy_ret"]).cumprod()
    out["regime"] = classify_regime(out)
    return out
