from src.config import load_config
from src.data_pipeline import load_ohlcv_csv
from src.features import build_feature_frame
from src.backtest import run_vectorized_backtest
from src.evaluation import performance_summary, conditional_by_regime


def main():
    cfg = load_config()
    path = "data/raw/example_bars.csv"
    df = load_ohlcv_csv(path)
    feat = build_feature_frame(
        df,
        short_window=cfg["features"]["short_window"],
        medium_window=cfg["features"]["medium_window"],
        long_window=cfg["features"]["long_window"],
    )
    bt = run_vectorized_backtest(
        feat,
        fee_bps=cfg["backtest"]["fee_bps"],
        slippage_bps=cfg["backtest"]["slippage_bps"],
    )
    print(performance_summary(bt))
    print(conditional_by_regime(bt))


if __name__ == "__main__":
    main()
