from pathlib import Path
import pandas as pd


def load_ohlcv_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(Path(path))
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        df = df.set_index("timestamp")
    return df.sort_index()
