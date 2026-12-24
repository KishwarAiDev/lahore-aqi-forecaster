import numpy as np
import pandas as pd


def load_splits(path="data/air_quality_historical.csv"):
    """Load the data, build features, and split it by time (never randomly)."""
    df = pd.read_csv(path, parse_dates=["date"])

    # european_aqi is just another version of the same index, so we drop it
    df = df.drop(columns=["european_aqi"])
    # The first few days have no readings, so we drop them
    df = df.dropna().reset_index(drop=True)

    # Features built only from today and the past (never from the future)
    df["aqi_lag1"] = df["us_aqi"].shift(1)          # yesterday's AQI
    df["aqi_lag2"] = df["us_aqi"].shift(2)          # the day before yesterday
    df["aqi_mean7"] = df["us_aqi"].rolling(7).mean()  # average AQI of the last 7 days
    df["pm25_mean7"] = df["pm2_5"].rolling(7).mean()  # average PM2.5 of the last 7 days
    month = df["date"].dt.month
    df["month_sin"] = np.sin(2 * np.pi * month / 12)  # month as a circle, so that
    df["month_cos"] = np.cos(2 * np.pi * month / 12)  # December is close to January

    # Target: tomorrow's AQI
    df["target"] = df["us_aqi"].shift(-1)
    df = df.dropna().reset_index(drop=True)

    feature_cols = [c for c in df.columns if c not in ("date", "target")]

    # Split by time: oldest 70% train, next 15% validation, newest 15% test
    n = len(df)
    i1, i2 = int(n * 0.70), int(n * 0.85)
    train, val, test = df.iloc[:i1], df.iloc[i1:i2], df.iloc[i2:]
    return train, val, test, feature_cols