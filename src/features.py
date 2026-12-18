"""Build hourly predictors for a 24-hour PM2.5 forecast in Baku."""

from pathlib import Path

import numpy as np
import pandas as pd

PROCESSED = Path(__file__).resolve().parents[1] / "data" / "processed"
TARGET = "pm25_target_24h"


def build_features(hourly):
    """At forecast time t, assume the station and weather at t are available."""
    data = hourly.sort_index().tz_convert("Asia/Baku").asfreq("h")
    t = data.index
    pm = data["pm25_observed"]
    x = data[["temperature_2m", "relative_humidity_2m", "wind_speed_10m",
              "precipitation", "pm25_observed"]].copy()

    x["hour"] = t.hour
    x["day_of_week"] = t.day_of_week
    x["month"] = t.month
    # Winter = 0 (December to February), spring = 1, summer = 2, autumn = 3.
    x["season"] = t.month % 12 // 3
    for name, period in [("hour", 24), ("day_of_week", 7), ("month", 12)]:
        angle = 2 * np.pi * x[name] / period
        x[f"{name}_sin"] = np.sin(angle)
        x[f"{name}_cos"] = np.cos(angle)

    direction = np.deg2rad(data["wind_direction_10m"])
    calm = data["wind_speed_10m"].eq(0)
    x["wind_dir_sin"] = np.sin(direction).mask(calm, 0)
    x["wind_dir_cos"] = np.cos(direction).mask(calm, 0)

    for lag in (1, 24):
        x[f"pm25_lag_{lag}h"] = pm.shift(lag)
    # Strictly preceding 24 hours, excluding the current measurement.
    x["pm25_mean_24h"] = pm.shift(1).rolling(24, min_periods=24).mean()
    return x


def training_table(hourly):
    x = build_features(hourly)
    # Shift on the full hourly grid before removing incomplete observations.
    x[TARGET] = x["pm25_observed"].shift(-24)
    return x.dropna()


if __name__ == "__main__":
    hourly = pd.read_csv(PROCESSED / "baku_hourly.csv", index_col="time", parse_dates=True)
    table = training_table(hourly)
    table.to_csv(PROCESSED / "baku_features.csv")
    print(f"{len(table):,} rows, {len(table.columns) - 1} predictors, target: {TARGET}")
