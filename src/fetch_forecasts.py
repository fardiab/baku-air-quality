"""Download fixed-lead forecasts, indexed by valid time."""
import numpy as np
import pandas as pd

from src.fetch_data import RAW, ZONE, get

FIELDS = ["wind_speed_10m", "wind_direction_10m", "temperature_2m",
          "relative_humidity_2m", "precipitation", "surface_pressure", "wind_gusts_10m"]


GFS = RAW / "gfs_2026.csv"
EXTRA = RAW / "gfs_updates.csv"


def forecast_inputs(gfs):
    gfs = gfs.copy()
    gfs.index -= pd.Timedelta(hours=24)
    angle = np.deg2rad(gfs.pop("wind_direction_10m_previous_day1"))
    gfs["north_fc"] = np.cos(angle)
    gfs["east_fc"] = np.sin(angle)
    return gfs


def download(periods):
    parts = []
    for start, end in periods:
        response = get("https://previous-runs-api.open-meteo.com/v1/forecast",
                       latitude=40.386992, longitude=49.842946, timezone=ZONE,
                       start_date=start, end_date=end, models="gfs_global",
                       hourly=",".join(f"{field}_previous_day1" for field in FIELDS))
        parts.append(pd.DataFrame(response.json()["hourly"]))
    data = pd.concat(parts).set_index("time")
    data.index = pd.to_datetime(data.index).tz_localize(ZONE)
    return data


def fetch(periods=None, filename="gfs_day1.csv"):
    data = download(periods or [("2024-01-01", "2024-12-31"), ("2025-01-01", "2025-03-04")])
    print(data.count(), data.first_valid_index(), data.last_valid_index())
    RAW.mkdir(parents=True, exist_ok=True)
    data.to_csv(RAW / filename)


def fetch_2026():
    fetch([("2026-06-01", "2026-12-17")], "gfs_2026.csv")


if __name__ == "__main__":
    fetch()
