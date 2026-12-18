"""Download fixed-lead forecasts, indexed by valid time."""
import pandas as pd

from src.fetch_data import RAW, ZONE, get

FIELDS = ["wind_speed_10m", "wind_direction_10m", "temperature_2m",
          "relative_humidity_2m", "precipitation", "surface_pressure", "wind_gusts_10m"]


def fetch():
    parts = []
    for start, end in [("2024-01-01", "2024-12-31"), ("2025-01-01", "2025-03-04")]:
        response = get("https://previous-runs-api.open-meteo.com/v1/forecast",
                       latitude=40.386992, longitude=49.842946, timezone=ZONE,
                       start_date=start, end_date=end, models="gfs_global",
                       hourly=",".join(f"{field}_previous_day1" for field in FIELDS))
        parts.append(pd.DataFrame(response.json()["hourly"]))
    data = pd.concat(parts).set_index("time")
    data.index = pd.to_datetime(data.index).tz_localize(ZONE)
    print(data.count(), data.first_valid_index(), data.last_valid_index())
    RAW.mkdir(parents=True, exist_ok=True)
    data.to_csv(RAW / "gfs_day1.csv")


if __name__ == "__main__":
    fetch()
