"""CAMS estimates for display only. Never replace station observations."""
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd

from src.fetch_data import RAW, START, ZONE, get

CONTEXT = RAW / "cams_context.csv"


def update_context(end):
    existing = pd.DataFrame()
    start = START
    if CONTEXT.exists():
        existing = pd.read_csv(CONTEXT, index_col="time", parse_dates=True).tz_convert(ZONE)
        if existing.index.max() >= end.floor("h"):
            return
        start = existing.index.max() - pd.Timedelta(days=2)
    data = get("https://air-quality-api.open-meteo.com/v1/air-quality",
               latitude=40.386992, longitude=49.842946, timezone=ZONE,
               start_date=start.date(), end_date=end.date(), hourly="dust,pm10").json()
    new = pd.DataFrame(data["hourly"]).set_index("time")
    new.index = pd.to_datetime(new.index).tz_localize(ZONE)
    new = new.loc[:end].dropna(how="all")
    if new.empty:
        return
    combined = new.combine_first(existing) if not existing.empty else new
    RAW.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=RAW, delete=False) as tmp:
        combined.to_csv(tmp, index_label="time")
    Path(tmp.name).replace(CONTEXT)


if __name__ == "__main__":
    update_context(pd.Timestamp.now(tz=ZONE))
