"""One incremental hourly update for the Baku station."""
import json
import os
import xml.etree.ElementTree as ET
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd
import requests
from dotenv import dotenv_values

from src.air_context import update_context
from src.fetch_data import ARCHIVE, RAW, STATION, ZONE, get, station_day
from src.fetch_forecasts import EXTRA, GFS, download
from src.predict import LIVE, SAVED, MODELS, WEATHER_MODEL, Predictor, read_hourly, freshness

SENSOR = 2004443
WEATHER = ["temperature_2m", "relative_humidity_2m", "wind_speed_10m",
           "wind_direction_10m", "precipitation"]


def publish(path, text):
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as temp:
        temp.write(text)
    Path(temp.name).replace(path)


def archive(start, now):
    (RAW / "openaq").mkdir(parents=True, exist_ok=True)
    frames = []
    for year in range(start.year, now.year + 1):
        prefix = f"records/csv.gz/locationid={STATION}/year={year}/"
        root = ET.fromstring(get(ARCHIVE, **{"list-type": 2, "prefix": prefix}).content)
        for item in root.findall(".//{*}Key"):
            key = item.text
            if key.endswith(".csv.gz") and key[-15:-7] >= start.strftime("%Y%m%d"):
                frame = station_day(key)
                frames.append(frame[(frame.sensors_id == SENSOR) & (frame.parameter == "pm25")])
    if not frames:
        return pd.Series(dtype=float)
    data = pd.concat(frames)
    return pd.Series(data.value.to_numpy(), index=pd.to_datetime(data.datetime, utc=True).dt.tz_convert(ZONE))


def recent(key, now):
    response = requests.get(f"https://api.openaq.org/v3/sensors/{SENSOR}/hours",
        headers={"X-API-Key": key}, timeout=(10, 40),
        params={"datetime_from": (now - pd.Timedelta(days=7)).isoformat(),
                "datetime_to": now.isoformat(), "limit": 200})
    response.raise_for_status()
    return pd.Series({pd.Timestamp(r["period"]["datetimeTo"]["utc"]).tz_convert(ZONE): r["value"]
                      for r in response.json()["results"]}, dtype=float)


def refresh():
    now = pd.Timestamp.now(tz=ZONE).floor("h")
    hourly = read_hourly()
    base_end = pd.read_csv(LIVE.parent / "baku_hourly.csv", usecols=["time"]).time.iloc[-1]
    cutoff = pd.Timestamp(base_end)
    start = max(cutoff, hourly.pm25_observed.last_valid_index() - pd.Timedelta(days=7))
    key = os.getenv("OPENAQ_API_KEY") or dotenv_values(RAW.parents[1] / ".env").get("OPENAQ_API_KEY")
    sources = [("archive", lambda: archive(start, now))]
    if key:
        sources.append(("OpenAQ API", lambda: recent(key, now)))
    for name, fetch in sources:
        try:
            pm = fetch()
            if pm.empty:
                continue
            pm = pm[(pm.index > cutoff) & (pm.index <= now) & (pm >= 0)]
            pm = pm[~pm.index.duplicated(keep="last")]
            if not pm.empty:
                hourly = hourly.reindex(hourly.index.union(pm.index))
                hourly.loc[pm.index, "pm25_observed"] = pm
        except (requests.RequestException, KeyError, ValueError, ET.ParseError) as exc:
            print(name, type(exc).__name__, flush=True)
    updates = hourly.loc[hourly.index > cutoff, WEATHER + ["pm25_observed"]].copy()
    missing = updates.index[updates[WEATHER].isna().any(axis=1)]
    if len(missing):
        days = sorted(set(missing.date))
        for day in days:
            try:
                result = get("https://api.open-meteo.com/v1/forecast",
                             latitude=40.386992, longitude=49.842946, timezone=ZONE,
                             start_date=day, end_date=day, hourly=",".join(WEATHER)).json()
                weather = pd.DataFrame(result["hourly"]).set_index("time")
                weather.index = pd.to_datetime(weather.index).tz_localize(ZONE)
                updates.update(weather)
            except (requests.RequestException, ValueError, KeyError) as exc:
                print("Weather", day, type(exc).__name__, flush=True)
    if not updates.empty:
        publish(LIVE, updates.to_csv(index_label="time"))
    if WEATHER_MODEL.exists():
        try:
            end = hourly.pm25_observed.last_valid_index() + pd.Timedelta(hours=24)
            start = end - pd.Timedelta(days=7)
            new = download([(start.date(), end.date())]).dropna()
            if EXTRA.exists():
                old = pd.read_csv(EXTRA, index_col="time", parse_dates=True).tz_convert(ZONE)
                new = new.combine_first(old)
            if GFS.exists():
                new = new.loc["2026-12-18":]
            if not new.empty:
                publish(EXTRA, new.to_csv(index_label="time"))
        except (requests.RequestException, ValueError, KeyError) as exc:
            print("GFS", type(exc).__name__, flush=True)
    predictor = Predictor(read_hourly())
    at = predictor.inputs.index[-1]
    result = predictor.predict(at, explain=True)
    print("Station:", predictor.observations.index[-1], "Forecast:", at, "Target:",
          result["target_time"], "PM2.5:", round(result["predicted_pm25"], 2), freshness(at))
    path = WEATHER_MODEL if at in predictor.weather_inputs.index else MODELS / "candidates.pkl"
    result.update(inputs=predictor.forecast_inputs(at).iloc[0].to_dict(), updated_at=now,
                  model_version=path.stat().st_mtime_ns)
    publish(SAVED, json.dumps(result, default=lambda t: t.isoformat(), allow_nan=False))
    try:
        update_context(now)
    except (requests.RequestException, KeyError, ValueError) as exc:
        print("CAMS", type(exc).__name__, flush=True)


if __name__ == "__main__":
    refresh()
