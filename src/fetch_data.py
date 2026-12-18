"""Download Baku station observations and Open-Meteo model data."""

import gzip
import threading
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
ARCHIVE = "https://openaq-data-archive.s3.amazonaws.com/"
STATION = 353013
ZONE = "Asia/Baku"
START = pd.Timestamp("2022-06-23", tz=ZONE)
END = pd.Timestamp("2026-12-14", tz=ZONE)
LOCAL = threading.local()


def get(url, **params):
    if not hasattr(LOCAL, "session"):
        LOCAL.session = requests.Session()
        retries = Retry(total=4, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])
        LOCAL.session.mount("https://", HTTPAdapter(max_retries=retries))
    response = LOCAL.session.get(url, params=params, timeout=(10, 60))
    response.raise_for_status()
    return response


def save(frame, name):
    path = RAW / name
    temp = path.with_suffix(".tmp")
    frame.to_csv(temp, index=False)
    temp.replace(path)
    print(name, len(frame), "rows", frame.time.min(), frame.time.max(), flush=True)
    print("Missing values:", frame.isna().sum().to_dict(), flush=True)


def fetch_meteo(url, fields, name):
    result = get(url, latitude=40.386992, longitude=49.842946,
                 timezone=ZONE, start_date=START.date(), end_date=END.date(),
                 hourly=fields).json()
    frame = pd.DataFrame(result["hourly"])
    frame["time"] = pd.to_datetime(frame.time).dt.tz_localize(ZONE)
    save(frame, name)


def station_keys():
    # List only existing days. Each yearly prefix fits in one S3 page.
    for year in range(START.year, END.year + 1):
        prefix = f"records/csv.gz/locationid={STATION}/year={year}/"
        root = ET.fromstring(get(ARCHIVE, **{"list-type": 2, "prefix": prefix}).content)
        if root.findtext("{*}IsTruncated") == "true":
            raise ValueError(f"Incomplete archive listing for {year}")
        for item in root.findall(".//{*}Key"):
            if item.text.endswith(".csv.gz"):
                yield item.text


def station_day(key):
    # Cache the original files so interrupted downloads can resume.
    path = RAW / "openaq" / Path(key).name
    content = path.read_bytes() if path.exists() else get(ARCHIVE + key).content
    frame = pd.read_csv(BytesIO(gzip.decompress(content)))
    if not path.exists():
        temp = path.with_suffix(".tmp")
        temp.write_bytes(content)
        temp.replace(path)
    return frame


def fetch_station():
    (RAW / "openaq").mkdir(exist_ok=True)
    keys = list(station_keys())
    print("OpenAQ files:", len(keys), flush=True)
    frames = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i, frame in enumerate(pool.map(station_day, keys), 1):
            frames.append(frame)
            if i % 100 == 0:
                print("Downloaded", i, flush=True)
    data = pd.concat(frames, ignore_index=True)
    data["time"] = pd.to_datetime(data.datetime, utc=True).dt.tz_convert(ZONE)
    mask = ((data.location_id == STATION) & (data.parameter == "pm25")
            & (data.time >= START) & (data.time < END + pd.Timedelta(days=1)))
    observed = data.loc[mask].sort_values("time")
    if observed.empty:
        raise ValueError("No station observations found")
    print("Distinct timestamps:", observed.time.nunique(),
          "Negative readings:", (observed.value < 0).sum())
    save(observed.drop(columns="datetime"), "openaq_pm25.csv")


if __name__ == "__main__":
    RAW.mkdir(parents=True, exist_ok=True)
    fetch_meteo("https://archive-api.open-meteo.com/v1/archive",
                "temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m,precipitation",
                "weather.csv")
    fetch_meteo("https://air-quality-api.open-meteo.com/v1/air-quality",
                "pm2_5,pm10", "air_quality.csv")
    fetch_station()
