"""Inference from the station archive, without requiring a future target."""

import json
from functools import lru_cache

import joblib
import pandas as pd
from xgboost import DMatrix

from src.features import PROCESSED, build_features
from src.fetch_forecasts import EXTRA, GFS, forecast_inputs
from src.train import MODELS

LIVE = PROCESSED / "hourly_updates.csv"
SAVED = PROCESSED / "latest_forecast.json"
WEATHER_MODEL = MODELS / "october_candidates.pkl"
WEATHER_FROM = pd.Timestamp("2026-10-22", tz="Asia/Baku")


def read_hourly():
    base = pd.read_csv(PROCESSED / "baku_hourly.csv", index_col="time", parse_dates=True)
    if LIVE.exists():
        updates = pd.read_csv(LIVE, index_col="time", parse_dates=True)
        base = updates.combine_first(base)
    return base.sort_index().tz_convert("Asia/Baku")


@lru_cache(maxsize=1)
def _load(version):
    return Predictor()


def current_predictor():
    return _load(tuple(p.stat().st_mtime_ns if p.exists() else 0 for p in
                       (LIVE, SAVED, PROCESSED / "baku_hourly.csv", MODELS / "candidates.pkl",
                        WEATHER_MODEL, GFS, EXTRA)))


def freshness(time):
    age = pd.Timestamp.now(tz="Asia/Baku") - time
    if age >= pd.Timedelta(hours=24):
        return "Bu məlumat 24 saatdan köhnədir. Proqnoz müddəti bitib."
    if age >= pd.Timedelta(hours=2):
        return f"Məlumat {int(age.total_seconds() // 3600)} saat gecikir."
    return ""


class Predictor:
    def __init__(self, hourly=None):
        self.model = joblib.load(MODELS / "candidates.pkl")["XGBoost"]
        self.saved = None
        if hourly is None:
            hourly = read_hourly()
            if SAVED.exists():
                saved = json.loads(SAVED.read_text())
                path = WEATHER_MODEL if saved.get("model") == "XGBoost + GFS" else MODELS / "candidates.pkl"
                if path.exists() and saved["model_version"] == path.stat().st_mtime_ns:
                    self.saved = saved
        features = build_features(hourly)
        self.conditions = hourly[["pm25_observed", "wind_speed_10m", "wind_direction_10m",
                                  "relative_humidity_2m", "temperature_2m", "precipitation"]]
        self.observations = features.pm25_observed.dropna()
        self.inputs = features[list(self.model.feature_names_in_)].dropna()
        self.weather_inputs = pd.DataFrame()
        files = [p for p in (GFS, EXTRA) if p.exists()]
        if WEATHER_MODEL.exists() and files:
            self.weather_model = joblib.load(WEATHER_MODEL)["Weather"]
            forecasts = pd.concat([pd.read_csv(p, index_col="time", parse_dates=True) for p in files])
            forecasts = forecasts[~forecasts.index.duplicated(keep="last")]
            # Use the new model only after its training period.
            eligible = self.inputs.loc[WEATHER_FROM:]
            self.weather_inputs = eligible.join(forecast_inputs(forecasts)).dropna()
        if self.inputs.empty:
            raise ValueError("No complete forecast inputs in baku_hourly.csv")

    def forecast_inputs(self, time):
        if time in self.weather_inputs.index:
            return self.weather_inputs.loc[[time]]
        return self.inputs.loc[[time]]

    def predict(self, time, explain=False):
        use_weather = time in self.weather_inputs.index
        model = self.weather_model if use_weather else self.model
        name = "XGBoost + GFS" if use_weather else "XGBoost"
        row = self.forecast_inputs(time)
        if (self.saved and self.saved.get("model") == name
                and self.saved["forecast_time"] == time.isoformat()):
            saved = self.saved
            if row.iloc[0].to_dict() == saved["inputs"]:
                result = {"model": name, "forecast_time": time, "target_time": pd.Timestamp(saved["target_time"]),
                          "observed_pm25": saved["observed_pm25"], "predicted_pm25": saved["predicted_pm25"]}
                if explain:
                    result.update({k: saved[k] for k in ("contributions", "base_value", "raw_prediction")})
                return result
        raw = float(model.predict(row)[0])
        result = {
            "model": name,
            "forecast_time": time,
            "target_time": time + pd.Timedelta(hours=24),
            "observed_pm25": float(row.pm25_observed.iloc[0]),
            "predicted_pm25": max(0.0, raw),
        }
        if explain:
            values = model.get_booster().predict(DMatrix(row), pred_contribs=True)[0]
            result.update(
                raw_prediction=raw,
                base_value=float(values[-1]),
                contributions=dict(zip(row.columns, values[:-1].tolist())),
            )
        return result
