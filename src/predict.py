"""Inference from the station archive, without requiring a future target."""

import joblib
import pandas as pd
from xgboost import DMatrix

from src.features import PROCESSED, build_features
from src.train import MODELS


class Predictor:
    def __init__(self):
        self.model = joblib.load(MODELS / "candidates.pkl")["XGBoost"]
        hourly = pd.read_csv(PROCESSED / "baku_hourly.csv", index_col="time", parse_dates=True)
        features = build_features(hourly)
        self.observations = features.pm25_observed.dropna()
        self.inputs = features[list(self.model.feature_names_in_)].dropna()
        if self.inputs.empty:
            raise ValueError("No complete forecast inputs in baku_hourly.csv")

    def predict(self, time, explain=False):
        row = self.inputs.loc[[time]]
        raw = float(self.model.predict(row)[0])
        result = {
            "forecast_time": time,
            "target_time": time + pd.Timedelta(hours=24),
            "observed_pm25": float(row.pm25_observed.iloc[0]),
            "predicted_pm25": max(0.0, raw),
        }
        if explain:
            values = self.model.get_booster().predict(DMatrix(row), pred_contribs=True)[0]
            result.update(
                raw_prediction=raw,
                base_value=float(values[-1]),
                contributions=dict(zip(row.columns, values[:-1].tolist())),
            )
        return result
