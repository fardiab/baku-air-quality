"""Expanding-window tuning and validation of 24-hour PM2.5 forecasts."""
import joblib
import numpy as np
import pandas as pd
from xgboost import XGBClassifier, XGBRegressor

from src.features import PROCESSED, TARGET
from src.fetch_data import RAW
from src.train import MODELS, VALID_FROM, split_data

DAY = pd.Timedelta(hours=24)


def advanced_features(base):
    raw = pd.read_csv(RAW / "gfs_day1.csv", index_col="time", parse_dates=True)
    # day1 is indexed by valid time; move it back to the forecast origin.
    raw.index -= DAY
    forecast = raw.rename(columns=lambda s: s.replace("_previous_day1", "_fc24"))
    direction = np.deg2rad(forecast.pop("wind_direction_10m_fc24"))
    forecast["north_fc24"] = np.cos(direction)
    forecast["east_fc24"] = np.sin(direction)
    hourly = pd.read_csv(PROCESSED / "baku_hourly.csv", index_col="time", parse_dates=True)
    pm = hourly.pm25_observed.asfreq("h")
    history = pd.DataFrame(index=pm.index)
    for lag in (3, 6):
        history[f"pm25_lag_{lag}h"] = pm.shift(lag)
        history[f"pm25_change_{lag}h"] = pm.diff(lag)
    history["pm25_std_24h"] = pm.rolling(24).std()
    history["pm25_max_24h"] = pm.rolling(24).max()
    history["pm25_mean_6h"] = pm.rolling(6).mean()
    past = base.join(history)
    return {"base": base, "history": past, "gfs": past.join(forecast)}


# feature group, tree depth, boosting rounds, peak weight
GRID = {"Original": ("base", 4, 150, 1), "History": ("history", 4, 150, 1)}
for depth, rounds in [(3, 100), (4, 150), (5, 200)]:
    for weight in (1, 1.5, 2, 3):
        GRID[f"GFS_d{depth}_w{weight}"] = ("gfs", depth, rounds, weight)


def metrics(y, pred, threshold):
    peak = y >= threshold
    flagged = pred >= threshold
    err = (pred - y).abs()
    return dict(MAE=err.mean(), peak_MAE=err[peak].mean(), other_MAE=err[~peak].mean(),
                RMSE=np.sqrt((err ** 2).mean()), hits=(peak & flagged).sum(),
                false_alarms=(~peak & flagged).sum(), peaks=peak.sum())


def run_fold(train, valid, tables, names):
    y = train[TARGET]
    threshold = y.quantile(.95)
    peak = y >= threshold
    predictions = {}
    fitted = {}
    for name in names:
        group, depth, rounds, weight = GRID[name]
        x = tables[group]
        model = XGBRegressor(max_depth=depth, n_estimators=rounds, learning_rate=.05,
                             objective="reg:absoluteerror", random_state=42, n_jobs=4)
        model.fit(x.loc[train.index], y, sample_weight=None if weight == 1 else
                  1 + (weight - 1) * peak.astype(float))
        predictions[name] = model.predict(x.loc[valid.index]).clip(min=0)
        fitted[name] = model
    x = tables["gfs"]
    risk = XGBClassifier(max_depth=3, n_estimators=100, learning_rate=.05,
                         random_state=42, n_jobs=4)
    risk.fit(x.loc[train.index], peak.astype(int))
    predictions["risk"] = risk.predict_proba(x.loc[valid.index])[:, 1]
    fitted["risk"] = risk
    frame = pd.DataFrame(predictions, index=valid.index)
    frame["actual"] = valid[TARGET]
    frame["threshold"] = threshold
    return frame, fitted


def report(frame, names):
    result = {name: metrics(frame.actual, frame[name], frame.threshold) for name in names}
    return pd.DataFrame(result).T


def main():
    train, valid, _ = split_data()
    tables = advanced_features(pd.concat([train, valid]).drop(columns=TARGET))
    bounds = pd.date_range(end=VALID_FROM, periods=4, freq="MS")
    folds = []
    for start, end in zip(bounds, bounds[1:]):
        past = train[train.index + DAY < start]
        future = train[(train.index >= start) & (train.index + DAY < end)]
        frame, _ = run_fold(past, future, tables, GRID)
        print(start.date(), len(past), len(future), frame.threshold.iloc[0], flush=True)
        folds.append(frame)
    cv = pd.concat(folds)
    scores = report(cv, GRID)
    # Equal relative weight for typical error and peak error.
    cols = ["MAE", "peak_MAE"]
    scores["objective"] = scores[cols].div(scores.loc["Original", cols]).mean(axis=1)
    eligible = scores.drop(index="Original")
    better = eligible[(eligible[cols] < scores.loc["Original", cols]).all(axis=1)]
    choice = (better if not better.empty else eligible).objective.idxmin()
    print(scores.round(3).to_string(), flush=True)
    scores.to_csv(MODELS / "improvement_cv.csv", index_label="model")
    names = list(dict.fromkeys(["Original", "History", "GFS_d4_w1", choice]))
    frame, fitted = run_fold(train, valid, tables, names)
    results = report(frame, names)
    print("CV choice:", choice, results.round(3).to_string(), sep="\n")
    results.to_csv(MODELS / "improvement_validation.csv", index_label="model")
    frame.to_csv(PROCESSED / "improvement_predictions.csv")
    cv.to_csv(PROCESSED / "improvement_cv_predictions.csv")
    alerts = []
    for cutoff in (.1, .2, .3):
        flag = frame.risk >= cutoff
        high = frame.actual >= frame.threshold
        hits = (flag & high).sum()
        alerts.append(dict(cutoff=cutoff, hits=hits, false_alarms=(flag & ~high).sum(),
                           recall=hits / high.sum(), precision=hits / max(1, flag.sum())))
    alerts = pd.DataFrame(alerts)
    print(alerts.round(3))
    alerts.to_csv(MODELS / "peak_alerts.csv", index=False)
    joblib.dump(dict(name=choice, model=fitted[choice], gfs_reference=fitted["GFS_d4_w1"],
                     risk=fitted["risk"],
                     threshold=frame.threshold.iloc[0]), MODELS / "peak_candidate.pkl")


if __name__ == "__main__":
    main()
