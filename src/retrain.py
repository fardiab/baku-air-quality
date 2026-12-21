"""Fixed 8-week comparison. Dates refer to target times in Baku."""
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone

from src.features import training_table, PROCESSED, TARGET
from src.fetch_data import RAW, ZONE
from src.fetch_forecasts import fetch, fetch_2026, forecast_inputs
from src.predict import read_hourly, MODELS, WEATHER_MODEL, WEATHER_FROM

DAY = pd.Timedelta(days=1)
START = WEATHER_FROM + DAY
END = START + pd.Timedelta(weeks=8)
PEAK = 56  # original training P95, fixed before this comparison
OUT = PROCESSED / "retrain"


def weather_history(hourly):
    rows = []
    for year in range(2022, 2027):
        a = hourly.loc[f"{year}-10-23":f"{year}-12-17"]
        w = a.wind_speed_10m
        turn = ((a.wind_direction_10m.diff() + 180) % 360 - 180).abs()
        rows.append(dict(year=year, temp=a.temperature_2m.mean(), wind=w.mean(),
                         calm_pct=100 * (w < 10).mean(), mean_turn=turn.mean(),
                         speed_change=w.diff().abs().mean(), observed=a.pm25_observed.count()))
    return pd.DataFrame(rows).set_index("year")


def forecast_weather():
    if not (RAW / "gfs_day1.csv").exists():
        fetch()
    if not (RAW / "gfs_2026.csv").exists():
        fetch_2026()
    gfs = pd.concat([pd.read_csv(RAW / name, index_col="time", parse_dates=True)
                     for name in ("gfs_day1.csv", "gfs_2026.csv")])
    return forecast_inputs(gfs)


def compare():
    OUT.mkdir(exist_ok=True)
    hourly = read_hourly()
    weather_history(hourly).to_csv(OUT / "weather.csv")
    data = training_table(hourly.loc[hourly.index < END])
    y = data.pop(TARGET)
    # Freeze the model before the first prediction is issued on October 22.
    train = data.index + DAY < WEATHER_FROM
    holdout = data.index + DAY >= START
    print("Train", train.sum(), "last label", data.index[train][-1] + DAY)
    print("Evaluation", holdout.sum(), "of", (END-START)//pd.Timedelta(hours=1))
    original = joblib.load(MODELS / "candidates.pkl")["XGBoost"]
    out = pd.DataFrame({"actual": y[holdout], "Persistence": data.pm25_observed[holdout]})
    out["Original"] = original.predict(data.loc[holdout]).clip(min=0)
    candidates = {}
    weather = forecast_weather()
    for name, x in [("Retrained", data), ("Weather", data.join(weather))]:
        model = clone(original).fit(x.loc[train], y.loc[train])
        out[name] = model.predict(x.loc[holdout]).clip(min=0)
        candidates[name] = model
    temp = WEATHER_MODEL.with_suffix(".pkl.tmp")
    joblib.dump(candidates, temp, compress=3)
    temp.replace(WEATHER_MODEL)
    out.index = (out.index + DAY).rename("target_time")
    errors = out.drop(columns="actual").sub(out.actual, axis=0)
    high = out.actual >= PEAK
    metrics = pd.DataFrame({"MAE": errors.abs().mean(), "RMSE": (errors**2).mean()**.5,
                            "peak_MAE": errors[high].abs().mean(),
                            "other_MAE": errors[~high].abs().mean(),
                            "hits": (out[high][errors.columns] >= PEAK).sum(),
                            "false_alarms": (out[~high][errors.columns] >= PEAK).sum()})
    print("Peak hours", high.sum(), "on", out.index[high].normalize().nunique(), "days")
    print(metrics.round(3))
    metrics.to_csv(OUT / "metrics.csv")
    out.to_csv(OUT / "predictions.csv")
    # Weather at target time is used only for retrospective error analysis.
    a = hourly.loc[out.index]
    before = hourly.loc[out.index - DAY].set_axis(out.index)
    turn = ((a.wind_direction_10m - before.wind_direction_10m + 180) % 360 - 180).abs()
    groups = {
        "week": (out.index - START).days // 7 + 1,
        "speed": pd.cut(a.wind_speed_10m, [0,10,20,np.inf], right=False),
        "temperature": pd.cut(a.temperature_2m, [-np.inf, 5, 10, 15, np.inf], right=False),
        "direction": ((a.wind_direction_10m + 22.5) % 360 // 45).map(
            dict(enumerate(["N","NE","E","SE","S","SW","W","NW"]))).where(a.wind_speed_10m > 0, "calm"),
        "turn_24h": pd.cut(turn, [0,45,90,181], right=False),
        "wind_change": pd.cut(a.wind_speed_10m - before.wind_speed_10m, [-np.inf,-10,10,np.inf],right=False)
    }
    for name, key in groups.items():
        by = errors.abs().groupby(key, observed=True)
        table = by.mean()
        table["hours"] = by.size()
        table["actual"] = out.actual.groupby(key, observed=True).mean()
        print(name, table.round(2).to_string(), sep="\n")
        table.to_csv(OUT / f"{name}.csv", index_label=name)


if __name__ == "__main__":
    compare()
