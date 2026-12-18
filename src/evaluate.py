"""Evaluate the frozen validation winner at a 24-hour horizon."""

import joblib
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from src.features import PROCESSED, TARGET
from src.train import MODELS, split_data


def evaluate():
    train, _, test = split_data()
    model = joblib.load(MODELS / "candidates.pkl")["XGBoost"]
    predictions = pd.DataFrame(index=test.index.rename("forecast_time"))
    predictions["target_time"] = test.index + pd.Timedelta(hours=24)
    predictions["actual"] = test[TARGET]
    predictions["XGBoost"] = model.predict(test.drop(columns=TARGET)).clip(min=0)
    predictions["Persistence"] = test["pm25_observed"]
    predictions["Train median"] = train[TARGET].median()

    actual = predictions["actual"]
    scores = {}
    for name in ("XGBoost", "Persistence", "Train median"):
        pred = predictions[name]
        scores[name] = {
            "MAE": mean_absolute_error(actual, pred),
            "RMSE": root_mean_squared_error(actual, pred),
            "Bias": (pred - actual).mean(),
        }
    predictions["error"] = predictions["XGBoost"] - actual
    predictions["absolute_error"] = predictions["error"].abs()
    return pd.DataFrame.from_dict(scores, orient="index"), predictions


if __name__ == "__main__":
    scores, predictions = evaluate()
    scores.to_csv(MODELS / "test_scores.csv", index_label="model")
    predictions.to_csv(PROCESSED / "test_predictions.csv")
    print(scores.round(3))
    print(predictions.nlargest(3, "absolute_error").to_string())
