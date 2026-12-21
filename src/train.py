"""Build the original candidates and the weather-aware 24-hour model."""

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from xgboost import XGBRegressor

from src.features import PROCESSED, TARGET

MODELS = PROCESSED.parents[1] / "models"
VALID_FROM = pd.Timestamp("2024-07-01", tz="Asia/Baku")
TEST_FROM = pd.Timestamp("2026-01-01", tz="Asia/Baku")


def split_data():
    data = pd.read_csv(PROCESSED / "baku_features.csv", parse_dates=["time"], index_col="time")
    data = data.sort_index().tz_convert("Asia/Baku")
    # A label belongs to the next day. Exclude labels crossing split boundaries.
    label_time = data.index + pd.Timedelta(hours=24)
    train = data[label_time < VALID_FROM]
    valid = data[(data.index >= VALID_FROM) & (label_time < TEST_FROM)]
    test = data[data.index >= TEST_FROM]
    return train, valid, test


def train_models(train, valid):
    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=120, min_samples_leaf=10, random_state=42, n_jobs=4
        ),
        "XGBoost": XGBRegressor(
            n_estimators=150, max_depth=4, learning_rate=0.05,
            objective="reg:absoluteerror", random_state=42, n_jobs=4
        ),
    }
    x_train, y_train = train.drop(columns=TARGET), train[TARGET]
    x_valid = valid.drop(columns=TARGET)
    predictions = pd.DataFrame(index=valid.index)
    predictions["Persistence"] = valid["pm25_observed"]
    predictions["Train median"] = y_train.median()
    for name, model in models.items():
        model.fit(x_train, y_train)
        predictions[name] = model.predict(x_valid).clip(min=0)
    scores = pd.DataFrame({
        name: {"MAE": mean_absolute_error(valid[TARGET], pred),
               "RMSE": root_mean_squared_error(valid[TARGET], pred)}
        for name, pred in predictions.items()
    }).T.sort_values("MAE")
    return models, scores, predictions


if __name__ == "__main__":
    train, valid, test = split_data()
    for part in (train, valid, test):
        print(len(part), part.index.min(), part.index.max())
    models, scores, predictions = train_models(train, valid)
    print(scores.round(3))
    MODELS.mkdir(exist_ok=True)
    joblib.dump(models, MODELS / "candidates.pkl", compress=3)
    scores.to_csv(MODELS / "validation_scores.csv", index_label="model")
    predictions.join(valid[TARGET]).to_csv(PROCESSED / "validation_predictions.csv")

    # The original XGBoost remains the fallback for hours without GFS inputs.
    from src.retrain import compare

    compare()
