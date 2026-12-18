"""TreeSHAP for the original XGBoost model and the fixed 2026 test split."""

import joblib
import pandas as pd
from xgboost import DMatrix

from src.features import PROCESSED, TARGET
from src.train import MODELS, split_data


def explain():
    _, _, test = split_data()
    model = joblib.load(MODELS / "candidates.pkl")["XGBoost"]
    x = test.drop(columns=TARGET).rename_axis("forecast_time")
    # The last column is the expected raw output, not a feature.
    values = model.get_booster().predict(DMatrix(x), pred_contribs=True)
    shap = pd.DataFrame(values[:, :-1], columns=x.columns, index=x.index)
    rows = pd.DataFrame(index=x.index)
    rows["target_time"] = x.index + pd.Timedelta(hours=24)
    rows["actual"] = test[TARGET]
    rows["base_value"] = values[:, -1]
    rows["raw_prediction"] = model.predict(x)
    rows["prediction"] = rows.raw_prediction.clip(lower=0)
    rows["absolute_error"] = (rows.actual - rows.prediction).abs()
    # Same descriptive slice as 04_evaluation, never used as a predictor.
    peak = rows.actual >= rows.actual.quantile(.95)
    rows["peak"] = peak
    importance = pd.DataFrame({
        "mean_abs_shap": shap.abs().mean(),
        "peak_mean_abs_shap": shap.loc[peak].abs().mean(),
        "other_mean_abs_shap": shap.loc[~peak].abs().mean(),
        "peak_mean_shap": shap.loc[peak].mean(),
    }).sort_values("mean_abs_shap", ascending=False)
    return x, rows, shap, importance


if __name__ == "__main__":
    x, rows, shap, importance = explain()
    worst = rows.absolute_error.idxmax()
    rows.join(shap.add_prefix("shap_")).to_csv(PROCESSED / "test_shap.csv")
    importance.to_csv(MODELS / "shap_importance.csv", index_label="feature")
    print(importance.head(8).round(3).to_string())
    print(rows.loc[worst])
    print(shap.loc[worst].sort_values(key=abs, ascending=False).head(6))
    print(rows.groupby("peak")[["actual", "prediction", "absolute_error"]].mean())
