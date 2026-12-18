"""Compare peak-sensitive approaches on validation data only."""

import joblib
import pandas as pd
from sklearn.base import clone
from xgboost import XGBClassifier

from src.features import TARGET
from src.train import MODELS, split_data


def compare():
    train, valid, _ = split_data()
    x, y = train.drop(columns=TARGET), train[TARGET]
    xv, actual = valid.drop(columns=TARGET), valid[TARGET]
    threshold = y.quantile(0.95)
    high = actual >= threshold
    original = joblib.load(MODELS / "candidates.pkl")["XGBoost"]
    base = pd.Series(original.predict(xv).clip(min=0), index=xv.index)
    results = {}

    def record(name, pred):
        err = (actual - pred).abs()
        flagged = pred >= threshold
        results[name] = {
            "MAE": err.mean(),
            "peak_MAE": err[high].mean(),
            "other_MAE": err[~high].mean(),
            "hits": (flagged & high).sum(),
            "false_alarms": (flagged & ~high).sum(),
            "misses": (~flagged & high).sum(),
        }

    record("Original", base)
    for weight in (2, 4):
        model = clone(original)
        model.fit(x, y, sample_weight=1 + (weight - 1) * (y >= threshold))
        record(f"Peak weight x{weight}", model.predict(xv).clip(min=0))

    # Estimate risk from information available at forecast time.
    classifier = XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.05,
                               random_state=42, n_jobs=4)
    classifier.fit(x, (y >= threshold).astype(int))
    risk = classifier.predict_proba(xv)[:, 1]
    peak_level = y[y >= threshold].median()
    for cutoff in (0.10, 0.20, 0.30):
        adjusted = base.mask((risk >= cutoff) & (base < peak_level), peak_level)
        record(f"Risk >= {cutoff:.0%}", adjusted)
    return threshold, pd.DataFrame.from_dict(results, orient="index")


if __name__ == "__main__":
    threshold, scores = compare()
    print("Train P95:", threshold)
    print(scores.round(3).to_string())
    scores.to_csv(MODELS / "peak_validation.csv", index_label="method")
