"""Train the six-class CatBoost model and save its test results."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from Code.Reading_file import load_data, train_test, validation_mask

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
FEATURES = ["month", "day", "airline", "origin", "dest", "dep minutes", "distance"]
CAT_FEATURES = ["airline", "origin", "dest"]
LABELS = ["< 5 min", "5–<10 min", "10–<15 min", "15–<30 min", "30–<60 min", "≥ 60 min"]
BINS = [-np.inf, 5, 10, 15, 30, 60, np.inf]


def prepare_features(df):
    data = df.copy()
    data["dep minutes"] = ((data["dep time"] // 100) * 60 + data["dep time"] % 100) % 1440
    for col in CAT_FEATURES:
        data[col] = data[col].astype(str).astype(object)
    return data[FEATURES]


def delay_groups(df):
    return pd.cut(df["arr delay"], bins=BINS, labels=LABELS, right=False).astype(str).astype(object)


def metrics(y, pred):
    return {
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, labels=LABELS, average="macro", zero_division=0),
    }


def train_model():
    df = load_data()
    X, y = prepare_features(df), delay_groups(df)
    train, test = train_test(df)
    val = validation_mask(df)
    if not (train.any() and val.any() and test.any()):
        raise ValueError(
            "Annual data with training (Jan–Sep), validation (Oct) and test (Nov–Dec) required."
        )

    model = CatBoostClassifier(
        iterations=200,
        depth=6,
        learning_rate=0.1,
        random_seed=42,
        verbose=25,
        thread_count=4,
        cat_features=CAT_FEATURES,
        allow_writing_files=False,
    )
    model.fit(
        X.loc[train],
        y.loc[train],
        eval_set=(X.loc[val], y.loc[val]),
        early_stopping_rounds=30,
        use_best_model=True,
    )

    # CatBoost sorts class labels internally. Select risk columns by their names.
    risk_cols = [list(model.classes_).index(label) for label in LABELS[3:]]
    truth = y.loc[test]
    pred = model.predict(X.loc[test]).flatten()
    risk = model.predict_proba(X.loc[test])[:, risk_cols].sum(axis=1)
    late = df.loc[test, "arr delay"].ge(15).astype(int)

    # Choose the warning threshold on validation data, never on test data.
    val_risk = model.predict_proba(X.loc[val])[:, risk_cols].sum(axis=1)
    val_late = df.loc[val, "arr delay"].ge(15).astype(int)
    thresholds = np.arange(10, 61) / 100
    threshold = float(
        max(thresholds, key=lambda t: f1_score(val_late, val_risk >= t, zero_division=0))
    )
    warning = risk >= threshold
    binary = {
        "threshold": threshold,
        "precision": precision_score(late, warning, zero_division=0),
        "recall": recall_score(late, warning, zero_division=0),
        "f1": f1_score(late, warning, zero_division=0),
        "accuracy": accuracy_score(late, warning),
        "warnings": int(warning.sum()),
    }

    majority = y.loc[train].mode().iloc[0]
    baseline = np.repeat(majority, len(truth))
    base_risk = float(df.loc[train, "arr delay"].ge(15).mean())
    matrix = confusion_matrix(truth, pred, labels=LABELS)
    counts = matrix.sum(axis=1)
    recalls = np.divide(
        matrix.diagonal(), counts, out=np.zeros(len(LABELS), dtype=float), where=counts != 0
    )
    report = {
        "train_count": int(train.sum()),
        "val_count": int(val.sum()),
        "test_count": int(test.sum()),
        "total_count": len(df),
        "baseline_class": majority,
        "baseline": metrics(truth, baseline),
        "model": metrics(truth, pred),
        "test_late_rate": float(late.mean()),
        "train_late_rate": base_risk,
        "average_precision": average_precision_score(late, risk),
        "brier": brier_score_loss(late, risk),
        "baseline_brier": brier_score_loss(late, np.repeat(base_risk, len(late))),
        "confusion": matrix.tolist(),
        "class_counts": counts.tolist(),
        "pred_counts": matrix.sum(axis=0).tolist(),
        "recall": recalls.tolist(),
        "importance": dict(zip(FEATURES, model.get_feature_importance().tolist())),
        "iterations": model.tree_count_,
        "binary": binary,
    }
    MODEL_DIR.mkdir(exist_ok=True)
    model.save_model(str(MODEL_DIR / "delay.cbm"))
    (MODEL_DIR / "metrics.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return model, report


if __name__ == "__main__":
    train_model()
