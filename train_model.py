"""Train and evaluate models to predict a Pokemon's primary_type from base stats."""

import json
import pickle

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

DATA_PATH = "data/clean_data.csv"
FEATURES = [
    "hp",
    "attack",
    "defense",
    "special-attack",
    "special-defense",
    "speed",
    "height",
    "weight",
]
TARGET = "primary_type"
RANDOM_STATE = 42


def evaluate(model, X_test, y_test, n_classes) -> dict:
    y_pred = model.predict(X_test)
    accuracy = float((y_pred == y_test).mean())
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, labels=range(n_classes), average="macro", zero_division=0
    )
    cm = confusion_matrix(y_test, y_pred, labels=range(n_classes))
    return {
        "accuracy": accuracy,
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1),
        "confusion_matrix": cm.tolist(),
    }


def main() -> None:
    df = pd.read_csv(DATA_PATH)

    X = df[FEATURES].values
    le = LabelEncoder()
    y = le.fit_transform(df[TARGET].values)
    n_classes = len(le.classes_)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    log_reg = LogisticRegression(max_iter=1000)
    log_reg.fit(X_train_scaled, y_train)
    log_reg_results = evaluate(log_reg, X_test_scaled, y_test, n_classes)

    rf = RandomForestClassifier(n_estimators=200, max_depth=12, random_state=RANDOM_STATE)
    rf.fit(X_train_scaled, y_train)
    rf_results = evaluate(rf, X_test_scaled, y_test, n_classes)

    all_model_results = {
        "LogisticRegression": log_reg_results,
        "RandomForestClassifier": rf_results,
    }

    print("=" * 60)
    print("Model comparison")
    print("=" * 60)
    for name, results in all_model_results.items():
        print(
            f"{name}: accuracy={results['accuracy']:.3f} "
            f"macro_precision={results['macro_precision']:.3f} "
            f"macro_recall={results['macro_recall']:.3f} "
            f"macro_f1={results['macro_f1']:.3f}"
        )

    best_model_name = max(all_model_results, key=lambda name: all_model_results[name]["macro_f1"])
    best_model = log_reg if best_model_name == "LogisticRegression" else rf
    print(f"\nBest model by macro F1: {best_model_name}")

    if best_model_name == "RandomForestClassifier":
        feature_importance = dict(zip(FEATURES, best_model.feature_importances_.tolist()))
    else:
        mean_abs_coef = np.abs(best_model.coef_).mean(axis=0)
        feature_importance = dict(zip(FEATURES, mean_abs_coef.tolist()))

    metrics = {
        "all_model_results": all_model_results,
        "best_model": best_model_name,
        "confusion_matrix": all_model_results[best_model_name]["confusion_matrix"],
        "class_labels": le.classes_.tolist(),
        "feature_importance": feature_importance,
        "features": FEATURES,
    }

    with open("model.pkl", "wb") as f:
        pickle.dump(best_model, f)
    with open("scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    with open("label_encoder.pkl", "wb") as f:
        pickle.dump(le, f)
    with open("model_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print("\nSaved model.pkl, scaler.pkl, label_encoder.pkl, model_metrics.json")


if __name__ == "__main__":
    main()
