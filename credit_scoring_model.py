"""Educational creditworthiness classification baseline.

CSV input must contain annual_income, total_debt, on_time_payments_12m,
late_payments_12m, and a binary target column (1 = creditworthy, 0 = not).
Other columns are treated as additional features. Use --demo to run against
seeded synthetic data instead of a real dataset.

This prototype is not suitable for making real lending decisions without
independent validation, fairness assessment, and applicable compliance review.
"""


import numpy as np
import pandas as pd
import argparse
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

REQUIRED_FEATURES = (
    "annual_income",
    "total_debt",
    "on_time_payments_12m",
    "late_payments_12m",
)

def build_features(data: pd.DataFrame, target: str) -> tuple[pd.DataFrame, pd.Series]:
    """Validate input and add debt, payment-history, and optional utilization features."""
    missing = [column for column in (*REQUIRED_FEATURES, target) if column not in data]
    if missing:
        raise ValueError(f"CSV is missing required columns: {', '.join(missing)}")
    if data[target].isna().any():
        raise ValueError(f"Target column {target!r} contains missing values.")

    y = pd.to_numeric(data[target], errors="raise")
    if set(y.unique()) != {0, 1}:
        raise ValueError(f"Target column {target!r} must contain both 0 and 1.")

    features = data.drop(columns=[target]).copy()
    for column in REQUIRED_FEATURES:
        features[column] = pd.to_numeric(features[column], errors="raise")

    features["debt_to_income"] = (
        features["total_debt"] / features["annual_income"].where(features["annual_income"] > 0)
    )
    payment_count = features["on_time_payments_12m"] + features["late_payments_12m"]
    features["on_time_payment_rate"] = (
        features["on_time_payments_12m"] / payment_count.where(payment_count > 0)
    )

    if {"credit_used", "credit_limit"}.issubset(features.columns):
        features["credit_used"] = pd.to_numeric(features["credit_used"], errors="raise")
        features["credit_limit"] = pd.to_numeric(features["credit_limit"], errors="raise")
        features["credit_utilization"] = (
            features["credit_used"] / features["credit_limit"].where(features["credit_limit"] > 0)
        )

    features = features.replace([np.inf, -np.inf], np.nan)
    if features.shape[1] == 0:
        raise ValueError("No feature columns are available.")
    if y.value_counts().min() < 2:
        raise ValueError("At least two examples of each target class are required.")

    return features, y

def make_preprocessor(features: pd.DataFrame) -> ColumnTransformer:
    numeric = features.select_dtypes(include=["number"]).columns.tolist()
    categorical = features.select_dtypes(exclude=["number"]).columns.tolist()
    transformers = []

    if numeric:
        transformers.append(
            (
                "numeric",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric,
            )
        )
    if categorical:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical,
            )
        )

    return ColumnTransformer(transformers=transformers)

def evaluate_models(features: pd.DataFrame, target: pd.Series) -> None:
    test_count = int(np.ceil(0.25 * len(features)))
    if test_count < 2 or len(features) - test_count < 2:
        raise ValueError("Not enough rows for a stratified train/test split.")

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.25,
        random_state=42,
        stratify=target,
    )
    models = {
        "Logistic Regression": LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=42,
        ),
        "Random Forest": RandomForestClassifier(
            class_weight="balanced",
            n_estimators=200,
            random_state=42,
            n_jobs=-1,
        ),
    }

    for name, classifier in models.items():
        model = Pipeline(
            [
                ("preprocessor", make_preprocessor(x_train)),
                ("classifier", classifier),
            ]
        )
        model.fit(x_train, y_train)
        predictions = model.predict(x_test)
        positive_index = list(model.classes_).index(1)
        probabilities = model.predict_proba(x_test)[:, positive_index]

        print(f"\n{name}")
        print(f"  Accuracy:  {accuracy_score(y_test, predictions):.3f}")
        print(f"  Precision: {precision_score(y_test, predictions, zero_division=0):.3f}")
        print(f"  Recall:    {recall_score(y_test, predictions, zero_division=0):.3f}")
        print(f"  F1-score:  {f1_score(y_test, predictions, zero_division=0):.3f}")
        print(f"  ROC-AUC:   {roc_auc_score(y_test, probabilities):.3f}")
        print("  Confusion matrix (rows=true, columns=predicted; labels 0, 1):")
        print(confusion_matrix(y_test, predictions, labels=[0, 1]))

def make_demo_data(rows: int = 800) -> pd.DataFrame:
    """Create reproducible synthetic records for a smoke test, not real-world evidence."""
    rng = np.random.default_rng(42)
    income = rng.lognormal(mean=10.8, sigma=0.45, size=rows)
    debt_ratio = rng.uniform(0.05, 0.9, size=rows)
    total_debt = income * debt_ratio
    on_time = rng.integers(0, 25, size=rows)
    late = rng.integers(0, 8, size=rows)
    log_odds = 1.8 - 3.0 * debt_ratio + 0.13 * on_time - 0.38 * late
    probability = 1 / (1 + np.exp(-log_odds))

    return pd.DataFrame(
        {
            "annual_income": income.round(2),
            "total_debt": total_debt.round(2),
            "on_time_payments_12m": on_time,
            "late_payments_12m": late,
            "credit_limit": rng.uniform(1000, 30000, size=rows).round(2),
            "credit_used": rng.uniform(0, 25000, size=rows).round(2),
            "creditworthy": rng.binomial(1, probability),
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate baseline credit scoring models.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--csv", help="Path to a labeled CSV dataset.")
    source.add_argument("--demo", action="store_true", help="Run using seeded synthetic data.")
    parser.add_argument("--target", default="creditworthy", help="Binary target column (default: creditworthy).")
    args = parser.parse_args()

    data = make_demo_data() if args.demo else pd.read_csv(args.csv)
    features, target = build_features(data, args.target)
    evaluate_models(features, target)


if __name__ == "__main__":
    main()
