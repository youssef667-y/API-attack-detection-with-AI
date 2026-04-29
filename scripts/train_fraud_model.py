"""
Train a baseline fraud detector from the IEEE-CIS fraud dataset.
Usage:
    python scripts/train_fraud_model.py
"""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


DATA_DIR = Path("ieee-fraud-detection")
TRAIN_TRANSACTION = DATA_DIR / "train_transaction.csv"
TRAIN_IDENTITY = DATA_DIR / "train_identity.csv"
MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "ieee_fraud_detector.joblib"

TRANSACTION_FEATURES = [
    "TransactionAmt",
    "ProductCD",
    "card4",
    "card6",
    "addr1",
    "addr2",
    "P_emaildomain",
    "R_emaildomain",
    "dist1",
]

IDENTITY_FEATURES = [
    "DeviceType",
    "DeviceInfo",
    "id_30",
    "id_31",
    "id_33",
]

NUMERIC_FEATURES = [
    "TransactionAmt",
    "addr1",
    "addr2",
    "dist1",
]

CATEGORICAL_FEATURES = [
    "ProductCD",
    "card4",
    "card6",
    "P_emaildomain",
    "R_emaildomain",
    "DeviceType",
    "DeviceInfo",
    "id_30",
    "id_31",
    "id_33",
]

ALL_FEATURES = TRANSACTION_FEATURES + IDENTITY_FEATURES


def load_dataset() -> pd.DataFrame:
    if not TRAIN_TRANSACTION.exists() or not TRAIN_IDENTITY.exists():
        raise FileNotFoundError(
            "IEEE fraud dataset files are missing. "
            "Expected train_transaction.csv and train_identity.csv in ieee-fraud-detection/."
        )

    transaction_df = pd.read_csv(
        TRAIN_TRANSACTION,
        usecols=["TransactionID", "isFraud"] + TRANSACTION_FEATURES,
    )
    identity_df = pd.read_csv(
        TRAIN_IDENTITY,
        usecols=["TransactionID"] + IDENTITY_FEATURES,
    )

    merged_df = transaction_df.merge(identity_df, on="TransactionID", how="left")
    return merged_df


def build_pipeline() -> Pipeline:
    numeric_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )

    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        [
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )

    return Pipeline(
        [
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=3000, class_weight="balanced")),
        ]
    )


def main() -> None:
    print("Loading IEEE fraud dataset...")
    df = load_dataset()

    X = df[ALL_FEATURES]
    y = df["isFraud"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42,
    )

    print("Training fraud model...")
    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    print("Evaluating fraud model...")
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    print(classification_report(y_test, y_pred, digits=4))
    print(f"ROC-AUC: {roc_auc_score(y_test, y_prob):.4f}")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    print(f"[OK] Fraud model saved: {MODEL_PATH}")


if __name__ == "__main__":
    main()
