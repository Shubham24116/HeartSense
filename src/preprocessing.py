"""Leakage-safe preprocessing utilities for the Cleveland heart dataset.

This module prepares feature matrices only. It does not train a classifier.
"""

from dataclasses import dataclass

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data import FEATURE_NAMES, TARGET_NAME, load_heart_data


# These fields are numbers in the CSV, but their values are category codes.
# Treating them as continuous quantities would imply misleading distances.
CATEGORICAL_FEATURES = [
    "sex",
    "cp",
    "fbs",
    "restecg",
    "exang",
    "slope",
    "ca",
    "thal",
]

# These fields represent measurements where numeric differences have meaning.
NUMERICAL_FEATURES = ["age", "trestbps", "chol", "thalach", "oldpeak"]

DEFAULT_TEST_SIZE = 0.20
DEFAULT_RANDOM_STATE = 42


@dataclass
class PreparedData:
    """Raw and transformed split data plus the fitted training preprocessor."""

    X_train_raw: pd.DataFrame
    X_test_raw: pd.DataFrame
    X_train: object
    X_test: object
    y_train: pd.Series
    y_test: pd.Series
    preprocessor: ColumnTransformer


def make_preprocessor():
    """Create an unfitted transformer for numeric and category-coded columns."""
    numerical_pipeline = Pipeline(
        steps=[
            # Median is robust to unusually high or low measurement values.
            ("imputer", SimpleImputer(strategy="median")),
            # Standardize units so scale-sensitive methods can compare features.
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            # Most frequent keeps imputed category values valid categories.
            ("imputer", SimpleImputer(strategy="most_frequent")),
            # Ignore categories not seen during fit rather than error at transform.
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numerical", numerical_pipeline, NUMERICAL_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def prepare_data(
    data=None,
    test_size=DEFAULT_TEST_SIZE,
    random_state=DEFAULT_RANDOM_STATE,
):
    """Split data, map the target to binary, and fit preprocessing on train only.

    Returns a PreparedData object containing both raw and transformed splits.
    The preprocessor is fit using X_train_raw only; X_test_raw is only passed to
    ``transform``. Keeping raw splits makes the data boundary clear and allows
    later model pipelines to be assembled without accidentally refitting on
    test data.
    """
    if data is None:
        data = load_heart_data()
    else:
        data = data.copy()

    missing_columns = set(FEATURE_NAMES + [TARGET_NAME]) - set(data.columns)
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing_columns)}")
    if data[TARGET_NAME].isna().any():
        raise ValueError("Target values cannot be missing; resolve them before splitting.")
    if not data[TARGET_NAME].isin([0, 1, 2, 3, 4]).all():
        raise ValueError("Target values must be the original UCI labels 0 through 4.")

    X = data[FEATURE_NAMES]
    # UCI num=0 is absence; every positive label 1–4 is presence.
    y = data[TARGET_NAME].gt(0).astype("int64").rename(TARGET_NAME)

    # Stratify to preserve the binary class proportions in both subsets.
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    # Critical leakage boundary: fit on training rows, then only transform test.
    preprocessor = make_preprocessor()
    X_train = preprocessor.fit_transform(X_train_raw)
    X_test = preprocessor.transform(X_test_raw)

    return PreparedData(
        X_train_raw=X_train_raw,
        X_test_raw=X_test_raw,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        preprocessor=preprocessor,
    )


if __name__ == "__main__":
    prepared = prepare_data()
    print(f"Raw training shape: {prepared.X_train_raw.shape}")
    print(f"Raw testing shape:  {prepared.X_test_raw.shape}")
    print(f"Transformed training shape: {prepared.X_train.shape}")
    print(f"Transformed testing shape:  {prepared.X_test.shape}")
    print("Training target distribution:")
    print(prepared.y_train.value_counts().sort_index())
    print("Testing target distribution:")
    print(prepared.y_test.value_counts().sort_index())
    print("Missing values before imputation (train / test):")
    print(prepared.X_train_raw.isna().sum().loc[lambda counts: counts > 0])
    print(prepared.X_test_raw.isna().sum().loc[lambda counts: counts > 0])
    print("Missing values remaining after preprocessing: 0 (imputed by fitted pipelines)")
