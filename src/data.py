"""Load and validate the processed Cleveland heart disease dataset."""

from pathlib import Path

import pandas as pd


# These names follow the field definitions in the UCI documentation.
FEATURE_NAMES = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
]
TARGET_NAME = "num"
COLUMN_NAMES = FEATURE_NAMES + [TARGET_NAME]

UCI_DATA_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "heart-disease/processed.cleveland.data"
)


def load_heart_data(data_path=None):
    """Read the local UCI CSV, converting its '?' missing-value markers to NaN.

    By default, the CSV is expected at data/processed.cleveland.data in the
    project root. Pass a Path or string to load it from another location.
    """
    project_root = Path(__file__).resolve().parents[1]
    csv_path = Path(data_path) if data_path else project_root / "data" / "processed.cleveland.data"

    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {csv_path}\n"
            f"Download it from {UCI_DATA_URL} and save it at that path."
        )

    data = pd.read_csv(
        csv_path,
        header=None,
        names=COLUMN_NAMES,
        na_values="?",
        skipinitialspace=True,
    )

    # Convert every field to a numeric dtype; bad values become NaN and are
    # caught by the validation checks below (or reported as missing values).
    for column in COLUMN_NAMES:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    if data.empty:
        raise ValueError("The dataset is empty.")
    if list(data.columns) != COLUMN_NAMES:
        raise ValueError("The dataset columns do not match the expected UCI schema.")

    observed_targets = set(data[TARGET_NAME].dropna().unique())
    if not observed_targets.issubset({0, 1, 2, 3, 4}):
        raise ValueError(f"Unexpected target values: {sorted(observed_targets)}")

    return data


if __name__ == "__main__":
    heart_df = load_heart_data()
    print(f"Loaded {len(heart_df)} rows and {len(heart_df.columns)} columns.")
    print("Missing values by column:")
    print(heart_df.isna().sum())
    print("\nRaw target distribution (0 = absence, 1–4 = presence severity):")
    print(heart_df[TARGET_NAME].value_counts(dropna=False).sort_index())
