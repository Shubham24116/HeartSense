"""Compare baseline classifiers for the educational Cleveland dataset.

Each estimator is wrapped with a fresh preprocessing pipeline. During
cross-validation, preprocessing is refit inside every training fold. The held-
out test set is not used for model choice: mean validation F1 selects the
candidate, and only that selected model is evaluated on the test set.

Beginner guide to the algorithms:
* Logistic Regression learns a weighted combination of features for a binary
  classification boundary. It is a useful, relatively simple baseline.
* A Decision Tree learns a sequence of feature-based questions. It is easy to
  explain but can overfit if it grows too complex.
* A Random Forest averages many trees trained on varied samples/features. This
  can be more stable than relying on one tree.
* K-Nearest Neighbors classifies a row based on the labels of nearby training
  rows. Scaling numerical fields is especially important for this method.

Metrics:
* Accuracy: fraction of predictions that are correct overall.
* Precision: among predicted positive cases, fraction that are positive.
* Recall: among actual positive cases, fraction found by the model.
* F1: harmonic mean of precision and recall; used here to select a model.
* ROC-AUC: how well score rankings separate the two classes across thresholds.

These metrics describe this small historical dataset and split only. They do
not establish clinical reliability or make the system a diagnostic tool.
"""

from pathlib import Path

import joblib
import matplotlib

# A non-interactive backend lets the script save plots on servers and laptops.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    ConfusionMatrixDisplay,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    RocCurveDisplay,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.data import FEATURE_NAMES, TARGET_NAME, load_heart_data
from src.preprocessing import (
    DEFAULT_RANDOM_STATE,
    DEFAULT_TEST_SIZE,
    make_preprocessor,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports"


def make_model_pipelines(random_state=DEFAULT_RANDOM_STATE):
    """Build a distinct preprocessing-plus-classifier pipeline per algorithm."""
    classifiers = {
        "Logistic Regression": LogisticRegression(
            max_iter=2_000,
            random_state=random_state,
        ),
        "Decision Tree": DecisionTreeClassifier(random_state=random_state),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            random_state=random_state,
            n_jobs=-1,
        ),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
    }

    # Because preprocessing is inside each pipeline, cross-validation fits
    # imputers, encoders, and scaling only on each fold's training partition.
    return {
        name: Pipeline(
            steps=[
                ("preprocessing", make_preprocessor()),
                ("classifier", classifier),
            ]
        )
        for name, classifier in classifiers.items()
    }


def make_train_test_split(data=None, test_size=DEFAULT_TEST_SIZE, random_state=DEFAULT_RANDOM_STATE):
    """Return raw feature splits and binary labels without fitting transforms."""
    if data is None:
        data = load_heart_data()
    else:
        data = data.copy()

    if data[TARGET_NAME].isna().any():
        raise ValueError("Target values cannot be missing.")
    if not data[TARGET_NAME].isin([0, 1, 2, 3, 4]).all():
        raise ValueError("Expected original target labels 0 through 4.")

    X = data[FEATURE_NAMES]
    # Original UCI label 0 is absence; 1–4 are mapped to presence.
    y = data[TARGET_NAME].gt(0).astype("int64").rename(TARGET_NAME)
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )


def run_training(random_state=DEFAULT_RANDOM_STATE, test_size=DEFAULT_TEST_SIZE):
    """Cross-validate candidates, select by F1, then evaluate on test once."""
    MODEL_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)

    X_train, X_test, y_train, y_test = make_train_test_split(
        random_state=random_state,
        test_size=test_size,
    )

    # Five stratified folds preserve class proportions in each validation fold.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }

    pipelines = make_model_pipelines(random_state=random_state)
    cv_records = []
    for name, pipeline in pipelines.items():
        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=1,
            error_score="raise",
        )
        record = {"model": name}
        for metric in scoring:
            fold_scores = scores[f"test_{metric}"]
            record[f"{metric}_mean"] = fold_scores.mean()
            record[f"{metric}_std"] = fold_scores.std(ddof=1)
        cv_records.append(record)

    cv_results = pd.DataFrame(cv_records).sort_values(
        ["f1_mean", "roc_auc_mean"], ascending=False
    ).reset_index(drop=True)
    # Selection is based only on training-set cross-validation results.
    best_name = cv_results.iloc[0]["model"]

    # Fit every candidate on the complete training partition for saved,
    # reproducible model artifacts. This does not use the held-out test rows.
    fitted_models = {}
    for name, pipeline in pipelines.items():
        pipeline.fit(X_train, y_train)
        fitted_models[name] = pipeline

    selected_model = fitted_models[best_name]

    # The test partition is touched only after CV model selection and fitting.
    y_pred = selected_model.predict(X_test)
    y_score = selected_model.predict_proba(X_test)[:, 1]
    test_metrics = {
        "selected_model": best_name,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_score),
    }

    # Store test predictions to make the evaluation traceable.
    test_predictions = pd.DataFrame(
        {
            "row_index": X_test.index,
            "actual": y_test.to_numpy(),
            "predicted": y_pred,
            "positive_class_score": y_score,
        }
    )

    cv_path = REPORT_DIR / "cross_validation_results.csv"
    test_metrics_path = REPORT_DIR / "test_metrics.csv"
    predictions_path = REPORT_DIR / "test_predictions.csv"
    cv_results.to_csv(cv_path, index=False)
    pd.DataFrame([test_metrics]).to_csv(test_metrics_path, index=False)
    test_predictions.to_csv(predictions_path, index=False)

    # Confusion matrix and ROC curve are for the selected model only; candidate
    # models are not compared on test data.
    matrix = confusion_matrix(y_test, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=["Class 0", "Class 1"],
    ).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Test confusion matrix: {best_name}")
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "test_confusion_matrix.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    RocCurveDisplay.from_predictions(y_test, y_score, ax=ax, name=best_name)
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random ranking")
    ax.set_title(f"Test ROC curve: {best_name}")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "test_roc_curve.png", dpi=160)
    plt.close(fig)

    model_path = MODEL_DIR / "heart_disease_models.joblib"
    joblib.dump(
        {
            "selected_model_name": best_name,
            "selected_model": selected_model,
            "models": fitted_models,
            "feature_names": FEATURE_NAMES,
            "target_name": TARGET_NAME,
            "target_mapping": {0: 0, "1-4": 1},
            "random_state": random_state,
            "test_size": test_size,
        },
        model_path,
    )

    return {
        "cv_results": cv_results,
        "test_metrics": test_metrics,
        "confusion_matrix": matrix,
        "paths": {
            "model": model_path,
            "cross_validation": cv_path,
            "test_metrics": test_metrics_path,
            "test_predictions": predictions_path,
            "confusion_matrix_plot": REPORT_DIR / "test_confusion_matrix.png",
            "roc_plot": REPORT_DIR / "test_roc_curve.png",
        },
        "split_sizes": (len(X_train), len(X_test)),
        "class_counts": {
            "train": y_train.value_counts().sort_index().to_dict(),
            "test": y_test.value_counts().sort_index().to_dict(),
        },
    }


if __name__ == "__main__":
    results = run_training()
    print("Stratified training cross-validation (mean ± standard deviation):")
    printable_cv = results["cv_results"][["model"]].copy()
    for metric in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
        printable_cv[metric] = results["cv_results"].apply(
            lambda row: f"{row[f'{metric}_mean']:.3f} ± {row[f'{metric}_std']:.3f}",
            axis=1,
        )
    print(printable_cv.to_string(index=False))
    print(f"\nSelected by CV F1: {results['test_metrics']['selected_model']}")
    print("Held-out test metrics for selected model only:")
    for name, value in results["test_metrics"].items():
        if name != "selected_model":
            print(f"  {name}: {value:.3f}")
    print("Confusion matrix (rows=actual [0, 1], columns=predicted [0, 1]):")
    print(results["confusion_matrix"])
    print("\nSaved files:")
    for label, path in results["paths"].items():
        print(f"  {label}: {path}")
