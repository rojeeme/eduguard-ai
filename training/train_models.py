"""Train, evaluate, audit, and export both honest EduGuard AI stages."""

from __future__ import annotations

import argparse
import json
import re
import warnings
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from training.download_data import DEFAULT_OUTPUT, download, profile
    from training.fairness_audit import AGE_COLUMN, GENDER_COLUMN, audit_fairness
except ModuleNotFoundError:  # Direct execution: python training/train_models.py
    from download_data import DEFAULT_OUTPUT, download, profile
    from fairness_audit import AGE_COLUMN, GENDER_COLUMN, audit_fairness


SEED = 42
TARGET = "Target"
CLASSES = ["Dropout", "Enrolled", "Graduate"]
SENSITIVE_REQUESTED = [
    "Gender",
    "Nacionality",
    "Marital Status",
    "Age at enrollment",
]
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
FIGURES_DIR = MODELS_DIR / "figures"


def normalize_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", name.lower()).strip()


def resolve_column(columns: list[str], requested: str) -> str:
    lookup = {normalize_name(column): column for column in columns}
    key = normalize_name(requested)
    if key not in lookup:
        raise KeyError(f"Required column {requested!r} not found")
    return lookup[key]


def is_semester(column: str, semester: str) -> bool:
    normalized = normalize_name(column)
    return bool(re.search(rf"\b{semester}\s+sem(?:ester)?\b", normalized))


def stage_features(columns: list[str]) -> tuple[dict[str, list[str]], dict[str, str]]:
    sensitive = {
        requested: resolve_column(columns, requested)
        for requested in SENSITIVE_REQUESTED
    }
    excluded = set(sensitive.values()) | {TARGET}
    ordinary = [column for column in columns if column not in excluded]
    stages = {
        "enrolment": [
            column
            for column in ordinary
            if not is_semester(column, "1st") and not is_semester(column, "2nd")
        ],
        "first_semester": [
            column for column in ordinary if not is_semester(column, "2nd")
        ],
    }
    if any(is_semester(column, "1st") for column in stages["enrolment"]):
        raise AssertionError("Enrolment stage leaked first-semester data")
    if any(is_semester(column, "2nd") for column in stages["first_semester"]):
        raise AssertionError("First-semester stage leaked second-semester data")
    return stages, sensitive


def make_estimator(model_name: str, features: list[str]) -> Pipeline:
    scale = model_name == "logistic_regression"
    numeric_steps: list[tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy="median"))
    ]
    if scale:
        numeric_steps.append(("scaler", StandardScaler()))
    preprocessing = ColumnTransformer(
        [("numeric", Pipeline(numeric_steps), features)],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    if model_name == "logistic_regression":
        classifier = LogisticRegression(
            class_weight="balanced",
            max_iter=3000,
            random_state=SEED,
        )
    elif model_name == "random_forest":
        classifier = RandomForestClassifier(
            n_estimators=120,
            max_depth=12,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=SEED,
        )
    elif model_name == "hist_gradient_boosting":
        classifier = HistGradientBoostingClassifier(
            learning_rate=0.07,
            max_iter=250,
            max_leaf_nodes=31,
            l2_regularization=0.1,
            class_weight="balanced",
            random_state=SEED,
        )
    else:
        raise ValueError(model_name)
    return Pipeline([("preprocess", preprocessing), ("classifier", classifier)])


def calibrated(estimator: Pipeline, cv: int) -> CalibratedClassifierCV:
    try:
        return CalibratedClassifierCV(
            estimator=estimator, method="sigmoid", cv=cv, n_jobs=-1
        )
    except TypeError:  # scikit-learn < 1.2
        return CalibratedClassifierCV(
            base_estimator=estimator, method="sigmoid", cv=cv, n_jobs=-1
        )


def expected_calibration_error(
    y_true: pd.Series, probabilities: np.ndarray, classes: list[str], bins: int = 10
) -> float:
    confidence = probabilities.max(axis=1)
    predictions = np.asarray(classes)[probabilities.argmax(axis=1)]
    correctness = (predictions == y_true.to_numpy()).astype(float)
    boundaries = np.linspace(0.0, 1.0, bins + 1)
    result = 0.0
    for lower, upper in zip(boundaries[:-1], boundaries[1:]):
        mask = (confidence > lower) & (confidence <= upper)
        if mask.any():
            result += float(
                mask.mean()
                * abs(correctness[mask].mean() - confidence[mask].mean())
            )
    return result


def evaluate(
    model: CalibratedClassifierCV, X: pd.DataFrame, y: pd.Series
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    predicted = model.predict(X)
    probabilities = model.predict_proba(X)
    classes = [str(value) for value in model.classes_]
    one_hot = np.column_stack([(y.to_numpy() == label) for label in classes]).astype(
        float
    )
    report = classification_report(
        y,
        predicted,
        labels=classes,
        output_dict=True,
        zero_division=0,
    )
    metrics = {
        "accuracy": float(accuracy_score(y, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(y, predicted)),
        "macro_f1": float(f1_score(y, predicted, average="macro")),
        "weighted_f1": float(f1_score(y, predicted, average="weighted")),
        "dropout_recall": float(
            recall_score(y, predicted, labels=["Dropout"], average="macro")
        ),
        "multiclass_roc_auc_ovr_macro": float(
            roc_auc_score(
                y,
                probabilities,
                labels=classes,
                average="macro",
                multi_class="ovr",
            )
        ),
        "log_loss": float(log_loss(y, probabilities, labels=classes)),
        "multiclass_brier_score": float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1))),
        "expected_calibration_error_10_bin": expected_calibration_error(
            y, probabilities, classes
        ),
        "per_class": {
            label: {
                key: float(value)
                for key, value in report[label].items()
                if key != "support"
            }
            | {"support": int(report[label]["support"])}
            for label in classes
        },
        "confusion_matrix": confusion_matrix(y, predicted, labels=classes).tolist(),
        "confusion_matrix_labels": classes,
    }
    return metrics, predicted, probabilities


def save_confusion_figure(stage: str, matrix: list[list[int]], labels: list[str]) -> None:
    array = np.asarray(matrix)
    figure, axis = plt.subplots(figsize=(6, 5))
    image = axis.imshow(array, cmap="Blues")
    for row in range(array.shape[0]):
        for column in range(array.shape[1]):
            axis.text(column, row, str(array[row, column]), ha="center", va="center")
    axis.set(
        title=f"{stage.replace('_', ' ').title()} confusion matrix",
        xlabel="Predicted",
        ylabel="Actual",
        xticks=range(len(labels)),
        yticks=range(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
    )
    figure.colorbar(image, ax=axis)
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / f"{stage}_confusion_matrix.png", dpi=160)
    plt.close(figure)


def save_calibration_figure(
    stage: str,
    y_true: pd.Series,
    probabilities: np.ndarray,
    labels: list[str],
) -> None:
    figure, axis = plt.subplots(figsize=(6, 5))
    axis.plot([0, 1], [0, 1], linestyle="--", color="black", label="Perfectly calibrated")
    for index, label in enumerate(labels):
        observed, predicted = calibration_curve(
            (y_true.to_numpy() == label).astype(int),
            probabilities[:, index],
            n_bins=10,
            strategy="quantile",
        )
        axis.plot(predicted, observed, marker="o", label=label)
    axis.set(
        title=f"{stage.replace('_', ' ').title()} probability calibration",
        xlabel="Mean predicted probability",
        ylabel="Observed frequency",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    axis.legend()
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / f"{stage}_calibration.png", dpi=160)
    plt.close(figure)


def calculate_importance(
    stage: str,
    model: CalibratedClassifierCV,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    features: list[str],
) -> list[dict[str, float | str]]:
    result = permutation_importance(
        model,
        X_test,
        y_test,
        scoring="f1_macro",
        n_repeats=15,
        random_state=SEED,
        n_jobs=-1,
    )
    importance = sorted(
        [
            {
                "feature": feature,
                "mean_macro_f1_decrease": float(mean),
                "std": float(std),
            }
            for feature, mean, std in zip(
                features, result.importances_mean, result.importances_std
            )
        ],
        key=lambda item: float(item["mean_macro_f1_decrease"]),
        reverse=True,
    )
    shown = importance[:20][::-1]
    figure, axis = plt.subplots(figsize=(9, max(5, len(shown) * 0.32)))
    axis.barh(
        [str(item["feature"]) for item in shown],
        [float(item["mean_macro_f1_decrease"]) for item in shown],
        xerr=[float(item["std"]) for item in shown],
    )
    axis.set_xlabel("Decrease in macro-F1 after permutation")
    axis.set_title(f"{stage.replace('_', ' ').title()} global importance")
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / f"{stage}_permutation_importance.png", dpi=160)
    plt.close(figure)
    return importance


def defaults_for(frame: pd.DataFrame, features: list[str]) -> dict[str, float]:
    return {
        feature: float(pd.to_numeric(frame[feature], errors="coerce").median())
        for feature in features
    }


def train_stage(
    stage: str,
    features: list[str],
    frame: pd.DataFrame,
    train_indices: np.ndarray,
    test_indices: np.ndarray,
    sensitive_columns: dict[str, str],
    dataset_metadata: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, float]]:
    X_train = frame.loc[train_indices, features].reset_index(drop=True)
    y_train = frame.loc[train_indices, TARGET].astype(str).reset_index(drop=True)
    X_test = frame.loc[test_indices, features].reset_index(drop=True)
    y_test = frame.loc[test_indices, TARGET].astype(str).reset_index(drop=True)
    sensitive_test = frame.loc[
        test_indices,
        [sensitive_columns[GENDER_COLUMN], sensitive_columns[AGE_COLUMN]],
    ].reset_index(drop=True)
    sensitive_test.columns = [GENDER_COLUMN, AGE_COLUMN]

    subtrain_indices, validation_indices = train_test_split(
        np.arange(len(X_train)),
        test_size=0.20,
        random_state=SEED,
        stratify=y_train,
    )
    candidates: dict[str, Any] = {}
    for model_name in [
        "logistic_regression",
        "random_forest",
        "hist_gradient_boosting",
    ]:
        try:
            candidate = calibrated(make_estimator(model_name, features), cv=3)
            candidate.fit(
                X_train.iloc[subtrain_indices], y_train.iloc[subtrain_indices]
            )
            validation_metrics, _, _ = evaluate(
                candidate,
                X_train.iloc[validation_indices],
                y_train.iloc[validation_indices],
            )
            candidates[model_name] = {"validation": validation_metrics}
        except Exception as error:
            warnings.warn(f"Skipping {model_name} for {stage}: {error}")
            candidates[model_name] = {
                "error": f"{type(error).__name__}: {error}"
            }

    successful = {
        name: result for name, result in candidates.items() if "validation" in result
    }
    if not successful:
        raise RuntimeError(f"No candidate model succeeded for {stage}")
    selected_name = max(
        successful,
        key=lambda name: successful[name]["validation"]["macro_f1"],
    )
    final_model = calibrated(make_estimator(selected_name, features), cv=5)
    final_model.fit(X_train, y_train)
    test_metrics, predicted, probabilities = evaluate(final_model, X_test, y_test)
    classes = [str(value) for value in final_model.classes_]
    defaults = defaults_for(X_train, features)

    fairness = audit_fairness(
        sensitive_test, y_test, predicted, probabilities, classes
    )
    importance = calculate_importance(
        stage, final_model, X_test, y_test, features
    )
    save_confusion_figure(
        stage, test_metrics["confusion_matrix"], test_metrics["confusion_matrix_labels"]
    )
    save_calibration_figure(stage, y_test, probabilities, classes)

    model_filename = (
        "enrolment_model.joblib"
        if stage == "enrolment"
        else "semester1_model.joblib"
    )
    bundle = {
        "bundle_version": 1,
        "model_version": f"1-{stage}-{dataset_metadata['sha256'][:8]}",
        "stage": stage,
        "pipeline": final_model,
        "features": features,
        "defaults": defaults,
        "reference_values": defaults,
        "classes": classes,
        "metrics": test_metrics,
        "metadata": {
            "selected_model": selected_name,
            "selection_metric": "validation_macro_f1",
            "probability_calibration": "sigmoid_5_fold",
            "random_seed": SEED,
            "dataset_id": dataset_metadata["dataset_id"],
            "dataset_sha256": dataset_metadata["sha256"],
            "sklearn_version": sklearn.__version__,
            "excluded_sensitive_attributes": list(sensitive_columns.values()),
            "created_by": "training/train_models.py",
        },
    }
    joblib.dump(bundle, MODELS_DIR / model_filename)

    return {
        "selected_model": selected_name,
        "candidate_validation_metrics": candidates,
        "test": test_metrics,
        "fairness": fairness,
        "global_permutation_importance": importance,
        "feature_count": len(features),
        "features": features,
        "model_file": f"models/{model_filename}",
    }, defaults


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--force-download", action="store_true")
    args = parser.parse_args()

    data_path = download(args.data.resolve(), force=args.force_download)
    dataset_metadata = profile(data_path)
    manifest_path = data_path.with_name("uci_697_manifest.json")
    manifest_path.write_text(
        json.dumps(dataset_metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    frame = pd.read_csv(
        data_path, sep=None, engine="python", encoding="utf-8-sig"
    )
    frame.columns = [str(column).strip() for column in frame.columns]
    frame[TARGET] = frame[TARGET].astype(str).str.strip()
    if sorted(frame[TARGET].unique()) != sorted(CLASSES):
        raise ValueError(f"Unexpected target classes: {sorted(frame[TARGET].unique())}")

    stages, sensitive_columns = stage_features(frame.columns.tolist())
    all_indices = np.arange(len(frame))
    train_indices, test_indices = train_test_split(
        all_indices,
        test_size=0.20,
        random_state=SEED,
        stratify=frame[TARGET],
    )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    metrics: dict[str, Any] = {
        "metadata": {
            "random_seed": SEED,
            "split": {
                "strategy": "stratified",
                "train_rows": int(len(train_indices)),
                "test_rows": int(len(test_indices)),
                "test_fraction": 0.20,
                "candidate_validation_fraction_of_training": 0.20,
            },
            "dataset": dataset_metadata,
            "selection_rule": "highest validation macro-F1; test set used once",
            "sensitive_attributes_policy": (
                "Excluded from every predictive feature set; retained only for audit"
            ),
        },
        "stages": {},
    }
    reference_values: dict[str, Any] = {
        "metadata": {
            "purpose": "Training medians for schema examples and local perturbations",
            "random_seed": SEED,
            "dataset_sha256": dataset_metadata["sha256"],
        },
        "stages": {},
    }

    for stage, features in stages.items():
        print(f"Training {stage} ({len(features)} features)...")
        stage_metrics, defaults = train_stage(
            stage,
            features,
            frame,
            train_indices,
            test_indices,
            sensitive_columns,
            dataset_metadata,
        )
        metrics["stages"][stage] = stage_metrics
        reference_values["stages"][stage] = defaults

    (MODELS_DIR / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (MODELS_DIR / "reference_values.json").write_text(
        json.dumps(reference_values, indent=2, ensure_ascii=False, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    print(f"Artifacts written to {MODELS_DIR}")


if __name__ == "__main__":
    main()
