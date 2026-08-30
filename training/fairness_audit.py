"""Subgroup auditing helpers for EduGuard AI.

Sensitive attributes are used only after prediction for evaluation. They must
never be included in a model's predictive feature matrix.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


GENDER_COLUMN = "Gender"
AGE_COLUMN = "Age at enrollment"


def _json_number(value: float) -> float | None:
    return None if np.isnan(value) else float(value)


def _group_metrics(
    group: pd.Series,
    y_true: pd.Series,
    y_pred: np.ndarray,
    dropout_probability: np.ndarray,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name in group.dropna().unique():
        mask = (group == name).to_numpy()
        actual_dropout = y_true.to_numpy() == "Dropout"
        predicted_dropout = y_pred == "Dropout"
        positives = int(np.sum(mask & actual_dropout))
        false_negatives = int(np.sum(mask & actual_dropout & ~predicted_dropout))
        observed_rate = float(actual_dropout[mask].mean())
        mean_probability = float(dropout_probability[mask].mean())
        brier_score = float(
            np.mean(
                (
                    dropout_probability[mask]
                    - actual_dropout[mask].astype(float)
                )
                ** 2
            )
        )
        recall = (
            float(np.sum(mask & actual_dropout & predicted_dropout) / positives)
            if positives
            else np.nan
        )
        rows.append(
            {
                "group": str(name),
                "sample_size": int(mask.sum()),
                "actual_dropout_count": positives,
                "actual_dropout_rate": observed_rate,
                "dropout_recall": _json_number(recall),
                "dropout_false_negative_rate": _json_number(1.0 - recall),
                "mean_dropout_probability": mean_probability,
                "calibration_gap": mean_probability - observed_rate,
                "dropout_brier_score": brier_score,
                "false_negative_count": false_negatives,
            }
        )
    return sorted(rows, key=lambda item: item["group"])


def audit_fairness(
    sensitive_frame: pd.DataFrame,
    y_true: pd.Series,
    y_pred: np.ndarray,
    probabilities: np.ndarray,
    classes: list[str],
) -> dict[str, list[dict[str, Any]]]:
    """Audit gender and age bands without using them as predictors."""
    dropout_index = classes.index("Dropout")
    dropout_probability = probabilities[:, dropout_index]

    gender = sensitive_frame[GENDER_COLUMN].map(
        {0: "Female", 1: "Male", "0": "Female", "1": "Male"}
    ).fillna("Unknown")
    age = pd.to_numeric(sensitive_frame[AGE_COLUMN], errors="coerce")
    age_band = pd.cut(
        age,
        bins=[-np.inf, 20, 24, np.inf],
        labels=["<=20", "21-24", "25+"],
    ).astype("object").fillna("Unknown")

    return {
        "gender": _group_metrics(
            gender.reset_index(drop=True),
            y_true.reset_index(drop=True),
            y_pred,
            dropout_probability,
        ),
        "age_band": _group_metrics(
            age_band.reset_index(drop=True),
            y_true.reset_index(drop=True),
            y_pred,
            dropout_probability,
        ),
    }
