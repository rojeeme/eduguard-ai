"""Validated API contracts."""

import math
import re
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


def normalize_feature_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", name.casefold())


SENSITIVE_FEATURES = {
    normalize_feature_name(name)
    for name in ("Gender", "Nacionality", "Nationality", "Marital Status", "Age at enrollment")
}


class Stage(str, Enum):
    enrolment = "enrolment"
    first_semester = "first_semester"


FeatureValue = int | float | str | bool


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    stage: Stage
    features: dict[str, FeatureValue] = Field(min_length=1, max_length=300)

    @field_validator("features")
    @classmethod
    def validate_features(cls, values: dict[str, FeatureValue]) -> dict[str, FeatureValue]:
        sensitive = [name for name in values if normalize_feature_name(name) in SENSITIVE_FEATURES]
        if sensitive:
            raise ValueError(
                "Sensitive fields are prohibited model inputs: " + ", ".join(sorted(sensitive))
            )
        for name, value in values.items():
            if not name.strip():
                raise ValueError("Feature names cannot be blank")
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
            if isinstance(value, str) and len(value) > 500:
                raise ValueError(f"{name} is too long")
        return values


class Factor(BaseModel):
    feature: str
    label: str
    value: FeatureValue
    reference_value: FeatureValue
    probability_change: float
    kind: str
    actionable: bool = False


class Intervention(BaseModel):
    title: str
    action: str
    reason: str
    feature: str


class PredictionResponse(BaseModel):
    stage: Stage
    predicted_class: str
    confidence: float = Field(ge=0, le=1)
    dropout_probability: float
    probabilities: dict[str, float]
    risk_level: str
    risk_factors: list[Factor]
    protective_factors: list[Factor]
    interventions: list[Intervention]
    model_version: str
    model_metrics: dict[str, Any] = Field(default_factory=dict)
    disclaimer: str
