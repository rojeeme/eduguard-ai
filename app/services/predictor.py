"""Flexible model-bundle loading and safe inference."""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from app.config import Settings
from app.schemas import SENSITIVE_FEATURES, Stage, normalize_feature_name


MODEL_FILES = {
    Stage.enrolment: "enrolment_model.joblib",
    Stage.first_semester: "semester1_model.joblib",
}


class ModelUnavailableError(RuntimeError):
    """Raised when a requested model cannot safely serve predictions."""


@dataclass
class LoadedModel:
    stage: Stage
    estimator: Any
    features: list[str]
    reference_values: dict[str, Any]
    classes: list[Any]
    metrics: dict[str, Any]
    version: str
    metadata: dict[str, Any]


def _get(bundle: Any, *names: str, default: Any = None) -> Any:
    for name in names:
        if isinstance(bundle, dict) and name in bundle:
            return bundle[name]
        if hasattr(bundle, name):
            return getattr(bundle, name)
    return default


class PredictorService:
    """Loads each model lazily and isolates model failures by stage."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self._models: dict[Stage, LoadedModel] = {}
        self._errors: dict[Stage, str] = {}
        self._lock = threading.Lock()

    def load_all(self) -> None:
        for stage in Stage:
            self._load(stage)

    def _load(self, stage: Stage) -> LoadedModel | None:
        if stage in self._models:
            return self._models[stage]
        with self._lock:
            if stage in self._models:
                return self._models[stage]
            path = self.settings.model_dir / MODEL_FILES[stage]
            if not path.is_file():
                self._errors[stage] = f"Model file is not available: {path.name}"
                return None
            try:
                bundle = joblib.load(path)
                estimator = _get(bundle, "pipeline", "model")
                if estimator is None and hasattr(bundle, "predict"):
                    estimator = bundle
                if estimator is None:
                    raise ValueError("bundle must contain 'pipeline' or 'model'")
                if not callable(getattr(estimator, "predict_proba", None)):
                    raise ValueError("model must implement predict_proba")

                features = _get(bundle, "features", "feature_names")
                if features is None:
                    features = getattr(estimator, "feature_names_in_", None)
                if features is None:
                    raise ValueError("bundle must declare features or feature_names")
                features = [str(item) for item in list(features)]
                prohibited = [
                    item for item in features if normalize_feature_name(item) in SENSITIVE_FEATURES
                ]
                if prohibited:
                    raise ValueError(
                        "model expects prohibited sensitive input(s): " + ", ".join(prohibited)
                    )

                references = _get(bundle, "reference_values", "defaults", default={})
                if references is None:
                    references = {}
                if not isinstance(references, dict):
                    if len(references) != len(features):
                        raise ValueError("reference values do not match feature count")
                    references = dict(zip(features, references))

                classes = _get(bundle, "classes")
                if classes is None:
                    classes = getattr(estimator, "classes_", [])
                metrics = _get(bundle, "metrics", default={}) or {}
                model_metadata = _get(bundle, "metadata", default={}) or {}
                bundle_version = _get(bundle, "bundle_version", default=1)
                model_version = str(
                    _get(
                        bundle,
                        "model_version",
                        default=f"{bundle_version}-{stage.value}",
                    )
                )
                declared_stage = _get(bundle, "stage")
                if declared_stage and str(declared_stage) not in {stage.value, f"Stage.{stage.value}"}:
                    raise ValueError(f"bundle stage '{declared_stage}' does not match '{stage.value}'")

                loaded = LoadedModel(
                    stage=stage,
                    estimator=estimator,
                    features=features,
                    reference_values={str(k): v for k, v in dict(references).items()},
                    classes=list(classes),
                    metrics=dict(metrics),
                    version=model_version,
                    metadata=dict(model_metadata),
                )
                self._models[stage] = loaded
                self._errors.pop(stage, None)
                return loaded
            except Exception as exc:
                self._errors[stage] = f"Model could not be loaded: {exc}"
                return None

    def require(self, stage: Stage) -> LoadedModel:
        loaded = self._load(stage)
        if loaded is None:
            raise ModelUnavailableError(self._errors.get(stage, "Model unavailable"))
        return loaded

    def metadata(self) -> dict[str, Any]:
        """Read metadata on demand so concurrent file creation is tolerated."""
        path = self.settings.feature_metadata_path
        try:
            with path.open("r", encoding="utf-8") as handle:
                value = json.load(handle)
                return value if isinstance(value, dict) else {}
        except (FileNotFoundError, OSError, json.JSONDecodeError):
            return {}

    def stage_metadata(self, stage: Stage) -> dict[str, Any]:
        raw = self.metadata()
        stages = raw.get("stages", {})
        nested = stages.get(stage.value, {}) if isinstance(stages, dict) else {}
        candidate = raw.get(stage.value, nested)
        result = dict(candidate) if isinstance(candidate, dict) else {}
        if "features" not in result and isinstance(raw.get("features"), list):
            allowed = {"enrolment"}
            if stage is Stage.first_semester:
                allowed.add("first_semester")
            result["features"] = [
                item
                for item in raw["features"]
                if isinstance(item, dict)
                and item.get("predictive_use", True)
                and item.get("availability") in allowed
            ]
        return result

    def schema(self, stage: Stage) -> dict[str, Any]:
        loaded = self._load(stage)
        metadata = self.stage_metadata(stage)
        raw_features = metadata.get("features", [])
        by_name: dict[str, dict[str, Any]] = {}
        if isinstance(raw_features, list):
            for item in raw_features:
                if isinstance(item, str):
                    by_name[item] = {"name": item, "label": item.replace("_", " ").title()}
                elif isinstance(item, dict) and item.get("name"):
                    by_name[str(item["name"])] = dict(item)

        names = loaded.features if loaded else list(by_name)
        features = []
        for name in names:
            if normalize_feature_name(name) in SENSITIVE_FEATURES:
                continue
            item = by_name.get(name, {"name": name, "label": name.replace("_", " ").title()})
            kind = str(item.get("kind", "")).casefold()
            if "binary" in kind:
                item.setdefault("type", "integer")
                item.setdefault(
                    "options",
                    [{"value": 0, "label": "No"}, {"value": 1, "label": "Yes"}],
                )
            elif "categorical" in kind or "ordinal" in kind:
                item.setdefault("type", "integer")
            elif "numeric" in kind:
                item.setdefault("type", "number")
            else:
                item.setdefault("type", "number")
            if loaded and name in loaded.reference_values:
                item.setdefault("default", loaded.reference_values[name])
            features.append(item)
        return {
            "stage": stage.value,
            "model_available": loaded is not None,
            "model_error": None if loaded else self._errors.get(stage),
            "features": features,
        }

    @staticmethod
    def _dropout_index(classes: list[Any]) -> int:
        for index, value in enumerate(classes):
            if str(value).strip().casefold() in {"dropout", "dropped_out", "0"}:
                return index
        if len(classes) == 2:
            return 1
        raise ModelUnavailableError("Model classes do not identify a dropout outcome")

    def predict_probabilities(
        self, stage: Stage, features: dict[str, Any]
    ) -> tuple[LoadedModel, dict[str, float], float, str]:
        loaded = self.require(stage)
        missing = [name for name in loaded.features if name not in features]
        extra = [name for name in features if name not in loaded.features]
        if missing or extra:
            details = []
            if missing:
                details.append("missing: " + ", ".join(missing))
            if extra:
                details.append("unexpected: " + ", ".join(extra))
            raise ValueError("Feature set does not match model (" + "; ".join(details) + ")")

        frame = pd.DataFrame([{name: features[name] for name in loaded.features}])
        try:
            raw = np.asarray(loaded.estimator.predict_proba(frame))[0]
        except Exception as exc:
            raise ValueError(f"Model rejected the supplied feature values: {exc}") from exc

        classes = loaded.classes or list(range(len(raw)))
        if len(classes) != len(raw):
            raise ModelUnavailableError("Model class labels do not match probability output")
        probabilities = {str(label): float(value) for label, value in zip(classes, raw)}
        dropout_index = self._dropout_index(classes)
        dropout_probability = float(raw[dropout_index])
        predicted_class = str(classes[int(np.argmax(raw))])
        return loaded, probabilities, dropout_probability, predicted_class

    def status(self) -> dict[str, Any]:
        result = {}
        for stage in Stage:
            model = self._load(stage)
            result[stage.value] = {
                "available": model is not None,
                "error": None if model else self._errors.get(stage),
                "version": model.version if model else None,
                "metadata": model.metadata if model else {},
                "metrics": model.metrics if model else {},
            }
        return result
