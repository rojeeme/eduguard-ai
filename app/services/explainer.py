"""Model-agnostic, local one-feature-at-a-time explanations."""

from __future__ import annotations

from typing import Any

from app.schemas import Factor, Stage
from app.services.predictor import LoadedModel, PredictorService


class ExplanationService:
    def __init__(self, predictor: PredictorService, factor_limit: int = 5):
        self.predictor = predictor
        self.factor_limit = factor_limit

    def explain(
        self,
        stage: Stage,
        features: dict[str, Any],
        model: LoadedModel,
        baseline_probability: float,
    ) -> tuple[list[Factor], list[Factor]]:
        metadata = self.predictor.stage_metadata(stage).get("features", [])
        metadata_by_name = {
            str(item["name"]): item
            for item in metadata
            if isinstance(item, dict) and item.get("name")
        } if isinstance(metadata, list) else {}

        factors: list[Factor] = []
        for feature in model.features:
            if feature not in model.reference_values:
                continue
            reference = model.reference_values[feature]
            if features[feature] == reference:
                continue
            perturbed = dict(features)
            perturbed[feature] = reference
            try:
                _, _, perturbed_probability, _ = self.predictor.predict_probabilities(
                    stage, perturbed
                )
            except (ValueError, TypeError):
                continue
            change = baseline_probability - perturbed_probability
            if abs(change) < 1e-8:
                continue
            detail = metadata_by_name.get(feature, {})
            factors.append(
                Factor(
                    feature=feature,
                    label=str(detail.get("label", feature.replace("_", " ").title())),
                    value=features[feature],
                    reference_value=reference,
                    probability_change=round(change, 6),
                    kind="risk" if change > 0 else "protective",
                    actionable=bool(detail.get("actionable", False)),
                )
            )

        risk = sorted(
            (factor for factor in factors if factor.probability_change > 0),
            key=lambda factor: factor.probability_change,
            reverse=True,
        )[: self.factor_limit]
        protective = sorted(
            (factor for factor in factors if factor.probability_change < 0),
            key=lambda factor: factor.probability_change,
        )[: self.factor_limit]
        return risk, protective
