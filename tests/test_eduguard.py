from __future__ import annotations

import io
import json

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.config import Settings
from app.schemas import Factor, PredictionRequest, Stage
from app.services.batch import BatchValidationError, process_csv
from app.services.explainer import ExplanationService
from app.services.interventions import recommend
from app.services.predictor import (
    MODEL_FILES,
    ModelUnavailableError,
    PredictorService,
)
from training.fairness_audit import audit_fairness
from training.train_models import stage_features


class TinyEstimator:
    """Deterministic, joblib-safe estimator used to test the bundle contract."""

    classes_ = np.asarray(["Dropout", "Enrolled", "Graduate"])

    def predict_proba(self, frame):
        risk = np.clip(
            0.15
            + 0.5 * np.asarray(frame["Debtor"], dtype=float)
            - 0.03 * np.asarray(frame["Admission grade"], dtype=float),
            0.02,
            0.85,
        )
        enrolled = np.full(len(frame), 0.1)
        return np.column_stack([risk, enrolled, 1.0 - risk - enrolled])


def _settings(tmp_path, monkeypatch, metadata=None):
    metadata_path = tmp_path / "feature_metadata.json"
    metadata_path.write_text(
        json.dumps(
            metadata
            or {
                "features": [
                    {
                        "name": "Debtor",
                        "label": "Outstanding fees",
                        "availability": "enrolment",
                        "predictive_use": True,
                        "actionable": True,
                    },
                    {
                        "name": "Admission grade",
                        "availability": "enrolment",
                        "predictive_use": True,
                    },
                    {
                        "name": "Gender",
                        "availability": "enrolment",
                        "predictive_use": False,
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.delenv("EDUGUARD_MODEL_DIR", raising=False)
    return Settings(model_dir=tmp_path / "models", feature_metadata_path=metadata_path)


def _write_bundle(settings, stage=Stage.enrolment, *, sensitive=False):
    settings.model_dir.mkdir(parents=True, exist_ok=True)
    features = ["Debtor", "Admission grade"]
    if sensitive:
        features.append("Gender")
    bundle = {
        "bundle_version": 1,
        "stage": stage.value,
        "pipeline": TinyEstimator(),
        "features": features,
        "reference_values": {"Debtor": 0, "Admission grade": 15, "Gender": 0},
        "classes": ["Dropout", "Enrolled", "Graduate"],
        "metrics": {"macro_f1": 0.71},
    }
    path = settings.model_dir / MODEL_FILES[stage]
    joblib.dump(bundle, path)
    return path


@pytest.fixture
def service(tmp_path, monkeypatch):
    settings = _settings(tmp_path, monkeypatch)
    _write_bundle(settings)
    return PredictorService(settings)


def test_config_reads_prefixed_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("EDUGUARD_MAX_BATCH_ROWS", "17")
    settings = Settings(
        model_dir=tmp_path / "models",
        feature_metadata_path=tmp_path / "metadata.json",
    )
    assert settings.max_batch_rows == 17
    assert settings.max_upload_bytes >= 1024


def test_stage_features_exclude_sensitive_and_future_fields():
    columns = [
        "Marital Status",
        "Gender",
        "Nacionality",
        "Age at enrollment",
        "Admission grade",
        "Curricular units 1st sem (approved)",
        "Curricular units 2nd sem (approved)",
        "Target",
    ]
    stages, sensitive = stage_features(columns)
    assert stages["enrolment"] == ["Admission grade"]
    assert stages["first_semester"] == [
        "Admission grade",
        "Curricular units 1st sem (approved)",
    ]
    assert set(sensitive.values()).isdisjoint(stages["first_semester"])


def test_fairness_audit_includes_probability_calibration():
    sensitive = pd.DataFrame(
        {"Gender": [0, 0, 1, 1], "Age at enrollment": [19, 22, 26, 30]}
    )
    result = audit_fairness(
        sensitive,
        pd.Series(["Dropout", "Graduate", "Dropout", "Graduate"]),
        np.asarray(["Dropout", "Graduate", "Graduate", "Graduate"]),
        np.asarray(
            [
                [0.8, 0.1, 0.1],
                [0.1, 0.1, 0.8],
                [0.4, 0.2, 0.4],
                [0.2, 0.1, 0.7],
            ]
        ),
        ["Dropout", "Enrolled", "Graduate"],
    )
    assert all("calibration_gap" in group for group in result["gender"])
    assert all("dropout_brier_score" in group for group in result["age_band"])


def test_request_rejects_sensitive_nonfinite_and_extra_fields():
    with pytest.raises(ValidationError, match="Sensitive fields"):
        PredictionRequest(stage=Stage.enrolment, features={"Gender": 1})
    with pytest.raises(ValidationError, match="finite"):
        PredictionRequest(stage=Stage.enrolment, features={"x": float("nan")})
    with pytest.raises(ValidationError):
        PredictionRequest(stage=Stage.enrolment, features={"x": 1}, unknown=True)


def test_model_load_status_schema_and_metrics(service):
    service.load_all()
    status = service.status()
    assert status["enrolment"]["available"] is True
    assert status["enrolment"]["metrics"]["macro_f1"] == 0.71
    assert status["first_semester"]["available"] is False
    schema = service.schema(Stage.enrolment)
    assert [item["name"] for item in schema["features"]] == [
        "Debtor",
        "Admission grade",
    ]
    assert schema["features"][0]["default"] == 0


def test_individual_prediction_and_feature_contract(service):
    _, probabilities, dropout, predicted = service.predict_probabilities(
        Stage.enrolment, {"Debtor": 1, "Admission grade": 10}
    )
    assert sum(probabilities.values()) == pytest.approx(1.0)
    assert dropout == pytest.approx(0.35)
    assert predicted == "Graduate"
    with pytest.raises(ValueError, match="missing"):
        service.predict_probabilities(Stage.enrolment, {"Debtor": 1})
    with pytest.raises(ValueError, match="unexpected"):
        service.predict_probabilities(
            Stage.enrolment, {"Debtor": 1, "Admission grade": 10, "Other": 2}
        )


def test_explanation_and_intervention(service):
    model, _, dropout, _ = service.predict_probabilities(
        Stage.enrolment, {"Debtor": 1, "Admission grade": 20}
    )
    risk, protective = ExplanationService(service).explain(
        Stage.enrolment,
        {"Debtor": 1, "Admission grade": 20},
        model,
        dropout,
    )
    assert risk[0].feature == "Debtor"
    assert risk[0].probability_change > 0
    assert any(item.feature == "Admission grade" for item in protective)
    interventions = recommend(risk)
    assert interventions[0].title == "Offer financial-support guidance"
    assert "voluntary" in interventions[0].action


def test_batch_csv_success_errors_and_sensitive_exclusion(service):
    def assess(stage, features):
        _, _, dropout, predicted = service.predict_probabilities(stage, features)
        return {
            "predicted_class": predicted,
            "dropout_probability": dropout,
            "risk_level": "low",
            "risk_factors": [],
        }

    result = process_csv(
        b"record_id,Debtor,Admission grade,Gender\nstudent-001,1,10,1\nstudent-002,,12,0\n",
        Stage.enrolment,
        10,
        assess,
    )
    assert result["successful_rows"] == 1
    assert result["failed_rows"] == 1
    assert result["ignored_sensitive_columns"] == ["Gender"]
    assert result["identifier_columns"] == ["record_id"]
    assert result["rows"][0]["record_id"] == "student-001"
    assert result["aggregate"]["average_dropout_probability"] == pytest.approx(0.35)
    assert "dropout_probability" in result["csv_report"]


@pytest.mark.parametrize(
    "content,message",
    [
        (b"", "header"),
        (b"Debtor\n", "no data"),
        (b"Debtor\n1\n2\n", "row limit"),
        (b",Admission grade\n1,10\n", "cannot be blank"),
        (b"\xff", "UTF-8"),
    ],
)
def test_batch_csv_validation(content, message):
    with pytest.raises(BatchValidationError, match=message):
        process_csv(content, Stage.enrolment, 1, lambda *_: {})


def test_batch_reports_extra_cell_as_row_error():
    result = process_csv(
        b"Debtor\n1,extra\n", Stage.enrolment, 1, lambda *_: {}
    )
    assert result["failed_rows"] == 1
    assert "more values" in result["rows"][0]["error"]


def test_missing_and_sensitive_model_behavior(tmp_path, monkeypatch):
    settings = _settings(tmp_path, monkeypatch)
    service = PredictorService(settings)
    with pytest.raises(ModelUnavailableError, match="not available"):
        service.require(Stage.enrolment)
    _write_bundle(settings, sensitive=True)
    with pytest.raises(ModelUnavailableError, match="prohibited sensitive"):
        service.require(Stage.enrolment)


def test_serialization_parity(tmp_path, monkeypatch):
    settings = _settings(tmp_path, monkeypatch)
    path = _write_bundle(settings)
    inputs = {"Debtor": 1, "Admission grade": 10}
    original = joblib.load(path)["pipeline"].predict_proba(
        __import__("pandas").DataFrame([inputs])
    )
    loaded = PredictorService(settings)
    _, probabilities, _, _ = loaded.predict_probabilities(Stage.enrolment, inputs)
    assert list(probabilities.values()) == pytest.approx(original[0].tolist())


def test_api_routes_and_batch(service, monkeypatch):
    import app.main as main

    monkeypatch.setattr(main, "predictor", service)
    monkeypatch.setattr(main, "explainer", ExplanationService(service))
    with TestClient(main.app) as client:
        assert client.get("/").status_code == 200
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "degraded"
        assert client.get("/api/v1/model/metrics").json()["enrolment"]["metrics"][
            "macro_f1"
        ] == 0.71

        schema = client.get("/api/v1/schema/enrolment")
        assert schema.status_code == 200
        assert schema.json()["model_available"] is True
        assert client.get("/api/v1/schema/not-a-stage").status_code == 422

        response = client.post(
            "/api/v1/predict",
            json={
                "stage": "enrolment",
                "features": {"Debtor": 1, "Admission grade": 10},
            },
        )
        assert response.status_code == 200
        assert response.json()["dropout_probability"] == pytest.approx(0.35)
        assert "final decision" in response.json()["disclaimer"]

        batch = client.post(
            "/api/v1/batch",
            data={"stage": "enrolment"},
            files={"file": ("students.csv", io.BytesIO(b"Debtor,Admission grade\n1,10\n"), "text/csv")},
        )
        assert batch.status_code == 200
        assert batch.json()["successful_rows"] == 1
        assert client.post(
            "/api/v1/batch",
            data={"stage": "enrolment"},
            files={"file": ("students.txt", b"x", "text/plain")},
        ).status_code == 415
        monkeypatch.setattr(main.settings, "max_upload_bytes", 4)
        assert client.post(
            "/api/v1/batch",
            data={"stage": "enrolment"},
            files={"file": ("students.csv", b"Debtor\n1\n", "text/csv")},
        ).status_code == 413


def test_api_missing_model_returns_503(tmp_path, monkeypatch):
    import app.main as main

    service = PredictorService(_settings(tmp_path, monkeypatch))
    monkeypatch.setattr(main, "predictor", service)
    monkeypatch.setattr(main, "explainer", ExplanationService(service))
    with TestClient(main.app) as client:
        response = client.post(
            "/api/v1/predict",
            json={"stage": "enrolment", "features": {"Debtor": 1}},
        )
    assert response.status_code == 503
