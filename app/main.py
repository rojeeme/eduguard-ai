"""FastAPI entry point for EduGuard AI."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.config import BASE_DIR, get_settings
from app.schemas import PredictionRequest, PredictionResponse, Stage
from app.services.batch import BatchValidationError, process_csv
from app.services.explainer import ExplanationService
from app.services.interventions import recommend
from app.services.predictor import ModelUnavailableError, PredictorService


settings = get_settings()
predictor = PredictorService(settings)
explainer = ExplanationService(predictor, settings.explanation_factors)
STATIC_DIR = BASE_DIR / "app" / "static"
DISCLAIMER = (
    "This decision-support estimate is not a final decision about a student. "
    "Review it with appropriate context, check for errors, and offer support fairly. "
    "Never use it to diagnose, punish, or automatically restrict opportunities."
)


@asynccontextmanager
async def lifespan(_: FastAPI):
    predictor.load_all()
    yield


app = FastAPI(
    title="EduGuard AI",
    version="0.1.0",
    description="Explainable dropout-risk and academic-outcome decision support.",
    lifespan=lifespan,
)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def _risk_level(probability: float) -> str:
    if probability >= 0.7:
        return "high"
    if probability >= 0.4:
        return "moderate"
    return "low"


def assess(stage: Stage, features: dict[str, Any]) -> dict[str, Any]:
    model, probabilities, dropout_probability, predicted_class = (
        predictor.predict_probabilities(stage, features)
    )
    risk_factors, protective_factors = explainer.explain(
        stage, features, model, dropout_probability
    )
    response = PredictionResponse(
        stage=stage,
        predicted_class=predicted_class,
        confidence=round(max(probabilities.values()), 6),
        dropout_probability=round(dropout_probability, 6),
        probabilities={key: round(value, 6) for key, value in probabilities.items()},
        risk_level=_risk_level(dropout_probability),
        risk_factors=risk_factors,
        protective_factors=protective_factors,
        interventions=recommend(risk_factors),
        model_version=model.version,
        model_metrics=model.metrics,
        disclaimer=DISCLAIMER,
    )
    return response.model_dump(mode="json")


@app.get("/", include_in_schema=False)
def root() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health() -> dict[str, Any]:
    statuses = predictor.status()
    available = sum(1 for item in statuses.values() if item["available"])
    return {
        "status": "healthy" if available == len(Stage) else "degraded",
        "models_available": available,
        "models_expected": len(Stage),
        "models": statuses,
    }


@app.get("/api/v1/schema/{stage}")
def get_schema(stage: Stage) -> dict[str, Any]:
    return predictor.schema(stage)


@app.get("/api/v1/model/metrics")
def model_metrics() -> dict[str, Any]:
    return predictor.status()


@app.post("/api/v1/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest) -> dict[str, Any]:
    try:
        return assess(request.stage, request.features)
    except ModelUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/v1/batch")
def batch(
    stage: Stage = Form(...),
    file: UploadFile = File(...),
) -> dict[str, Any]:
    filename = file.filename or ""
    if not filename.casefold().endswith(".csv"):
        raise HTTPException(status_code=415, detail="Upload must be a .csv file")
    try:
        predictor.require(stage)
    except ModelUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    content = file.file.read(settings.max_upload_bytes + 1)
    if len(content) > settings.max_upload_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"Upload exceeds the {settings.max_upload_bytes:,}-byte limit",
        )
    try:
        return process_csv(content, stage, settings.max_batch_rows, assess)
    except BatchValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
