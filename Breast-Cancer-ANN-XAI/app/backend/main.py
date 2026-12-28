"""FastAPI application. Start from the project root: uvicorn app.backend.main:app"""
from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from app.backend.schemas import (ExplanationResponse, HealthResponse, PredictionResponse,
                                 SampleRequest)
from app.backend.services.predictor import ArtifactError, Prediction, PredictorService
from src.utils.paths import ROOT

FRONTEND_BUILD = ROOT / "app" / "frontend" / "dist"


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load the artifacts once; on failure stay up so /health can say what is missing."""
    app.state.service, app.state.load_error = None, None
    try:
        app.state.service = PredictorService()
    except ArtifactError as error:
        app.state.load_error = str(error)
    yield


app = FastAPI(title="Breast cancer ANN + XAI API", version="1.0.0", lifespan=lifespan,
              description="Academic prototype. Not a medical device.")


@app.exception_handler(RequestValidationError)
async def validation_error(_: Request, error: RequestValidationError) -> JSONResponse:
    """422 without echoing the input: NaN / infinity cannot be serialised back to JSON."""
    return JSONResponse(status_code=422, content={"detail": [
        {"loc": [str(part) for part in e["loc"]], "msg": e["msg"], "type": e["type"]}
        for e in error.errors()]})


def get_service(request: Request) -> PredictorService:
    """The loaded service, or 503 if the artifacts are unavailable."""
    if request.app.state.service is None:
        raise HTTPException(503, detail=request.app.state.load_error or "Service not ready")
    return request.app.state.service


def _prediction_fields(prediction: Prediction) -> dict:
    return {"predicted_class": prediction.predicted_class,
            "probabilities": {"Benign": prediction.probability_benign,
                              "Malignant": prediction.probability_malignant},
            "decision_threshold": prediction.threshold,
            "out_of_range_features": prediction.out_of_range}


@app.get("/")
def root() -> dict:
    """Basic API information."""
    return {"name": app.title, "version": app.version, "documentation": "/docs",
            "web_app": "/app/" if FRONTEND_BUILD.exists() else None,
            "endpoints": ["GET /health", "GET /metadata", "GET /importance", "GET /examples",
                          "POST /predict", "POST /explain"],
            "disclaimer": "Academic prototype. Not a medical device and not a diagnosis."}


@app.get("/health")
def health(request: Request, response: Response) -> HealthResponse:
    """200 when model, preprocessing and explainer are loaded; 503 otherwise."""
    service = request.app.state.service
    if service is None:
        response.status_code = 503
        return HealthResponse(status="unavailable", model_loaded=False,
                              preprocessing_loaded=False, explainer_loaded=False,
                              detail=request.app.state.load_error)
    return HealthResponse(status="ok", model_loaded=True, preprocessing_loaded=True,
                          explainer_loaded=True, model_name=service.metadata["model_name"])


@app.get("/metadata")
def metadata(service: PredictorService = Depends(get_service)) -> dict:
    """Model card, plus the feature list and training ranges used by the input form."""
    return {**service.metadata, "feature_names": service.feature_names,
            "feature_reference": service.reference}


@app.get("/importance")
def importance(service: PredictorService = Depends(get_service)) -> list[dict]:
    """Global SHAP importance (mean |SHAP| on the test set), highest first."""
    return service.importance.to_dict(orient="records")


@app.get("/examples")
def examples(service: PredictorService = Depends(get_service)) -> list[dict]:
    """Real samples from the test set, with their actual diagnosis."""
    return service.examples


@app.post("/predict")
def predict(sample: SampleRequest,
            service: PredictorService = Depends(get_service)) -> PredictionResponse:
    """Classify one sample."""
    return PredictionResponse(**_prediction_fields(service.predict(sample.features)))


@app.post("/explain")
def explain(sample: SampleRequest,
            service: PredictorService = Depends(get_service)) -> ExplanationResponse:
    """Classify one sample and decompose P(malignant) into SHAP contributions."""
    prediction, base_value, contributions = service.explain(sample.features)
    return ExplanationResponse(**_prediction_fields(prediction), base_value=base_value,
                               contributions=contributions)


if FRONTEND_BUILD.exists():
    app.mount("/app", StaticFiles(directory=FRONTEND_BUILD, html=True), name="web-app")
