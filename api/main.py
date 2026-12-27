"""Phase 11: the prediction service.

Run from the project root with the virtual environment active, after
scripts.train_telco:

    python -m uvicorn api.main:app --port 8000

Then open http://127.0.0.1:8000/docs to try it out. The service has no login, so do
not make it reachable from the internet without one in front of it.
"""

import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Body, Depends, FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from api.schemas import (
    BatchResponse,
    Customer,
    HealthResponse,
    ModelResponse,
    PredictionResponse,
    to_raw_table,
    to_response,
)
from src.models.telco_predictor import (
    InvalidCustomerError,
    TelcoPredictor,
    load_telco_predictor,
)
from src.utils.config import load_config
from src.utils.logger import setup_logging

logger = logging.getLogger(__name__)

MAX_BATCH_SIZE = 1000


@asynccontextmanager
async def load_model_at_start(app: FastAPI) -> AsyncIterator[None]:
    """Load the model once. Without a usable model, the service does not start."""
    config = load_config()
    setup_logging(config["logging"]["level"])
    version = config["datasets"]["telco"]["model_version"]
    app.state.predictor = load_telco_predictor(config, version)
    logger.info("Serving model %s", app.state.predictor.version)
    yield


app = FastAPI(
    title="Customer churn predictions",
    description="Churn risk, retention decision and reasons for Telco customers.",
    version="1.0.0",
    lifespan=load_model_at_start,
)


def get_predictor(request: Request) -> TelcoPredictor:
    return request.app.state.predictor


Predictor = Annotated[TelcoPredictor, Depends(get_predictor)]


@app.middleware("http")
async def log_requests(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    """Log every request, without any customer data."""
    start = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        # The details belong in the log. The caller only learns that it failed.
        logger.exception("%s %s failed", request.method, request.url.path)
        response = JSONResponse({"detail": "Internal server error"}, status_code=500)
    logger.info(
        "%s %s -> %d in %.0f ms",
        request.method,
        request.url.path,
        response.status_code,
        (time.perf_counter() - start) * 1000,
    )
    return response


@app.exception_handler(RequestValidationError)
async def reject_invalid_request(
    request: Request, error: RequestValidationError
) -> JSONResponse:
    """Name each wrong field. Unlike the default, this never repeats the input."""
    problems = []
    for item in error.errors():
        path = item["loc"][1:] if item["type"] != "json_invalid" else ["body"]
        problems.append({"field": ".".join(map(str, path)), "problem": item["msg"]})
    return JSONResponse({"detail": problems}, status_code=422)


@app.exception_handler(InvalidCustomerError)
async def reject_invalid_customer(
    request: Request, error: InvalidCustomerError
) -> JSONResponse:
    """Explain why the data does not fit, for example contradictory services."""
    return JSONResponse({"detail": str(error)}, status_code=422)


@app.get("/health")
def health(predictor: Predictor) -> HealthResponse:
    """Tell whether the service is ready for predictions."""
    return HealthResponse(status="ok", model_version=predictor.version)


@app.get("/model")
def model_details(predictor: Predictor) -> ModelResponse:
    """Describe the model that is in use."""
    return ModelResponse.model_validate(predictor.metadata)


@app.post("/predict")
def predict(customer: Customer, predictor: Predictor) -> PredictionResponse:
    """Predict the churn risk of one customer."""
    return _predict([customer], predictor)[0]


@app.post("/predict/batch")
def predict_batch(
    customers: Annotated[
        list[Customer], Body(embed=True, min_length=1, max_length=MAX_BATCH_SIZE)
    ],
    predictor: Predictor,
) -> BatchResponse:
    """Predict the churn risk of up to 1,000 customers.

    For many customers, this is much faster than one request for each of them.
    """
    return BatchResponse(predictions=_predict(customers, predictor))


def _predict(
    customers: list[Customer], predictor: TelcoPredictor
) -> list[PredictionResponse]:
    predictions = predictor.predict(to_raw_table(customers))
    return [to_response(prediction, predictor.version) for prediction in predictions]
