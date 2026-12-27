"""Phase 11: the prediction service.

The paths without a prefix are for Telco, and those under /kkbox are for KKBox.

Run from the project root with the virtual environment active, after
scripts.train_telco:

    python -m uvicorn api.main:app --port 8000

Then open http://127.0.0.1:8000/docs to try it out. Before others can reach the service,
protect it with a key, see api/access.py.
"""

import logging
import sqlite3
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Annotated

import pandas as pd
from fastapi import (
    BackgroundTasks,
    Body,
    Depends,
    FastAPI,
    Request,
    Response,
    Security,
)
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from api import kkbox
from api.access import key_header, load_access_key, may_enter
from api.schemas import (
    BatchResponse,
    Customer,
    HealthResponse,
    ModelResponse,
    PredictionResponse,
    to_raw_table,
    to_response,
)
from monitoring.prediction_log import PredictionLog
from monitoring.telco import telco_log_path
from src.features.kkbox_history import InvalidHistoryError
from src.models.telco_predictor import (
    CustomerPrediction,
    InvalidCustomerError,
    TelcoPredictor,
    load_telco_predictor,
)
from src.utils.config import load_config
from src.utils.logger import setup_logging

logger = logging.getLogger(__name__)

MAX_BATCH_SIZE = 1000


@asynccontextmanager
async def load_models_at_start(app: FastAPI) -> AsyncIterator[None]:
    """Load the models once. Without a Telco model, the service does not start."""
    config = load_config()
    setup_logging(config["logging"]["level"])
    app.state.access_key = load_access_key()
    version = config["datasets"]["telco"]["model_version"]
    app.state.predictor = load_telco_predictor(config, version)
    app.state.log = PredictionLog(telco_log_path(config))
    app.state.kkbox = kkbox.load_if_saved(config)
    logger.info("Serving Telco model %s", app.state.predictor.version)
    yield


app = FastAPI(
    title="Customer churn predictions",
    description="Churn risk, retention decision and reasons for customers of Telco "
    "and users of KKBox.",
    version="1.1.0",
    lifespan=load_models_at_start,
    dependencies=[Security(key_header)],
)
app.include_router(kkbox.router)


def get_predictor(request: Request) -> TelcoPredictor:
    return request.app.state.predictor


Predictor = Annotated[TelcoPredictor, Depends(get_predictor)]


class CustomerScorer:
    """Score customers and remember the predictions for monitoring."""

    def __init__(
        self, request: Request, predictor: Predictor, background: BackgroundTasks
    ) -> None:
        self._log: PredictionLog = request.app.state.log
        self._predictor = predictor
        self._background = background

    def score(self, customers: list[Customer]) -> list[PredictionResponse]:
        table = to_raw_table(customers)
        predictions = self._predictor.predict(table)
        # Runs after the response is sent, so the caller does not have to wait
        self._background.add_task(self._remember, table, predictions)
        version = self._predictor.version
        return [to_response(prediction, version) for prediction in predictions]

    def _remember(
        self, table: pd.DataFrame, predictions: list[CustomerPrediction]
    ) -> None:
        try:
            self._log.add_predictions(table, predictions, self._predictor.version)
        except (OSError, sqlite3.Error):
            # Monitoring must never stop the service from working
            logger.exception("Could not store %d predictions", len(predictions))


Scorer = Annotated[CustomerScorer, Depends()]


# Checks every path, so that a new one cannot be forgotten, and before the body is read
@app.middleware("http")
async def check_access(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    """Refuse requests without the right key, if the service has one."""
    given = request.headers.get(key_header.model.name)
    # Not request.url, because the caller can influence it with the Host header
    path = request.scope["path"]
    if may_enter(path, given, request.app.state.access_key):
        return await call_next(request)
    return JSONResponse({"detail": "Wrong or missing X-API-Key"}, status_code=401)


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
@app.exception_handler(InvalidHistoryError)
async def reject_invalid_customer(request: Request, error: ValueError) -> JSONResponse:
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
def predict(customer: Customer, scorer: Scorer) -> PredictionResponse:
    """Predict the churn risk of one customer."""
    return scorer.score([customer])[0]


@app.post("/predict/batch")
def predict_batch(
    customers: Annotated[
        list[Customer], Body(embed=True, min_length=1, max_length=MAX_BATCH_SIZE)
    ],
    scorer: Scorer,
) -> BatchResponse:
    """Predict the churn risk of up to 1,000 customers.

    For many customers, this is much faster than one request for each of them.
    """
    return BatchResponse(predictions=scorer.score(customers))

