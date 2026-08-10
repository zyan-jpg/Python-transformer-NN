"""
app/main.py

FastAPI application lifecycle: startup loads the neural ranker into
VRAM/CPU and initializes DB tables; shutdown disposes the DB pool.
"""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.v1.router import api_router
from app.core.config import get_settings
from app.core.database import dispose_engine, init_models
from app.models.schemas import ErrorResponse
from app.services.ranker import init_ranker

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting up %s (%s)", settings.APP_NAME, settings.ENVIRONMENT)
    await init_models()
    init_ranker()  # loads ~100M param model into VRAM/CPU once, reused per request
    logger.info("Startup complete — ready to serve.")
    yield
    logger.info("Shutting down — disposing DB engine.")
    await dispose_engine()


app = FastAPI(
    title=settings.APP_NAME,
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"] if settings.DEBUG else [],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_router)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content=ErrorResponse(
            error_code="VALIDATION_ERROR",
            message="Request validation failed.",
            detail=str(exc.errors()),
        ).model_dump(),
    )


@app.get("/healthz", tags=["meta"])
async def healthcheck() -> dict:
    return {"status": "ok", "app": settings.APP_NAME}
