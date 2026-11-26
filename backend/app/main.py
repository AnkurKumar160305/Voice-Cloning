"""Master FastAPI Application for Voice Deepfake & Cloning Impersonation Attack Detection.
Integrates ML model registry, real-time WebSocket inference, cybersecurity risk engine,
MongoDB/fallback persistence, and RESTful APIs.
"""

import os
from contextlib import asynccontextmanager
from fastapi import FastAPI, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.config import settings
from app.core.database import db_manager
from app.core.logging import logger
from app.models.registry import model_registry

from app.api.routes_audio import router as audio_router
from app.api.routes_models import router as models_router
from app.api.routes_security import router as security_router
from app.api.websocket_stream import router as ws_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initializes database connections and model checkpoints on application startup."""
    logger.info("Initializing VoiceShield-AI Core Services...")
    await db_manager.connect()
    logger.info(f"Active Detection Model: {model_registry.active_model_id} on {model_registry.device}")
    yield
    logger.info("Shutting down VoiceShield-AI services...")
    await db_manager.disconnect()


app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description="Real-Time Detection and Prevention of Voice Cloning Impersonation Attacks Using Deep Learning",
    lifespan=lifespan,
)

# CORS Configuration for React/Vite Frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount Static Figures/Reports Directory
reports_figures_dir = os.path.join(settings.REPORTS_DIR, "figures")
os.makedirs(reports_figures_dir, exist_ok=True)
app.mount("/reports/figures", StaticFiles(directory=reports_figures_dir), name="figures")

# Include Modular Routers
app.include_router(audio_router, prefix=settings.API_PREFIX)
app.include_router(models_router, prefix=settings.API_PREFIX)
app.include_router(security_router, prefix=settings.API_PREFIX)
app.include_router(ws_router)  # Includes /ws/audio-stream directly at root or prefix


@app.get("/")
async def root():
    return {
        "system": settings.PROJECT_NAME,
        "version": settings.VERSION,
        "status": "OPERATIONAL",
        "active_model": model_registry.active_model_id,
        "device": str(model_registry.device),
        "docs_url": "/docs",
    }


@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "mongo_connected": db_manager.is_connected_mongo,
        "active_model": model_registry.active_model_id,
    }
