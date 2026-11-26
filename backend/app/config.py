"""Application Configuration for Voice Cloning Impersonation Detection System.
Defines security, ML model, feature extraction, and risk threshold parameters.
"""

import os
from typing import List
from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    # App Settings
    PROJECT_NAME: str = "VoiceShield-AI"
    VERSION: str = "1.0.0"
    ENVIRONMENT: str = "production"
    API_PREFIX: str = "/api"
    DEBUG: bool = False
    
    # Security & Auth
    SECRET_KEY: str = Field(default="super-secret-cybersecurity-deepfake-key-change-in-prod-2026", env="SECRET_KEY")
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60 * 24  # 24 hours
    ADMIN_USERNAME: str = "security_admin"
    ADMIN_PASSWORD: str = "Admin@VoiceShield2026"
    
    # Database
    MONGODB_URI: str = Field(default="mongodb://localhost:27017", env="MONGODB_URI")
    DATABASE_NAME: str = "voice_cloning_security"
    STORAGE_DIR: str = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
    CHECKPOINTS_DIR: str = os.path.join(os.path.dirname(os.path.dirname(__file__)), "checkpoints")
    REPORTS_DIR: str = os.path.join(os.path.dirname(os.path.dirname(__file__)), "reports")
    
    # Audio Preprocessing Parameters
    SAMPLE_RATE: int = 16000
    AUDIO_DURATION_SECONDS: float = 3.0
    TARGET_NUM_SAMPLES: int = 48000  # 16000 * 3.0
    N_MFCC: int = 40
    N_FFT: int = 1024
    HOP_LENGTH: int = 512
    N_MELS: int = 80
    SILENCE_DB_THRESHOLD: float = 25.0
    
    # Real-Time WebSocket Streaming Parameters
    CHUNK_DURATION_MS: int = 500  # 500ms chunks from client
    STREAM_WINDOW_SIZE: int = 5   # aggregate 5 consecutive chunks for temporal smoothing
    STREAM_OVERLAP_RATIO: float = 0.5
    
    # Risk Engine Thresholds (Probability of Synthetic / Spoof)
    RISK_THRESHOLD_LOW: float = 0.35      # 0.00 - 0.35: LOW Risk (Genuine)
    RISK_THRESHOLD_MEDIUM: float = 0.60   # 0.35 - 0.60: MEDIUM Risk (Suspicious, Step-up Auth)
    RISK_THRESHOLD_HIGH: float = 0.85     # 0.60 - 0.85: HIGH Risk (Hold Auth, Security Alert)
    # > 0.85: CRITICAL Risk (Immediate Reject, Log Attack Incident)
    
    # Multi-Factor Verification Defaults
    MFA_REQUIRED_ABOVE_RISK: str = "MEDIUM"
    DATA_RETENTION_DAYS: int = 90
    REQUIRE_CONSENT: bool = True
    
    # CORS
    CORS_ORIGINS: List[str] = [
        "http://localhost:3000",
        "http://localhost:5173",
        "http://127.0.0.1:3000",
        "http://127.0.0.1:5173",
        "*"
    ]

    class Config:
        env_file = ".env"
        case_sensitive = True


settings = Settings()

# Ensure directories exist
os.makedirs(settings.STORAGE_DIR, exist_ok=True)
os.makedirs(settings.CHECKPOINTS_DIR, exist_ok=True)
os.makedirs(settings.REPORTS_DIR, exist_ok=True)
os.makedirs(os.path.join(settings.REPORTS_DIR, "figures"), exist_ok=True)
