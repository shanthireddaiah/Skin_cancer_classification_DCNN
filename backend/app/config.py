"""Configuration is read from project-root .env or the deployment environment."""
import os
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")
def enabled(name, default=False):
    return os.getenv(name, str(default)).lower() in {"true", "1", "yes"}

class Settings:
    root = ROOT
    data_dir = ROOT / "data"
    runtime = ROOT / "runtime"
    models_dir = ROOT / "models"
    database_url = os.getenv("DATABASE_URL", "").strip()
    auto_create_tables = enabled("AUTO_CREATE_TABLES")
    cookie_secure = enabled("COOKIE_SECURE")
    app_origin = os.getenv("APP_ORIGIN", "").rstrip("/")
    min_password_length = max(
        6,
        min(
            int(os.getenv("MIN_PASSWORD_LENGTH", "12" if (cookie_secure or bool(app_origin)) else "6")),
            64,
        ),
    )
    session_hours = max(1, min(int(os.getenv("SESSION_HOURS", "12")), 48))
    max_upload_bytes = max(1, min(int(os.getenv("MAX_UPLOAD_MB", "8")), 20)) * 1024 * 1024
    gemini_api_key = os.getenv("GEMINI_API_KEY", "").strip()
    gemini_model = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
    embedding_model = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
    dist = ROOT / "frontend" / "dist"

settings = Settings()
settings.runtime.mkdir(parents=True, exist_ok=True)
