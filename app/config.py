from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(ROOT_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    snwolley_api_key: str = ""
    snwolley_api_url: str = (
        "https://v1.snwolley.ai/v1/chat/completions/assignment"
    )
    app_secret_key: str = "dev-secret-change-me"
    database_path: str = "data/platform.db"
    log_level: str = "INFO"
    data_seed: int = 42
    n_customers: int = 5000
    model_dir: str = "artifacts"
    cache_dir: str = "artifacts/ai_cache"
    max_upload_mb: int = 512
    max_synthetic_rows: int = 250000
    max_rows: int | None = None
    sql_query_timeout_seconds: int = 10
    max_analysis_rows: int = 10000
    allowed_extensions: str = "zip,csv,xlsx"
    storage_dir: str = "storage"

    @property
    def db_path(self) -> Path:
        path = Path(self.database_path)
        if not path.is_absolute():
            path = ROOT_DIR / path
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def model_path(self) -> Path:
        path = Path(self.model_dir)
        if not path.is_absolute():
            path = ROOT_DIR / path
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def ai_cache_path(self) -> Path:
        path = Path(self.cache_dir)
        if not path.is_absolute():
            path = ROOT_DIR / path
        path.mkdir(parents=True, exist_ok=True)
        return path


@lru_cache
def get_settings() -> Settings:
    return Settings()
