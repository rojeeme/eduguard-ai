"""Runtime configuration for EduGuard AI."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Environment-backed settings with conservative upload defaults."""

    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_prefix="EDUGUARD_",
        extra="ignore",
        protected_namespaces=(),
    )

    app_name: str = "EduGuard AI"
    model_dir: Path = BASE_DIR / "models"
    feature_metadata_path: Path = BASE_DIR / "app" / "data" / "feature_metadata.json"
    max_upload_bytes: int = Field(default=5_000_000, ge=1_024, le=50_000_000)
    max_batch_rows: int = Field(default=2_000, ge=1, le=20_000)
    explanation_factors: int = Field(default=5, ge=1, le=20)


@lru_cache
def get_settings() -> Settings:
    return Settings()
