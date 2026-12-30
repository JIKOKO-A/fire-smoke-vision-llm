from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "Fire and Smoke Detection API"
    database_path: Path = Path("data/fire_smoke.db")
    database_url: str | None = None
    upload_dir: Path = Path("data/uploads")
    evidence_dir: Path = Path("data/evidence")
    max_upload_mb: int = Field(default=200, gt=0)
    model_path: Path = Path("models/fire_smoke_best.pt")
    model_version: str = "1.0"
    confidence_threshold: float = Field(default=0.35, ge=0.0, le=1.0)
    fire_confidence_threshold: float | None = Field(default=None, ge=0.05, le=0.99)
    smoke_confidence_threshold: float | None = Field(default=None, ge=0.05, le=0.99)
    nms_iou_threshold: float = Field(default=0.45, ge=0.1, le=0.95)
    min_box_area_ratio: float = Field(default=0.0004, ge=0.0, le=0.5)
    min_spatial_iou: float = Field(default=0.10, ge=0.0, le=1.0)
    enhance_low_light: bool = True
    tiling_enabled: bool = False
    motion_filter_enabled: bool = False
    sample_interval_seconds: float = Field(default=0.5, gt=0.0)
    confirmation_window: int = Field(default=5, gt=0)
    min_positive_frames: int = Field(default=3, gt=0)
    incident_cooldown_seconds: int = Field(default=120, ge=0)
    camera_id: str = "uploaded-video"

    mqtt_enabled: bool = False
    mqtt_host: str = "localhost"
    mqtt_port: int = Field(default=1883, gt=0, le=65535)
    mqtt_topic: str = "fire/alerts/+"
    mqtt_client_id: str = "fire-smoke-api"
    mqtt_username: str | None = None
    mqtt_password: str | None = None
    internal_api_base_url: str = "http://127.0.0.1:8000"
    internal_api_token: str | None = None
    public_api_base_url: str = "http://127.0.0.1:8000"

    n8n_webhook_url: str | None = None
    telegram_bot_token: str | None = None
    telegram_chat_id: str | None = None
    api_access_token: str | None = None

    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:3b"
    safety_documents_dir: Path = Path("docs/safety")
    genai_enabled: bool = False

    smtp_host: str | None = None
    smtp_port: int = Field(default=587, gt=0, le=65535)
    smtp_username: str | None = None
    smtp_password: str | None = None
    smtp_from: str | None = None
    alert_email_to: str | None = None

    @field_validator("fire_confidence_threshold", "smoke_confidence_threshold", mode="before")
    @classmethod
    def _empty_str_to_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @model_validator(mode="after")
    def validate_confirmation_window(self) -> "Settings":
        if self.min_positive_frames > self.confirmation_window:
            raise ValueError("MIN_POSITIVE_FRAMES cannot exceed CONFIRMATION_WINDOW")
        if self.mqtt_enabled and not self.internal_api_token:
            raise ValueError("INTERNAL_API_TOKEN must be set when MQTT is enabled")
        return self

    @property
    def email_alerts_enabled(self) -> bool:
        return bool(self.smtp_host and self.smtp_from and self.alert_email_to)

    @property
    def notifications_configured(self) -> bool:
        return bool(self.notification_channels)

    @property
    def telegram_alerts_enabled(self) -> bool:
        return bool(self.telegram_bot_token and self.telegram_chat_id)

    @property
    def notification_channels(self) -> frozenset[str]:
        channels = set()
        if self.telegram_alerts_enabled:
            channels.add("telegram")
        if self.n8n_webhook_url:
            channels.add("n8n")
        if self.email_alerts_enabled:
            channels.add("email")
        return frozenset(channels)

    @property
    def effective_fire_threshold(self) -> float:
        return (
            self.fire_confidence_threshold
            if self.fire_confidence_threshold is not None
            else self.confidence_threshold
        )

    @property
    def effective_smoke_threshold(self) -> float:
        return (
            self.smoke_confidence_threshold
            if self.smoke_confidence_threshold is not None
            else self.confidence_threshold
        )

    @property
    def effective_database_url(self) -> str:
        if self.database_url:
            return self.database_url
        return f"sqlite:///{self.database_path.as_posix()}"


@lru_cache
def get_settings() -> Settings:
    return Settings()
