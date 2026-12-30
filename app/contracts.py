from datetime import datetime, timezone
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class EventModelInfo(BaseModel):
    name: str
    version: str


class EventDecision(BaseModel):
    status: Literal["confirmed"] = "confirmed"
    positive_frames: int = Field(gt=0)
    window_frames: int = Field(gt=0)

    @model_validator(mode="after")
    def positive_count_fits_window(self) -> "EventDecision":
        if self.positive_frames > self.window_frames:
            raise ValueError("positive_frames cannot exceed window_frames")
        return self


class EventDetection(BaseModel):
    label: Literal["fire", "smoke"]
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: tuple[int, int, int, int]


class ConfirmedIncidentEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"] = "1.0"
    event_id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    analysis_id: UUID | None = None
    camera_id: str = Field(min_length=1, max_length=255)
    occurred_at: datetime
    timestamp_seconds: float = Field(ge=0.0)
    frame_index: int = Field(ge=0)
    model: EventModelInfo
    decision: EventDecision
    detections: list[EventDetection] = Field(min_length=1)
    evidence_group_id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")

    @field_validator("occurred_at")
    @classmethod
    def require_timezone_and_normalize_utc(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("occurred_at must include a timezone")
        return value.astimezone(timezone.utc)
