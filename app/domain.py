from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Detection:
    label: str
    confidence: float
    xyxy: tuple[int, int, int, int]


@dataclass(frozen=True)
class FrameResult:
    frame_index: int
    timestamp_seconds: float
    detections: tuple[Detection, ...]


@dataclass(frozen=True)
class ConfirmedIncident:
    label: str
    confidence: float
    timestamp_seconds: float
    frame_index: int
    evidence_path: Path
