import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any
from uuid import uuid4

import cv2
import httpx
import numpy as np

from app.config import Settings
from app.contracts import ConfirmedIncidentEvent
from app.detection import YoloDetector, annotate_frame, invoke_detector
from app.domain import Detection
from app.messaging import IncidentEventHandler, MqttRuntime
from app.temporal import MotionVerifier, TemporalConfirmer

logger = logging.getLogger(__name__)
MAX_LIVE_SESSIONS = 32


@dataclass
class _LiveSession:
    confirmer: TemporalConfirmer
    motion_verifier: MotionVerifier = field(default_factory=MotionVerifier)
    frame_index: int = 0
    last_activity: float = field(default_factory=time.monotonic)
    last_incident_at: float | None = None
    last_incident_id: str | None = None
    last_incident_labels: set[str] = field(default_factory=set)


class LiveCameraService:
    def __init__(
        self,
        settings: Settings,
        detector: YoloDetector,
        event_handler: IncidentEventHandler,
        mqtt_runtime: MqttRuntime | None,
    ) -> None:
        self._settings = settings
        self._detector = detector
        self._event_handler = event_handler
        self._mqtt_runtime = mqtt_runtime
        self._sessions: dict[str, _LiveSession] = {}
        self._lock = Lock()

    def analyze_frame(
        self,
        frame: np.ndarray,
        *,
        camera_id: str,
        record_incident: bool = False,
        confidence_threshold: float | None = None,
        fire_threshold: float | None = None,
        smoke_threshold: float | None = None,
        enhance_low_light: bool | None = None,
        tiling: bool | None = None,
        motion_filter: bool | None = None,
        roi: tuple[float, float, float, float] | None = None,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        raw_detections = invoke_detector(
            self._detector,
            frame,
            confidence_threshold=confidence_threshold,
            fire_threshold=fire_threshold,
            smoke_threshold=smoke_threshold,
            enhance_low_light=enhance_low_light,
            tiling=tiling,
        )
        height, width = frame.shape[:2]
        detections = (
            _filter_detections_by_roi(raw_detections, roi, width, height)
            if roi is not None
            else raw_detections
        )
        use_motion = (
            self._settings.motion_filter_enabled if motion_filter is None else bool(motion_filter)
        )
        inference_ms = round((time.perf_counter() - started) * 1000.0, 1)

        now_mono = time.monotonic()
        incident_to_emit: tuple[str, int, tuple[Detection, ...], int] | None = None
        incident_id: str | None = None
        cooldown_active = False

        with self._lock:
            session = self._get_or_create_session(camera_id, now_mono)
            session.frame_index += 1
            session.last_activity = now_mono
            frame_index = session.frame_index

            if use_motion:
                detections = session.motion_verifier.filter(frame, detections)
            else:
                session.motion_verifier.reset()

            confirmed = session.confirmer.add(detections)
            positive_counts = session.confirmer.positive_frames_by_label
            if not confirmed and not session.confirmer.has_recent_positives:
                session.confirmer.reset()
                positive_counts = {}

            if confirmed and record_incident:
                confirmed_label_set = {item.label for item in confirmed}
                cooldown = self._settings.incident_cooldown_seconds
                within_cooldown = (
                    session.last_incident_at is not None
                    and cooldown > 0
                    and (now_mono - session.last_incident_at) < cooldown
                )
                has_new_label = not confirmed_label_set.issubset(session.last_incident_labels)
                if not within_cooldown or has_new_label:
                    event_id = str(uuid4())
                    min_positive = min(
                        session.confirmer.positive_frames_for(item.label) for item in confirmed
                    )
                    session.last_incident_at = now_mono
                    session.last_incident_id = event_id
                    session.last_incident_labels = (
                        session.last_incident_labels | confirmed_label_set
                        if within_cooldown
                        else confirmed_label_set
                    )
                    incident_to_emit = (event_id, frame_index, confirmed, min_positive)
                    incident_id = event_id
                else:
                    cooldown_active = True
                    incident_id = session.last_incident_id

        incident_recorded = False
        if incident_to_emit is not None:
            event_id, emitted_frame_index, confirmed_detections, min_positive = incident_to_emit
            self._emit_incident(
                event_id=event_id,
                camera_id=camera_id,
                frame=frame,
                frame_index=emitted_frame_index,
                detections=confirmed_detections,
                positive_frames=min_positive,
                roi=roi,
            )
            incident_recorded = True

        confirmed_labels = sorted({item.label for item in confirmed}) if confirmed else []
        base_fire = (
            self._settings.effective_fire_threshold
            if confidence_threshold is None
            else float(confidence_threshold)
        )
        base_smoke = (
            self._settings.effective_smoke_threshold
            if confidence_threshold is None
            else float(confidence_threshold)
        )
        effective_fire = max(
            0.05, min(0.99, float(fire_threshold if fire_threshold is not None else base_fire))
        )
        effective_smoke = max(
            0.05, min(0.99, float(smoke_threshold if smoke_threshold is not None else base_smoke))
        )
        effective_threshold = min(effective_fire, effective_smoke)
        return {
            "camera_id": camera_id,
            "frame_index": frame_index,
            "frame_width": width,
            "frame_height": height,
            "inference_ms": inference_ms,
            "confidence_threshold": round(effective_threshold, 2),
            "fire_confidence_threshold": round(effective_fire, 2),
            "smoke_confidence_threshold": round(effective_smoke, 2),
            "enhance_low_light": (
                self._settings.enhance_low_light
                if enhance_low_light is None
                else bool(enhance_low_light)
            ),
            "tiling": self._settings.tiling_enabled if tiling is None else bool(tiling),
            "motion_filter": use_motion,
            "roi": list(roi) if roi is not None else None,
            "detections": [
                {
                    "label": item.label,
                    "confidence": round(item.confidence, 4),
                    "bbox": list(item.xyxy),
                }
                for item in detections
            ],
            "confirmed": bool(confirmed),
            "confirmed_labels": confirmed_labels,
            "confirmation": {
                "window_frames": self._settings.confirmation_window,
                "min_positive_frames": self._settings.min_positive_frames,
                "positive_frames": positive_counts,
            },
            "incident_id": incident_id,
            "incident_recorded": incident_recorded,
            "cooldown_active": cooldown_active,
        }

    def reset(self, camera_id: str) -> None:
        with self._lock:
            self._sessions.pop(camera_id, None)

    def _get_or_create_session(self, camera_id: str, now_mono: float) -> _LiveSession:
        session = self._sessions.get(camera_id)
        if session is not None:
            return session
        if len(self._sessions) >= MAX_LIVE_SESSIONS:
            oldest_key = min(self._sessions, key=lambda key: self._sessions[key].last_activity)
            self._sessions.pop(oldest_key, None)
        session = _LiveSession(
            confirmer=TemporalConfirmer(
                self._settings.confirmation_window,
                self._settings.min_positive_frames,
                min_spatial_iou=self._settings.min_spatial_iou,
            ),
            last_activity=now_mono,
        )
        self._sessions[camera_id] = session
        return session

    def _emit_incident(
        self,
        *,
        event_id: str,
        camera_id: str,
        frame: np.ndarray,
        frame_index: int,
        detections: tuple[Detection, ...],
        positive_frames: int,
        roi: tuple[float, float, float, float] | None = None,
    ) -> None:
        evidence_path = self._save_evidence(event_id, frame, detections, roi=roi)
        event = ConfirmedIncidentEvent(
            event_id=event_id,
            analysis_id=None,
            camera_id=camera_id,
            occurred_at=datetime.now(timezone.utc),
            timestamp_seconds=0.0,
            frame_index=frame_index,
            model={
                "name": self._settings.model_path.stem,
                "version": self._settings.model_version,
            },
            decision={
                "positive_frames": positive_frames,
                "window_frames": self._settings.confirmation_window,
            },
            detections=[
                {
                    "label": item.label,
                    "confidence": item.confidence,
                    "bbox": item.xyxy,
                }
                for item in detections
            ],
            evidence_group_id=event_id,
        )
        if self._mqtt_runtime is None:
            self._event_handler.handle(event, evidence_path)
            return
        try:
            self._mqtt_runtime.publish(event, evidence_path)
        except (OSError, RuntimeError, TimeoutError, httpx.HTTPError):
            logger.exception("Could not publish live camera event %s; persisting locally", event_id)
            self._event_handler.handle(event, evidence_path)

    def _save_evidence(
        self,
        event_id: str,
        frame: np.ndarray,
        detections: tuple[Detection, ...],
        *,
        roi: tuple[float, float, float, float] | None = None,
    ) -> Path:
        evidence_dir = self._settings.evidence_dir / "live"
        evidence_dir.mkdir(parents=True, exist_ok=True)
        path = evidence_dir / f"{event_id}.jpg"
        annotated = annotate_frame(frame, detections, roi=roi)
        if not cv2.imwrite(str(path), annotated):
            raise OSError(f"Could not save live evidence image: {path}")
        return path


def _filter_detections_by_roi(
    detections: tuple[Detection, ...],
    roi: tuple[float, float, float, float],
    width: int,
    height: int,
) -> tuple[Detection, ...]:
    rx1, ry1, rx2, ry2 = roi[0] * width, roi[1] * height, roi[2] * width, roi[3] * height
    kept: list[Detection] = []
    for item in detections:
        x1, y1, x2, y2 = item.xyxy
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        if rx1 <= cx <= rx2 and ry1 <= cy <= ry2:
            kept.append(item)
            continue
        inter_w = max(0.0, min(x2, rx2) - max(x1, rx1))
        inter_h = max(0.0, min(y2, ry2) - max(y1, ry1))
        box_area = max(1.0, float((x2 - x1) * (y2 - y1)))
        if (inter_w * inter_h) / box_area >= 0.25:
            kept.append(item)
    return tuple(kept)
