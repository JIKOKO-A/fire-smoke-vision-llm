import logging
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import cv2
import httpx
import numpy as np

from app.config import Settings
from app.contracts import ConfirmedIncidentEvent
from app.detection import YoloDetector, annotate_frame, invoke_detector
from app.domain import Detection
from app.messaging import IncidentEventHandler, MqttRuntime
from app.repository import IncidentRepository
from app.temporal import MotionVerifier, TemporalConfirmer

logger = logging.getLogger(__name__)
MAX_TIMELINE_POINTS = 600


class VideoProcessor:
    def __init__(
        self,
        settings: Settings,
        detector: YoloDetector,
        repository: IncidentRepository,
        event_handler: IncidentEventHandler,
        mqtt_runtime: MqttRuntime | None,
    ) -> None:
        self._settings = settings
        self._detector = detector
        self._repository = repository
        self._event_handler = event_handler
        self._mqtt_runtime = mqtt_runtime

    def process(
        self,
        analysis_id: str,
        video_path: Path,
        *,
        fire_threshold: float | None = None,
        smoke_threshold: float | None = None,
        enhance_low_light: bool | None = None,
        tiling: bool | None = None,
        motion_filter: bool | None = None,
    ) -> None:
        self._repository.set_analysis_status(analysis_id, "processing")
        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            capture.release()
            raise ValueError("The uploaded file could not be opened as a video")

        confirmer = TemporalConfirmer(
            self._settings.confirmation_window,
            self._settings.min_positive_frames,
            min_spatial_iou=self._settings.min_spatial_iou,
        )
        use_motion = (
            self._settings.motion_filter_enabled if motion_filter is None else bool(motion_filter)
        )
        motion_verifier = MotionVerifier() if use_motion else None
        active_labels: set[str] = set()
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        frame_step = max(1, round(fps * self._settings.sample_interval_seconds)) if fps > 0 else 1
        timeline: list[dict[str, object]] = []
        frame_index = -1
        try:
            while True:
                success, frame = capture.read()
                if not success:
                    break
                frame_index += 1
                if frame_index == 0 and (width <= 0 or height <= 0):
                    height, width = frame.shape[:2]
                if frame_index % frame_step != 0:
                    continue

                detections = invoke_detector(
                    self._detector,
                    frame,
                    fire_threshold=fire_threshold,
                    smoke_threshold=smoke_threshold,
                    enhance_low_light=enhance_low_light,
                    tiling=tiling,
                )
                if motion_verifier is not None:
                    detections = motion_verifier.filter(frame, detections)
                confirmed = confirmer.add(detections)
                timestamp = frame_index / fps if fps > 0 else 0.0
                if detections and len(timeline) < MAX_TIMELINE_POINTS:
                    timeline.append(
                        {
                            "t": round(timestamp, 2),
                            "frame": frame_index,
                            "confirmed": bool(confirmed),
                            "detections": [
                                {
                                    "label": detection.label,
                                    "confidence": round(detection.confidence, 4),
                                    "bbox": list(detection.xyxy),
                                }
                                for detection in detections
                            ],
                        }
                    )
                if confirmed:
                    self._record_new_incidents(
                        analysis_id,
                        frame,
                        frame_index,
                        timestamp,
                        confirmed,
                        active_labels,
                        confirmer,
                    )
                elif not confirmer.has_recent_positives:
                    confirmer.reset()
                    active_labels.clear()
        finally:
            capture.release()

        if frame_index < 0:
            raise ValueError("The uploaded video contains no readable frames")

        total_frames = frame_index + 1
        duration_seconds = round(total_frames / fps, 2) if fps > 0 else 0.0
        self._repository.save_analysis_timeline(
            analysis_id,
            duration_seconds=duration_seconds,
            fps=round(fps, 2),
            frame_count=total_frames,
            width=width,
            height=height,
            timeline=timeline,
        )
        self._repository.set_analysis_status(analysis_id, "completed")

    def _record_new_incidents(
        self,
        analysis_id: str,
        frame: np.ndarray,
        frame_index: int,
        timestamp: float,
        detections: tuple[Detection, ...],
        active_labels: set[str],
        confirmer: TemporalConfirmer,
    ) -> None:
        new_detections = tuple(
            detection for detection in detections if detection.label not in active_labels
        )
        if not new_detections:
            return

        event_id = str(uuid4())
        evidence_path = self._save_evidence(
            analysis_id,
            frame_index,
            frame,
            new_detections,
        )
        event = ConfirmedIncidentEvent(
            event_id=event_id,
            analysis_id=analysis_id,
            camera_id=self._settings.camera_id,
            occurred_at=datetime.now(timezone.utc),
            timestamp_seconds=timestamp,
            frame_index=frame_index,
            model={
                "name": self._settings.model_path.stem,
                "version": self._settings.model_version,
            },
            decision={
                "positive_frames": min(
                    confirmer.positive_frames_for(detection.label) for detection in new_detections
                ),
                "window_frames": self._settings.confirmation_window,
            },
            detections=[
                {
                    "label": detection.label,
                    "confidence": detection.confidence,
                    "bbox": detection.xyxy,
                }
                for detection in new_detections
            ],
            evidence_group_id=str(event_id),
        )
        active_labels.update(detection.label for detection in new_detections)
        if self._mqtt_runtime is None:
            self._event_handler.handle(event, evidence_path)
            return
        try:
            self._mqtt_runtime.publish(event, evidence_path)
        except (OSError, RuntimeError, TimeoutError, httpx.HTTPError):
            logger.exception("Could not publish event %s; persisting locally", event_id)
            self._event_handler.handle(event, evidence_path)

    def _save_evidence(
        self,
        analysis_id: str,
        frame_index: int,
        frame: np.ndarray,
        detections: tuple[Detection, ...],
    ) -> Path:
        evidence_dir = self._settings.evidence_dir / analysis_id
        evidence_dir.mkdir(parents=True, exist_ok=True)
        path = evidence_dir / f"incident_{frame_index}.jpg"
        annotated = annotate_frame(frame, detections)
        if not cv2.imwrite(str(path), annotated):
            raise OSError(f"Could not save evidence image: {path}")
        return path
