import logging
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlsplit, urlunsplit
from uuid import uuid4

import cv2

from app.detection import annotate_frame
from app.live import LiveCameraService

logger = logging.getLogger(__name__)
ALLOWED_STREAM_SCHEMES = {"rtsp", "rtsps", "http", "https"}
MAX_ACTIVE_STREAMS = 4


def validate_stream_url(url: str) -> str:
    cleaned = url.strip()
    parsed = urlsplit(cleaned)
    if parsed.scheme.lower() not in ALLOWED_STREAM_SCHEMES:
        raise ValueError("Stream URL must start with rtsp://, rtsps://, http://, or https://")
    if not parsed.hostname:
        raise ValueError("Stream URL must include a valid host")
    return cleaned


def redact_stream_url(url: str) -> str:
    parsed = urlsplit(url)
    if not parsed.username and not parsed.password:
        return url
    host = parsed.hostname or ""
    if parsed.port:
        host = f"{host}:{parsed.port}"
    user = parsed.username or ""
    netloc = f"{user}:***@{host}" if parsed.password else f"{user}@{host}"
    return urlunsplit((parsed.scheme, netloc, parsed.path, parsed.query, parsed.fragment))


@dataclass
class _StreamWorker:
    stream_id: str
    camera_id: str
    url: str
    redacted_url: str
    sample_interval_seconds: float
    confidence_threshold: float | None
    fire_threshold: float | None = None
    smoke_threshold: float | None = None
    enhance_low_light: bool | None = None
    tiling: bool | None = None
    motion_filter: bool | None = None
    record_incident: bool = True
    created_at: str = ""
    status: str = "connecting"
    error: str | None = None
    frames_analyzed: int = 0
    last_frame_at: str | None = None
    last_inference_ms: float | None = None
    last_detections: list[dict[str, Any]] = field(default_factory=list)
    confirmed: bool = False
    confirmed_labels: list[str] = field(default_factory=list)
    last_incident_id: str | None = None
    latest_jpeg: bytes | None = None
    stop_event: threading.Event = field(default_factory=threading.Event)
    thread: threading.Thread | None = None


class StreamMonitorManager:
    def __init__(self, live_service: LiveCameraService) -> None:
        self._live = live_service
        self._workers: dict[str, _StreamWorker] = {}
        self._lock = threading.Lock()

    def start_stream(
        self,
        *,
        camera_id: str,
        url: str,
        sample_interval_seconds: float = 1.0,
        confidence_threshold: float | None = None,
        fire_threshold: float | None = None,
        smoke_threshold: float | None = None,
        enhance_low_light: bool | None = None,
        tiling: bool | None = None,
        motion_filter: bool | None = None,
        record_incident: bool = True,
    ) -> dict[str, Any]:
        validated_url = validate_stream_url(url)
        interval = max(0.25, min(10.0, float(sample_interval_seconds)))
        stream_id = uuid4().hex[:12]

        with self._lock:
            if len(self._workers) >= MAX_ACTIVE_STREAMS:
                raise RuntimeError(
                    f"Maximum of {MAX_ACTIVE_STREAMS} concurrent camera streams reached"
                )
            worker = _StreamWorker(
                stream_id=stream_id,
                camera_id=camera_id,
                url=validated_url,
                redacted_url=redact_stream_url(validated_url),
                sample_interval_seconds=interval,
                confidence_threshold=confidence_threshold,
                fire_threshold=fire_threshold,
                smoke_threshold=smoke_threshold,
                enhance_low_light=enhance_low_light,
                tiling=tiling,
                motion_filter=motion_filter,
                record_incident=record_incident,
                created_at=datetime.now(timezone.utc).isoformat(),
            )
            worker.thread = threading.Thread(
                target=self._run_worker,
                args=(worker,),
                name=f"stream-{stream_id}",
                daemon=True,
            )
            self._workers[stream_id] = worker
            worker.thread.start()
            return self._serialize(worker)

    def list_streams(self) -> list[dict[str, Any]]:
        with self._lock:
            return [self._serialize(worker) for worker in self._workers.values()]

    def get_snapshot(self, stream_id: str) -> bytes | None:
        with self._lock:
            worker = self._workers.get(stream_id)
            return worker.latest_jpeg if worker is not None else None

    def has_stream(self, stream_id: str) -> bool:
        with self._lock:
            return stream_id in self._workers

    def stop_stream(self, stream_id: str) -> bool:
        with self._lock:
            worker = self._workers.pop(stream_id, None)
        if worker is None:
            return False
        worker.stop_event.set()
        if worker.thread is not None:
            worker.thread.join(timeout=3.0)
        self._live.reset(worker.camera_id)
        return True

    def stop_all(self) -> None:
        with self._lock:
            workers = list(self._workers.values())
            self._workers.clear()
        for worker in workers:
            worker.stop_event.set()
        for worker in workers:
            if worker.thread is not None:
                worker.thread.join(timeout=2.0)
            self._live.reset(worker.camera_id)

    def _run_worker(self, worker: _StreamWorker) -> None:
        while not worker.stop_event.is_set():
            capture = cv2.VideoCapture(worker.url)
            if not capture.isOpened():
                capture.release()
                with self._lock:
                    worker.status = "reconnecting"
                    worker.error = "Could not open camera stream; retrying"
                worker.stop_event.wait(3.0)
                continue

            with self._lock:
                worker.status = "running"
                worker.error = None

            next_sample = 0.0
            try:
                while not worker.stop_event.is_set():
                    ok, frame = capture.read()
                    if not ok or frame is None:
                        with self._lock:
                            worker.status = "reconnecting"
                            worker.error = "Stream frame read interrupted; reconnecting"
                        break

                    now = time.monotonic()
                    if now < next_sample:
                        continue
                    next_sample = now + worker.sample_interval_seconds

                    result = self._live.analyze_frame(
                        frame,
                        camera_id=worker.camera_id,
                        record_incident=worker.record_incident,
                        confidence_threshold=worker.confidence_threshold,
                        fire_threshold=worker.fire_threshold,
                        smoke_threshold=worker.smoke_threshold,
                        enhance_low_light=worker.enhance_low_light,
                        tiling=worker.tiling,
                        motion_filter=worker.motion_filter,
                    )
                    detections = result["detections"]
                    status_tag = (
                        f"CONFIRMED: {', '.join(result['confirmed_labels']).upper()}"
                        if result["confirmed"]
                        else (f"CANDIDATE ({len(detections)})" if detections else "CLEAR")
                    )
                    hud = f"STREAM {worker.camera_id} | {status_tag} | {result['inference_ms']}ms"
                    annotated = annotate_frame(frame, detections, hud_text=hud)
                    encoded_ok, encoded = cv2.imencode(
                        ".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 82]
                    )

                    with self._lock:
                        worker.frames_analyzed += 1
                        worker.last_frame_at = datetime.now(timezone.utc).isoformat()
                        worker.last_inference_ms = result["inference_ms"]
                        worker.last_detections = detections
                        worker.confirmed = result["confirmed"]
                        worker.confirmed_labels = result["confirmed_labels"]
                        if result["incident_id"]:
                            worker.last_incident_id = result["incident_id"]
                        if encoded_ok:
                            worker.latest_jpeg = encoded.tobytes()
            except (OSError, RuntimeError, ValueError, cv2.error) as exc:
                logger.exception("Stream worker error for %s", worker.stream_id)
                with self._lock:
                    worker.status = "error"
                    worker.error = str(exc)
            finally:
                capture.release()

            if not worker.stop_event.is_set():
                worker.stop_event.wait(3.0)

        with self._lock:
            worker.status = "stopped"

    @staticmethod
    def _serialize(worker: _StreamWorker) -> dict[str, Any]:
        return {
            "stream_id": worker.stream_id,
            "camera_id": worker.camera_id,
            "url": worker.redacted_url,
            "status": worker.status,
            "error": worker.error,
            "sample_interval_seconds": worker.sample_interval_seconds,
            "confidence_threshold": worker.confidence_threshold,
            "record_incident": worker.record_incident,
            "frames_analyzed": worker.frames_analyzed,
            "last_frame_at": worker.last_frame_at,
            "last_inference_ms": worker.last_inference_ms,
            "last_detections": worker.last_detections,
            "confirmed": worker.confirmed,
            "confirmed_labels": worker.confirmed_labels,
            "last_incident_id": worker.last_incident_id,
            "has_snapshot": worker.latest_jpeg is not None,
            "created_at": worker.created_at,
        }
