import csv
import hmac
import io
import json
import logging
import re
import smtplib
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path, PureWindowsPath
from typing import Annotated, Literal
from uuid import uuid4

import cv2
import httpx
import numpy as np
from fastapi import (
    BackgroundTasks,
    FastAPI,
    File,
    Form,
    Header,
    HTTPException,
    Request,
    UploadFile,
    status,
)
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError, model_validator
from sqlalchemy.exc import SQLAlchemyError
from starlette.concurrency import run_in_threadpool

from app.config import Settings, get_settings
from app.contracts import ConfirmedIncidentEvent
from app.detection import YoloDetector, annotate_frame
from app.events import EventBroker
from app.live import LiveCameraService
from app.messaging import IncidentEventHandler, IncidentNotifier, MqttRuntime
from app.nlp import AssistantAnswer, IncidentNlpService
from app.processor import VideoProcessor
from app.repository import IncidentRepository
from app.streams import StreamMonitorManager, validate_stream_url

logger = logging.getLogger(__name__)
SUPPORTED_VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv"}
VIDEO_MEDIA_TYPES = {
    ".mp4": "video/mp4",
    ".mov": "video/quicktime",
    ".avi": "video/x-msvideo",
    ".mkv": "video/x-matroska",
}
UPLOAD_CHUNK_BYTES = 1024 * 1024
MAX_LIVE_FRAME_BYTES = 5 * 1024 * 1024
SAFE_CAMERA_ID_PATTERN = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")


class AnalysisAccepted(BaseModel):
    analysis_id: str
    status: str


class HealthResponse(BaseModel):
    status: str
    model_ready: bool
    message: str
    mqtt_enabled: bool
    genai_enabled: bool
    notifications_configured: bool
    detection_config: dict[str, float | int | bool] = Field(default_factory=dict)


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=1000)


class AssistantQuestion(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    history: list[ChatTurn] = Field(default_factory=list, max_length=10)


class ReportRetryRequest(BaseModel):
    language: Literal["en", "fr"] = "en"


class LiveResetRequest(BaseModel):
    camera_id: str = Field(default="live-webcam", min_length=1, max_length=64)


class IncidentReviewRequest(BaseModel):
    review_status: Literal["open", "confirmed", "false_alarm"]
    review_note: str | None = Field(default=None, max_length=500)


class StreamCreateRequest(BaseModel):
    camera_id: str = Field(min_length=1, max_length=64)
    url: str = Field(min_length=8, max_length=1024)
    sample_interval_seconds: float = Field(default=1.0, ge=0.25, le=10.0)
    confidence_threshold: float | None = Field(default=None, ge=0.05, le=0.99)
    fire_confidence_threshold: float | None = Field(default=None, ge=0.05, le=0.99)
    smoke_confidence_threshold: float | None = Field(default=None, ge=0.05, le=0.99)
    enhance_low_light: bool | None = None
    tiling: bool | None = None
    motion_filter: bool | None = None
    record_incident: bool = True


class PeriodicReportRequest(BaseModel):
    period_start: datetime
    period_end: datetime
    language: Literal["en", "fr"] = "en"

    @model_validator(mode="after")
    def validate_period(self) -> "PeriodicReportRequest":
        if self.period_start.tzinfo is None or self.period_end.tzinfo is None:
            raise ValueError("period_start and period_end must include a timezone")
        if self.period_end <= self.period_start:
            raise ValueError("period_end must be after period_start")
        if self.period_end - self.period_start > timedelta(days=31):
            raise ValueError("A periodic report may cover at most 31 days")
        return self


@dataclass
class AppState:
    settings: Settings
    repository: IncidentRepository
    detector: YoloDetector
    processor: VideoProcessor
    live: LiveCameraService
    streams: StreamMonitorManager
    event_broker: EventBroker
    nlp: IncidentNlpService | None
    mqtt_runtime: MqttRuntime | None
    event_handler: IncidentEventHandler


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    settings.evidence_dir.mkdir(parents=True, exist_ok=True)
    repository = IncidentRepository(settings.effective_database_url)
    recovered_reports = repository.fail_stale_generating_reports()
    if recovered_reports:
        logger.warning("Marked %s interrupted report(s) as failed on startup", recovered_reports)
    detector = YoloDetector(settings)
    notification_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="fire-smoke-alert")
    report_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="fire-smoke-report")
    nlp = IncidentNlpService(settings, repository) if settings.genai_enabled else None
    notifier = IncidentNotifier(settings, repository)
    event_broker = EventBroker()
    event_handler = IncidentEventHandler(
        repository,
        notifier,
        notification_executor,
        report_executor,
        nlp,
        settings.incident_cooldown_seconds,
        event_broker=event_broker,
    )
    mqtt_runtime = (
        MqttRuntime(settings, event_handler, settings.evidence_dir)
        if settings.mqtt_enabled
        else None
    )
    live_service = LiveCameraService(
        settings=settings,
        detector=detector,
        event_handler=event_handler,
        mqtt_runtime=mqtt_runtime,
    )
    streams_manager = StreamMonitorManager(live_service)
    try:
        if mqtt_runtime is not None:
            mqtt_runtime.start()
        app.state.services = AppState(
            settings=settings,
            repository=repository,
            detector=detector,
            processor=VideoProcessor(
                settings=settings,
                detector=detector,
                repository=repository,
                event_handler=event_handler,
                mqtt_runtime=mqtt_runtime,
            ),
            live=live_service,
            streams=streams_manager,
            event_broker=event_broker,
            nlp=nlp,
            mqtt_runtime=mqtt_runtime,
            event_handler=event_handler,
        )
        yield
    finally:
        streams_manager.stop_all()
        if mqtt_runtime is not None:
            mqtt_runtime.stop()
        notification_executor.shutdown(wait=True, cancel_futures=True)
        report_executor.shutdown(wait=True, cancel_futures=True)
        repository.engine.dispose()


app = FastAPI(title="Early Fire and Smoke Detection", lifespan=lifespan)


@app.middleware("http")
async def require_api_token(request: Request, call_next):
    settings = get_settings()
    path = request.url.path
    if settings.api_access_token and path.startswith("/api/v1/"):
        is_internal_evidence_upload = (
            request.method == "POST"
            and re.fullmatch(r"/api/v1/incidents/[^/]+/evidence", path) is not None
        )
        if not is_internal_evidence_upload:
            expected = f"Bearer {settings.api_access_token}"
            provided = request.headers.get("authorization", "")
            if not hmac.compare_digest(provided, expected):
                return JSONResponse(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    content={"detail": "A valid API bearer token is required"},
                    headers={"WWW-Authenticate": "Bearer"},
                )
    return await call_next(request)


def _services(request: Request) -> AppState:
    services = getattr(request.app.state, "services", None)
    if services is None:
        raise HTTPException(status_code=503, detail="Application services are not initialized")
    return services


@app.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    services = _services(request)
    ready = services.detector.ready
    cfg = services.settings
    return HealthResponse(
        status="ok",
        model_ready=ready,
        message=(
            "Fine-tuned fire/smoke model is ready"
            if ready
            else f"Place a fine-tuned model at {cfg.model_path}"
        ),
        mqtt_enabled=cfg.mqtt_enabled,
        genai_enabled=cfg.genai_enabled,
        notifications_configured=cfg.notifications_configured,
        detection_config={
            "fire_confidence_threshold": cfg.effective_fire_threshold,
            "smoke_confidence_threshold": cfg.effective_smoke_threshold,
            "nms_iou_threshold": cfg.nms_iou_threshold,
            "min_box_area_ratio": cfg.min_box_area_ratio,
            "min_spatial_iou": cfg.min_spatial_iou,
            "confirmation_window": cfg.confirmation_window,
            "min_positive_frames": cfg.min_positive_frames,
            "enhance_low_light": cfg.enhance_low_light,
            "tiling_enabled": cfg.tiling_enabled,
            "motion_filter_enabled": cfg.motion_filter_enabled,
        },
    )


@app.post(
    "/api/v1/analyses",
    response_model=AnalysisAccepted,
    status_code=status.HTTP_202_ACCEPTED,
)
async def create_analysis(
    request: Request,
    background_tasks: BackgroundTasks,
    file: Annotated[UploadFile, File(description="A supported recorded video")],
    fire_confidence_threshold: Annotated[float | None, Form()] = None,
    smoke_confidence_threshold: Annotated[float | None, Form()] = None,
    enhance_low_light: Annotated[bool | None, Form()] = None,
    tiling: Annotated[bool | None, Form()] = None,
    motion_filter: Annotated[bool | None, Form()] = None,
) -> AnalysisAccepted:
    services = _services(request)
    if not services.detector.ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Fine-tuned model is missing: {services.settings.model_path}",
        )
    for name, val in (
        ("fire_confidence_threshold", fire_confidence_threshold),
        ("smoke_confidence_threshold", smoke_confidence_threshold),
    ):
        if val is not None and not (0.05 <= val <= 0.99):
            raise HTTPException(status_code=422, detail=f"{name} must be between 0.05 and 0.99")

    original_name = file.filename or "video"
    suffix = Path(PureWindowsPath(original_name).name).suffix.lower()
    if suffix not in SUPPORTED_VIDEO_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Supported video extensions: {', '.join(sorted(SUPPORTED_VIDEO_EXTENSIONS))}",
        )

    video_path = services.settings.upload_dir / f"{uuid4().hex}{suffix}"
    total_bytes = 0
    try:
        with video_path.open("wb") as output:
            while chunk := await file.read(UPLOAD_CHUNK_BYTES):
                total_bytes += len(chunk)
                if total_bytes > services.settings.max_upload_mb * 1024 * 1024:
                    raise HTTPException(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        detail=f"Video exceeds the {services.settings.max_upload_mb} MB upload limit",
                    )
                output.write(chunk)
    except HTTPException:
        video_path.unlink(missing_ok=True)
        raise
    except OSError as exc:
        video_path.unlink(missing_ok=True)
        logger.exception("Could not save uploaded video")
        raise HTTPException(status_code=500, detail="Could not save uploaded video") from exc
    finally:
        await file.close()

    analysis_id = services.repository.create_analysis(
        video_name=PureWindowsPath(original_name).name,
        video_path=video_path,
    )
    background_tasks.add_task(
        _process_analysis,
        services,
        analysis_id,
        video_path,
        fire_threshold=fire_confidence_threshold,
        smoke_threshold=smoke_confidence_threshold,
        enhance_low_light=enhance_low_light,
        tiling=tiling,
        motion_filter=motion_filter,
    )
    return AnalysisAccepted(analysis_id=analysis_id, status="queued")


def _process_analysis(
    services: AppState,
    analysis_id: str,
    video_path: Path,
    *,
    fire_threshold: float | None = None,
    smoke_threshold: float | None = None,
    enhance_low_light: bool | None = None,
    tiling: bool | None = None,
    motion_filter: bool | None = None,
) -> None:
    try:
        services.processor.process(
            analysis_id,
            video_path,
            fire_threshold=fire_threshold,
            smoke_threshold=smoke_threshold,
            enhance_low_light=enhance_low_light,
            tiling=tiling,
            motion_filter=motion_filter,
        )
    except (
        OSError,
        RuntimeError,
        ValueError,
        ImportError,
        cv2.error,
        SQLAlchemyError,
        smtplib.SMTPException,
    ) as exc:
        logger.exception("Video analysis failed: %s", analysis_id)
        services.repository.set_analysis_status(analysis_id, "failed", str(exc))


def _resolve_analysis_video(analysis: dict, settings: Settings) -> Path | None:
    raw_path = analysis.get("video_path")
    if not raw_path:
        return None
    candidate = Path(raw_path).resolve()
    upload_root = settings.upload_dir.resolve()
    if not candidate.is_relative_to(upload_root) or not candidate.is_file():
        return None
    return candidate


def _probe_video_metadata(video_path: Path) -> dict[str, float | int]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        return {}
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        duration = round(frame_count / fps, 2) if fps > 0 and frame_count > 0 else 0.0
        return {
            "fps": round(fps, 2),
            "frame_count": frame_count,
            "width": width,
            "height": height,
            "duration_seconds": duration,
        }
    finally:
        capture.release()


def _extract_video_frame(
    video_path: Path, timestamp_seconds: float
) -> tuple[np.ndarray, float, float]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise HTTPException(status_code=500, detail="Could not open uploaded video")
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration = (frame_count / fps) if fps > 0 and frame_count > 0 else 0.0
        clamped_t = max(0.0, timestamp_seconds)
        if duration > 0:
            clamped_t = min(clamped_t, max(0.0, duration - (1.0 / max(fps, 1.0))))
        if fps > 0:
            target_frame = max(0, round(clamped_t * fps))
            if frame_count > 0:
                target_frame = min(target_frame, frame_count - 1)
            capture.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
        else:
            capture.set(cv2.CAP_PROP_POS_MSEC, clamped_t * 1000.0)

        success, frame = capture.read()
        if not success or frame is None:
            capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            success, frame = capture.read()
            clamped_t = 0.0
        if not success or frame is None:
            raise HTTPException(status_code=404, detail="Could not read frame from video")
        return frame, round(clamped_t, 2), round(duration, 2)
    finally:
        capture.release()


def _detections_near_timestamp(
    analysis: dict,
    incidents: list[dict],
    timestamp_seconds: float,
    tolerance_seconds: float,
) -> list[dict]:
    best_detections: list[dict] = []
    best_delta = tolerance_seconds + 1e-6

    for point in analysis.get("timeline") or []:
        point_t = float(point.get("t", 0.0))
        delta = abs(point_t - timestamp_seconds)
        if delta <= best_delta and point.get("detections"):
            best_delta = delta
            best_detections = list(point["detections"])

    if not best_detections:
        for incident in incidents:
            inc_t = float(incident.get("timestamp_seconds", 0.0))
            delta = abs(inc_t - timestamp_seconds)
            if delta <= best_delta and incident.get("detections"):
                best_delta = delta
                best_detections = list(incident["detections"])
    return best_detections


@app.get("/api/v1/analyses")
def list_analyses(request: Request, limit: int = 20) -> list[dict]:
    if not 1 <= limit <= 100:
        raise HTTPException(status_code=422, detail="limit must be between 1 and 100")
    services = _services(request)
    rows = services.repository.list_analyses(limit=limit)
    for row in rows:
        video_path = _resolve_analysis_video(row, services.settings)
        if video_path is not None and not row.get("duration_seconds"):
            probed = _probe_video_metadata(video_path)
            for key, value in probed.items():
                if not row.get(key):
                    row[key] = value
        row["has_video"] = video_path is not None
        row["browser_playable"] = bool(
            video_path is not None and video_path.suffix.lower() == ".mp4"
        )
    return rows


@app.get("/api/v1/analyses/{analysis_id}")
def get_analysis(analysis_id: str, request: Request) -> dict:
    services = _services(request)
    analysis = services.repository.get_analysis(analysis_id)
    if analysis is None:
        raise HTTPException(status_code=404, detail="Analysis not found")
    video_path = _resolve_analysis_video(analysis, services.settings)
    if video_path is not None and not analysis.get("duration_seconds"):
        probed = _probe_video_metadata(video_path)
        for key, value in probed.items():
            if not analysis.get(key):
                analysis[key] = value
    analysis["has_video"] = video_path is not None
    analysis["browser_playable"] = bool(
        video_path is not None and video_path.suffix.lower() == ".mp4"
    )
    analysis["incidents"] = services.repository.get_incidents(analysis_id)
    return analysis


@app.get("/api/v1/analyses/{analysis_id}/video")
def get_analysis_video(analysis_id: str, request: Request) -> FileResponse:
    services = _services(request)
    analysis = services.repository.get_analysis(analysis_id)
    if analysis is None:
        raise HTTPException(status_code=404, detail="Analysis not found")
    video_path = _resolve_analysis_video(analysis, services.settings)
    if video_path is None:
        raise HTTPException(status_code=404, detail="Uploaded video is not available")
    media_type = VIDEO_MEDIA_TYPES.get(video_path.suffix.lower(), "application/octet-stream")
    return FileResponse(video_path, media_type=media_type, filename=analysis["video_name"])


@app.get("/api/v1/analyses/{analysis_id}/frame")
def get_analysis_frame(
    analysis_id: str,
    request: Request,
    t: float = 0.0,
    annotate: bool = True,
    detect: bool = False,
) -> Response:
    if t < 0:
        raise HTTPException(status_code=422, detail="Timestamp t must be non-negative")
    services = _services(request)
    analysis = services.repository.get_analysis(analysis_id)
    if analysis is None:
        raise HTTPException(status_code=404, detail="Analysis not found")
    video_path = _resolve_analysis_video(analysis, services.settings)
    if video_path is None:
        raise HTTPException(status_code=404, detail="Uploaded video is not available")

    frame, actual_t, duration = _extract_video_frame(video_path, t)
    detections: list[dict] = []
    if annotate:
        incidents = services.repository.get_incidents(analysis_id)
        tolerance = max(services.settings.sample_interval_seconds, 0.75)
        detections = _detections_near_timestamp(analysis, incidents, actual_t, tolerance)
        if not detections and detect and services.detector.ready:
            predicted = services.detector.predict(frame)
            detections = [
                {"label": item.label, "confidence": item.confidence, "bbox": list(item.xyxy)}
                for item in predicted
            ]
        if detections:
            frame = annotate_frame(frame, detections)

    success, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not success:
        raise HTTPException(status_code=500, detail="Could not encode video frame")
    return Response(
        content=encoded.tobytes(),
        media_type="image/jpeg",
        headers={
            "Cache-Control": "no-store",
            "X-Frame-Timestamp": f"{actual_t:.2f}",
            "X-Video-Duration": f"{duration:.2f}",
            "X-Detection-Count": str(len(detections)),
        },
    )


def _parse_roi(raw: str | None) -> tuple[float, float, float, float] | None:
    if raw is None or not raw.strip():
        return None
    parts = [part.strip() for part in raw.split(",")]
    if len(parts) != 4:
        raise HTTPException(status_code=422, detail="roi must have 4 numbers: x1,y1,x2,y2")
    try:
        x1, y1, x2, y2 = (float(part) for part in parts)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="roi values must be valid numbers") from exc
    if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0):
        raise HTTPException(
            status_code=422, detail="roi must satisfy 0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1"
        )
    return (x1, y1, x2, y2)


def _render_annotated_video(
    analysis: dict,
    video_path: Path,
    incidents: list[dict],
    settings: Settings,
) -> Path:
    output_dir = settings.evidence_dir / analysis["id"]
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "annotated.mp4"
    if output_path.is_file() and output_path.stat().st_size > 0:
        return output_path

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise HTTPException(status_code=500, detail="Could not open uploaded video")

    tmp_path = output_dir / "annotated.tmp.mp4"
    writer = None
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 0:
            fps = 15.0
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        tolerance = max(settings.sample_interval_seconds, 0.75)
        frame_index = -1
        while True:
            ok, frame = capture.read()
            if not ok or frame is None:
                break
            frame_index += 1
            if writer is None:
                if width <= 0 or height <= 0:
                    height, width = frame.shape[:2]
                writer = cv2.VideoWriter(
                    str(tmp_path),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    fps,
                    (width, height),
                )
                if not writer.isOpened():
                    raise HTTPException(
                        status_code=500, detail="Could not initialize annotated video encoder"
                    )
            t = frame_index / fps
            detections = _detections_near_timestamp(analysis, incidents, t, tolerance)
            if detections:
                summary = ", ".join(
                    f"{str(d.get('label', '')).upper()} {float(d.get('confidence', 0)) * 100:.0f}%"
                    for d in detections[:3]
                )
                hud = f"PROTOTYPE | {t:05.1f}s | DETECTED: {summary}"
            else:
                hud = f"PROTOTYPE | {t:05.1f}s | CLEAR"
            writer.write(annotate_frame(frame, detections, hud_text=hud))

        if frame_index < 0:
            raise HTTPException(status_code=404, detail="Video contains no readable frames")
    finally:
        capture.release()
        if writer is not None:
            writer.release()

    if not tmp_path.is_file() or tmp_path.stat().st_size == 0:
        tmp_path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail="Could not render annotated video")
    tmp_path.replace(output_path)
    return output_path


@app.get("/api/v1/analyses/{analysis_id}/annotated-video")
async def get_annotated_analysis_video(analysis_id: str, request: Request) -> FileResponse:
    services = _services(request)
    analysis = services.repository.get_analysis(analysis_id)
    if analysis is None:
        raise HTTPException(status_code=404, detail="Analysis not found")
    video_path = _resolve_analysis_video(analysis, services.settings)
    if video_path is None:
        raise HTTPException(status_code=404, detail="Uploaded video is not available")
    incidents = services.repository.get_incidents(analysis_id)
    annotated_path = await run_in_threadpool(
        _render_annotated_video, analysis, video_path, incidents, services.settings
    )
    stem = Path(analysis["video_name"]).stem or analysis_id
    return FileResponse(
        annotated_path,
        media_type="video/mp4",
        filename=f"{stem}_annotated.mp4",
    )


@app.post("/api/v1/live/frame")
async def analyze_live_frame(
    request: Request,
    file: Annotated[UploadFile, File(description="JPEG or PNG camera frame")],
    camera_id: Annotated[str, Form()] = "live-webcam",
    record_incident: Annotated[bool, Form()] = False,
    confidence_threshold: Annotated[float | None, Form()] = None,
    fire_confidence_threshold: Annotated[float | None, Form()] = None,
    smoke_confidence_threshold: Annotated[float | None, Form()] = None,
    enhance_low_light: Annotated[bool | None, Form()] = None,
    tiling: Annotated[bool | None, Form()] = None,
    motion_filter: Annotated[bool | None, Form()] = None,
    roi: Annotated[str | None, Form()] = None,
) -> dict:
    services = _services(request)
    if not services.detector.ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Fine-tuned model is missing: {services.settings.model_path}",
        )
    cleaned_camera = camera_id.strip()
    if not SAFE_CAMERA_ID_PATTERN.fullmatch(cleaned_camera):
        raise HTTPException(
            status_code=422,
            detail="camera_id must be 1-64 characters using letters, numbers, _, -, or .",
        )
    for name, val in (
        ("confidence_threshold", confidence_threshold),
        ("fire_confidence_threshold", fire_confidence_threshold),
        ("smoke_confidence_threshold", smoke_confidence_threshold),
    ):
        if val is not None and not (0.05 <= val <= 0.99):
            raise HTTPException(status_code=422, detail=f"{name} must be between 0.05 and 0.99")
    parsed_roi = _parse_roi(roi)
    try:
        content = await file.read(MAX_LIVE_FRAME_BYTES + 1)
    finally:
        await file.close()
    if not content:
        raise HTTPException(status_code=422, detail="Empty camera frame")
    if len(content) > MAX_LIVE_FRAME_BYTES:
        raise HTTPException(status_code=413, detail="Camera frame exceeds 5 MB")

    frame = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=422, detail="Camera frame is not a valid image")

    return await run_in_threadpool(
        services.live.analyze_frame,
        frame,
        camera_id=cleaned_camera,
        record_incident=record_incident,
        confidence_threshold=confidence_threshold,
        fire_threshold=fire_confidence_threshold,
        smoke_threshold=smoke_confidence_threshold,
        enhance_low_light=enhance_low_light,
        tiling=tiling,
        motion_filter=motion_filter,
        roi=parsed_roi,
    )


@app.post("/api/v1/live/reset")
def reset_live_camera(payload: LiveResetRequest, request: Request) -> dict[str, str]:
    cleaned_camera = payload.camera_id.strip()
    if not SAFE_CAMERA_ID_PATTERN.fullmatch(cleaned_camera):
        raise HTTPException(
            status_code=422,
            detail="camera_id must be 1-64 characters using letters, numbers, _, -, or .",
        )
    _services(request).live.reset(cleaned_camera)
    return {"camera_id": cleaned_camera, "status": "reset"}


@app.get("/api/v1/streams")
def list_streams(request: Request) -> list[dict]:
    return _services(request).streams.list_streams()


@app.post("/api/v1/streams", status_code=status.HTTP_201_CREATED)
def create_stream(payload: StreamCreateRequest, request: Request) -> dict:
    services = _services(request)
    if not services.detector.ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Fine-tuned model is missing: {services.settings.model_path}",
        )
    cleaned_camera = payload.camera_id.strip()
    if not SAFE_CAMERA_ID_PATTERN.fullmatch(cleaned_camera):
        raise HTTPException(
            status_code=422,
            detail="camera_id must be 1-64 characters using letters, numbers, _, -, or .",
        )
    try:
        validate_stream_url(payload.url)
        return services.streams.start_stream(
            camera_id=cleaned_camera,
            url=payload.url,
            sample_interval_seconds=payload.sample_interval_seconds,
            confidence_threshold=payload.confidence_threshold,
            fire_threshold=payload.fire_confidence_threshold,
            smoke_threshold=payload.smoke_confidence_threshold,
            enhance_low_light=payload.enhance_low_light,
            tiling=payload.tiling,
            motion_filter=payload.motion_filter,
            record_incident=payload.record_incident,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.delete("/api/v1/streams/{stream_id}")
def delete_stream(stream_id: str, request: Request) -> dict[str, str]:
    stopped = _services(request).streams.stop_stream(stream_id)
    if not stopped:
        raise HTTPException(status_code=404, detail="Stream not found")
    return {"stream_id": stream_id, "status": "stopped"}


@app.get("/api/v1/streams/{stream_id}/snapshot")
def get_stream_snapshot(stream_id: str, request: Request) -> Response:
    manager = _services(request).streams
    if not manager.has_stream(stream_id):
        raise HTTPException(status_code=404, detail="Stream not found")
    snapshot = manager.get_snapshot(stream_id)
    if snapshot is None:
        raise HTTPException(status_code=404, detail="Stream snapshot is not ready yet")
    return Response(
        content=snapshot,
        media_type="image/jpeg",
        headers={"Cache-Control": "no-store"},
    )


@app.get("/api/v1/incidents")
def list_incidents(
    request: Request,
    analysis_id: str | None = None,
    label: str | None = None,
    review_status: str | None = None,
    q: str | None = None,
    limit: int = 100,
) -> list[dict]:
    if not 1 <= limit <= 500:
        raise HTTPException(status_code=422, detail="limit must be between 1 and 500")
    if label is not None and label.strip().lower() not in {"", "fire", "smoke"}:
        raise HTTPException(status_code=422, detail="label must be fire or smoke")
    if review_status is not None and review_status.strip().lower() not in {
        "",
        "open",
        "confirmed",
        "false_alarm",
    }:
        raise HTTPException(
            status_code=422, detail="review_status must be open, confirmed, or false_alarm"
        )
    repository = _services(request).repository
    incidents = repository.get_incidents(
        analysis_id,
        limit,
        label=label or None,
        review_status=review_status or None,
        search=q or None,
    )
    logs = repository.get_notification_logs_for_incidents(
        [incident["id"] for incident in incidents]
    )
    for incident in incidents:
        incident["notifications"] = logs.get(incident["id"], [])
    return incidents


@app.get("/api/v1/incidents/export")
def export_incidents(
    request: Request,
    format: Literal["csv", "json"] = "csv",
    label: str | None = None,
    review_status: str | None = None,
    q: str | None = None,
) -> Response:
    repository = _services(request).repository
    incidents = repository.get_incidents(
        limit=500,
        label=label or None,
        review_status=review_status or None,
        search=q or None,
    )
    if format == "json":
        return Response(
            content=json.dumps(incidents, indent=2, default=str),
            media_type="application/json",
            headers={"Content-Disposition": 'attachment; filename="fire_smoke_incidents.json"'},
        )
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(
        [
            "id",
            "occurred_at",
            "camera_id",
            "video_name",
            "label",
            "confidence",
            "timestamp_seconds",
            "frame_index",
            "positive_frames",
            "window_frames",
            "review_status",
            "review_note",
            "reviewed_at",
        ]
    )
    for item in incidents:
        writer.writerow(
            [
                item.get("id", ""),
                item.get("occurred_at", ""),
                item.get("camera_id", ""),
                item.get("video_name") or "",
                item.get("label", ""),
                f"{float(item.get('confidence', 0.0)):.4f}",
                f"{float(item.get('timestamp_seconds', 0.0)):.2f}",
                item.get("frame_index", 0),
                item.get("positive_frames", 1),
                item.get("window_frames", 1),
                item.get("review_status") or "open",
                item.get("review_note") or "",
                item.get("reviewed_at") or "",
            ]
        )
    return Response(
        content=buffer.getvalue(),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="fire_smoke_incidents.csv"'},
    )


@app.patch("/api/v1/incidents/{incident_id}/review")
def review_incident(
    incident_id: str,
    payload: IncidentReviewRequest,
    request: Request,
) -> dict:
    updated = _services(request).repository.update_incident_review(
        incident_id, payload.review_status, payload.review_note
    )
    if updated is None:
        raise HTTPException(status_code=404, detail="Incident not found")
    return updated


@app.delete("/api/v1/incidents/{incident_id}")
def delete_incident(incident_id: str, request: Request) -> dict[str, str]:
    services = _services(request)
    deleted = services.repository.delete_incident(incident_id)
    if deleted is None:
        raise HTTPException(status_code=404, detail="Incident not found")
    evidence_raw = deleted.get("evidence_path")
    if evidence_raw:
        candidate = Path(evidence_raw).resolve()
        evidence_root = services.settings.evidence_dir.resolve()
        if candidate.is_relative_to(evidence_root) and candidate.is_file():
            candidate.unlink(missing_ok=True)
    services.event_broker.publish("incident_deleted", {"incident_id": incident_id})
    return {"incident_id": incident_id, "status": "deleted"}


@app.get("/api/v1/events/stream")
async def stream_events(request: Request) -> StreamingResponse:
    broker = _services(request).event_broker
    return StreamingResponse(
        broker.subscribe(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/v1/analytics/summary")
def get_analytics_summary(request: Request, days: int = 14) -> dict:
    if not 1 <= days <= 90:
        raise HTTPException(status_code=422, detail="days must be between 1 and 90")
    return _services(request).repository.get_analytics_summary(days=days)


@app.get("/api/v1/reports/periodic")
def list_periodic_reports(request: Request, limit: int = 10) -> list[dict]:
    if not 1 <= limit <= 50:
        raise HTTPException(status_code=422, detail="limit must be between 1 and 50")
    return _services(request).repository.list_periodic_reports(limit=limit)


@app.get("/api/v1/incidents/{incident_id}/notifications")
def get_incident_notifications(incident_id: str, request: Request) -> list[dict]:
    repository = _services(request).repository
    if repository.get_incident(incident_id) is None:
        raise HTTPException(status_code=404, detail="Incident not found")
    return repository.get_notification_logs(incident_id)


@app.post(
    "/api/v1/incidents/{incident_id}/notifications/retry",
    status_code=status.HTTP_202_ACCEPTED,
)
def retry_incident_notifications(incident_id: str, request: Request) -> dict[str, str]:
    services = _services(request)
    incident = services.repository.get_incident(incident_id)
    if incident is None:
        raise HTTPException(status_code=404, detail="Incident not found")

    logs = services.repository.get_notification_logs(incident_id)
    latest_by_channel = {row["channel"]: row for row in logs}
    configured_channels = services.settings.notification_channels
    retry_channels = {
        channel
        for channel, row in latest_by_channel.items()
        if row["status"] == "failed" and channel in configured_channels
    }
    if not retry_channels:
        if any(row["status"] == "not_configured" for row in latest_by_channel.values()):
            retry_channels = set(configured_channels)
        else:
            raise HTTPException(
                status_code=409,
                detail="There are no failed or unconfigured notification channels to retry",
            )
    if not retry_channels:
        raise HTTPException(
            status_code=409,
            detail="No notification destination is configured for this incident",
        )

    event_data = {
        "event_id": incident["id"],
        "analysis_id": incident["analysis_id"],
        "camera_id": incident["camera_id"],
        "occurred_at": incident["occurred_at"],
        "timestamp_seconds": incident["timestamp_seconds"],
        "frame_index": incident["frame_index"],
        "model": {"name": incident["model_name"], "version": services.settings.model_version},
        "decision": {
            "positive_frames": incident["positive_frames"],
            "window_frames": incident["window_frames"],
        },
        "detections": incident["detections"],
        "evidence_group_id": incident["id"],
    }
    try:
        event = ConfirmedIncidentEvent.model_validate(event_data)
    except ValidationError as exc:
        raise HTTPException(
            status_code=409,
            detail="This incident does not contain a retryable versioned event",
        ) from exc

    evidence_path = None
    if incident["evidence_path"]:
        candidate = Path(incident["evidence_path"]).resolve()
        evidence_root = services.settings.evidence_dir.resolve()
        if candidate.is_relative_to(evidence_root) and candidate.is_file():
            evidence_path = candidate

    for channel in retry_channels:
        services.repository.record_notification(incident_id, channel, "queued")
    try:
        services.event_handler.retry(event, evidence_path, retry_channels)
    except RuntimeError as exc:
        services.repository.record_notification(
            incident_id, "retry", "failed", "Notification retry could not be queued"
        )
        logger.exception("Could not queue notification retry for incident %s", incident_id)
        raise HTTPException(
            status_code=503, detail="Notification retry could not be queued"
        ) from exc
    return {"incident_id": incident_id, "status": "queued"}


@app.get("/api/v1/incidents/{incident_id}/evidence")
def get_incident_evidence(incident_id: str, request: Request) -> FileResponse:
    services = _services(request)
    incident = services.repository.get_incident(incident_id)
    if incident is None:
        raise HTTPException(status_code=404, detail="Incident not found")

    if not incident["evidence_path"]:
        raise HTTPException(status_code=404, detail="Incident evidence is not available")
    evidence_path = Path(incident["evidence_path"]).resolve()
    evidence_root = services.settings.evidence_dir.resolve()
    if not evidence_path.is_relative_to(evidence_root) or not evidence_path.is_file():
        raise HTTPException(status_code=404, detail="Incident evidence is not available")
    return FileResponse(evidence_path, media_type="image/jpeg")


@app.post("/api/v1/incidents/{event_id}/evidence", status_code=status.HTTP_201_CREATED)
async def upload_incident_evidence(
    event_id: str,
    request: Request,
    file: Annotated[UploadFile, File(description="JPEG evidence frame")],
    authorization: Annotated[str | None, Header()] = None,
) -> dict[str, str]:
    services = _services(request)
    if (
        not event_id
        or len(event_id) > 64
        or not event_id.replace("-", "").replace("_", "").isalnum()
    ):
        raise HTTPException(status_code=422, detail="Invalid event ID")
    token = services.settings.internal_api_token
    if not token:
        raise HTTPException(
            status_code=503, detail="Internal evidence-upload token is not configured"
        )
    if not hmac.compare_digest(authorization or "", f"Bearer {token}"):
        raise HTTPException(status_code=401, detail="Invalid internal API token")
    if file.content_type != "image/jpeg":
        raise HTTPException(status_code=415, detail="Evidence must be a JPEG image")

    try:
        content = await file.read(10 * 1024 * 1024 + 1)
    finally:
        await file.close()
    if len(content) > 10 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Evidence image exceeds 10 MB")
    decoded = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_COLOR)
    if decoded is None:
        raise HTTPException(status_code=422, detail="Evidence is not a valid image")

    evidence_dir = services.settings.evidence_dir / "events"
    evidence_dir.mkdir(parents=True, exist_ok=True)
    path = evidence_dir / f"{event_id}.jpg"
    temporary_path = path.with_suffix(".tmp")
    try:
        temporary_path.write_bytes(content)
        temporary_path.replace(path)
    except OSError as exc:
        temporary_path.unlink(missing_ok=True)
        logger.exception("Could not save uploaded incident evidence")
        raise HTTPException(status_code=500, detail="Could not save evidence image") from exc
    services.repository.set_incident_evidence(str(event_id), path)
    return {
        "event_id": str(event_id),
        "evidence_url": (
            f"{services.settings.public_api_base_url.rstrip('/')}"
            f"/api/v1/incidents/{event_id}/evidence"
        ),
    }


@app.get("/api/v1/incidents/{incident_id}/report")
def get_incident_report(incident_id: str, request: Request) -> dict:
    services = _services(request)
    if services.repository.get_incident(incident_id) is None:
        raise HTTPException(status_code=404, detail="Incident not found")
    report = services.repository.get_report(incident_id)
    return report or {"incident_id": incident_id, "status": "not_requested"}


@app.post(
    "/api/v1/incidents/{incident_id}/report/retry",
    status_code=status.HTTP_202_ACCEPTED,
)
def retry_incident_report(
    incident_id: str,
    request: Request,
    background_tasks: BackgroundTasks,
    payload: ReportRetryRequest | None = None,
) -> dict[str, str]:
    services = _services(request)
    if services.nlp is None:
        raise HTTPException(status_code=503, detail="GenAI reports are disabled")
    if services.repository.get_incident(incident_id) is None:
        raise HTTPException(status_code=404, detail="Incident not found")
    language = payload.language if payload is not None else "en"
    services.repository.save_report(incident_id, "queued")
    background_tasks.add_task(_regenerate_incident_report, services, incident_id, language)
    return {"incident_id": incident_id, "status": "queued", "language": language}


def _regenerate_incident_report(services: AppState, incident_id: str, language: str = "en") -> None:
    if services.nlp is None:
        return
    try:
        services.nlp.generate(incident_id, language=language)
        services.event_broker.publish(
            "report_updated", {"incident_id": incident_id, "status": "ready"}
        )
    except (OSError, RuntimeError, ValueError, SQLAlchemyError, httpx.HTTPError, ValidationError):
        logger.exception("Could not regenerate incident report %s", incident_id)
        services.event_broker.publish(
            "report_updated", {"incident_id": incident_id, "status": "failed"}
        )


@app.post("/api/v1/assistant/ask", response_model=AssistantAnswer)
def ask_assistant(question: AssistantQuestion, request: Request) -> AssistantAnswer:
    services = _services(request)
    if services.nlp is None:
        raise HTTPException(status_code=503, detail="GenAI assistant is disabled")
    try:
        history = [turn.model_dump() for turn in question.history]
        return services.nlp.answer(question.question, history=history)
    except (OSError, RuntimeError, ValueError, SQLAlchemyError, httpx.HTTPError) as exc:
        logger.exception("Incident assistant request failed")
        raise HTTPException(status_code=503, detail="Incident assistant is unavailable") from exc


@app.post(
    "/api/v1/reports/periodic",
    status_code=status.HTTP_202_ACCEPTED,
)
def create_periodic_report(
    report_request: PeriodicReportRequest,
    request: Request,
    background_tasks: BackgroundTasks,
) -> dict[str, str]:
    services = _services(request)
    if services.nlp is None:
        raise HTTPException(status_code=503, detail="GenAI reports are disabled")
    report_id = services.repository.create_periodic_report(
        report_request.period_start.astimezone(timezone.utc),
        report_request.period_end.astimezone(timezone.utc),
    )
    background_tasks.add_task(
        _generate_periodic_report,
        services,
        report_id,
        report_request.period_start.astimezone(timezone.utc),
        report_request.period_end.astimezone(timezone.utc),
        report_request.language,
    )
    return {"report_id": report_id, "status": "queued", "language": report_request.language}


def _generate_periodic_report(
    services: AppState,
    report_id: str,
    period_start: datetime,
    period_end: datetime,
    language: str = "en",
) -> None:
    if services.nlp is None:
        return
    try:
        services.nlp.generate_periodic_report(
            report_id, period_start, period_end, language=language
        )
    except (OSError, RuntimeError, ValueError, SQLAlchemyError, httpx.HTTPError):
        logger.exception("Could not generate periodic report %s", report_id)


@app.get("/api/v1/reports/periodic/{report_id}")
def get_periodic_report(report_id: str, request: Request) -> dict:
    report = _services(request).repository.get_periodic_report(report_id)
    if report is None:
        raise HTTPException(status_code=404, detail="Periodic report not found")
    if report["content"]:
        report["report"] = json.loads(report["content"])
    return report


@app.get("/", include_in_schema=False)
def serve_dashboard() -> FileResponse:
    return FileResponse(
        Path(__file__).parent / "static" / "index.html",
        headers={"Cache-Control": "no-cache"},
    )


app.mount("/", StaticFiles(directory=Path(__file__).parent / "static", html=True), name="dashboard")
