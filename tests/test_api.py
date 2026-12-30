import time
from datetime import datetime, timezone
from threading import Event
from uuid import uuid4

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.config import get_settings
from app.contracts import ConfirmedIncidentEvent
from app.main import app


def test_health_reports_missing_model_and_upload_is_rejected(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "incidents.db"))
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("EVIDENCE_DIR", str(tmp_path / "evidence"))
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing.pt"))
    get_settings.cache_clear()

    try:
        with TestClient(app) as client:
            health = client.get("/health")
            response = client.post(
                "/api/v1/analyses",
                files={"file": ("sample.mp4", b"video-bytes", "video/mp4")},
            )

        assert health.status_code == 200
        assert health.json()["model_ready"] is False
        assert response.status_code == 503
    finally:
        get_settings.cache_clear()


def test_incident_evidence_is_served_only_from_the_evidence_directory(
    tmp_path, monkeypatch
) -> None:
    evidence_dir = tmp_path / "evidence"
    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "incidents.db"))
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("EVIDENCE_DIR", str(evidence_dir))
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing.pt"))
    get_settings.cache_clear()

    try:
        with TestClient(app) as client:
            services = client.app.state.services
            analysis_id = services.repository.create_analysis("sample.mp4", tmp_path / "sample.mp4")
            incident_dir = evidence_dir / analysis_id
            incident_dir.mkdir(parents=True)
            evidence_path = incident_dir / "fire_1.jpg"
            evidence_path.write_bytes(b"test-image")
            incident_id = services.repository.add_incident(
                analysis_id,
                "fire",
                0.9,
                1.0,
                1,
                evidence_path,
            )
            outside_path = tmp_path / "outside.jpg"
            outside_path.write_bytes(b"not-evidence")
            outside_incident_id = services.repository.add_incident(
                analysis_id,
                "smoke",
                0.8,
                2.0,
                2,
                outside_path,
            )

            response = client.get(f"/api/v1/incidents/{incident_id}/evidence")
            outside_response = client.get(f"/api/v1/incidents/{outside_incident_id}/evidence")

        assert response.status_code == 200
        assert response.content == b"test-image"
        assert outside_response.status_code == 404
    finally:
        get_settings.cache_clear()


def test_internal_evidence_upload_requires_token_and_valid_jpeg(tmp_path, monkeypatch) -> None:
    evidence_dir = tmp_path / "evidence"
    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "incidents.db"))
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("EVIDENCE_DIR", str(evidence_dir))
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing.pt"))
    monkeypatch.setenv("INTERNAL_API_TOKEN", "test-token")
    get_settings.cache_clear()
    success, encoded = cv2.imencode(".jpg", np.zeros((12, 12, 3), dtype=np.uint8))
    assert success
    event_id = uuid4()

    try:
        with TestClient(app) as client:
            unauthorized = client.post(
                f"/api/v1/incidents/{event_id}/evidence",
                files={"file": ("frame.jpg", encoded.tobytes(), "image/jpeg")},
            )
            accepted = client.post(
                f"/api/v1/incidents/{event_id}/evidence",
                headers={"Authorization": "Bearer test-token"},
                files={"file": ("frame.jpg", encoded.tobytes(), "image/jpeg")},
            )

        assert unauthorized.status_code == 401
        assert accepted.status_code == 201
        assert (evidence_dir / "events" / f"{event_id}.jpg").is_file()
    finally:
        get_settings.cache_clear()


def test_dashboard_is_served_and_api_token_protects_api_routes(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "dashboard.db"))
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("EVIDENCE_DIR", str(tmp_path / "evidence"))
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing.pt"))
    monkeypatch.setenv("API_ACCESS_TOKEN", "local-test-token")
    get_settings.cache_clear()

    try:
        with TestClient(app) as client:
            dashboard = client.get("/")
            unauthorized = client.get("/api/v1/incidents")
            authorized = client.get(
                "/api/v1/incidents",
                headers={"Authorization": "Bearer local-test-token"},
            )

        assert dashboard.status_code == 200
        assert "Fire &amp; Smoke Incident Review" in dashboard.text
        assert unauthorized.status_code == 401
        assert authorized.status_code == 200
    finally:
        get_settings.cache_clear()


def test_retry_endpoint_retries_only_the_failed_telegram_channel(tmp_path, monkeypatch) -> None:
    evidence_dir = tmp_path / "evidence"
    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "retry.db"))
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("EVIDENCE_DIR", str(evidence_dir))
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing.pt"))
    monkeypatch.setenv("API_ACCESS_TOKEN", "")
    monkeypatch.setenv("N8N_WEBHOOK_URL", "")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "test-token")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "test-chat")
    monkeypatch.setenv("SMTP_HOST", "")
    monkeypatch.setenv("SMTP_FROM", "")
    monkeypatch.setenv("ALERT_EMAIL_TO", "")
    get_settings.cache_clear()
    sent = Event()

    class Response:
        is_success = True
        status_code = 200

    def fake_post(url, *, json, timeout):
        assert url.endswith("/bottest-token/sendMessage")
        sent.set()
        return Response()

    monkeypatch.setattr("app.notifications.httpx.post", fake_post)
    event_id = str(uuid4())
    event = ConfirmedIncidentEvent(
        event_id=event_id,
        camera_id="test-camera",
        occurred_at=datetime.now(timezone.utc),
        timestamp_seconds=1.5,
        frame_index=45,
        model={"name": "detector", "version": "1.0"},
        decision={"positive_frames": 3, "window_frames": 5},
        detections=[{"label": "fire", "confidence": 0.9, "bbox": (1, 2, 10, 12)}],
        evidence_group_id=event_id,
    )

    try:
        with TestClient(app) as client:
            repository = client.app.state.services.repository
            repository.ingest_event(event.model_dump(mode="json"), None)
            repository.record_notification(event_id, "telegram", "failed", "temporary error")
            response = client.post(
                f"/api/v1/incidents/{event_id}/notifications/retry",
            )
            assert sent.wait(timeout=2)
            deadline = time.monotonic() + 2
            logs = repository.get_notification_logs(event_id)
            while time.monotonic() < deadline and logs[-1]["status"] != "sent":
                time.sleep(0.01)
                logs = repository.get_notification_logs(event_id)

        assert response.status_code == 202
        assert [row["status"] for row in logs] == ["failed", "queued", "sent"]
        assert all(row["channel"] == "telegram" for row in logs)
    finally:
        get_settings.cache_clear()
