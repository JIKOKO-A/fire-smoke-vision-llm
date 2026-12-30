from datetime import datetime, timezone
from uuid import uuid4

import httpx

from app.config import Settings
from app.contracts import ConfirmedIncidentEvent
from app.messaging import IncidentNotifier
from app.repository import IncidentRepository


def _event() -> ConfirmedIncidentEvent:
    event_id = str(uuid4())
    return ConfirmedIncidentEvent(
        event_id=event_id,
        camera_id="test-camera",
        occurred_at=datetime.now(timezone.utc),
        timestamp_seconds=2.0,
        frame_index=60,
        model={"name": "test-model", "version": "1.0"},
        decision={"positive_frames": 3, "window_frames": 5},
        detections=[{"label": "smoke", "confidence": 0.91, "bbox": (1, 2, 10, 12)}],
        evidence_group_id=event_id,
    )


def test_telegram_notification_records_success_without_email_or_n8n(tmp_path, monkeypatch) -> None:
    repository = IncidentRepository(tmp_path / "notifications.db")
    event = _event()
    repository.ingest_event(event.model_dump(mode="json"), None)
    calls = []

    class Response:
        is_success = True
        status_code = 200

    def fake_post(url, *, json, timeout):
        calls.append((url, json, timeout))
        return Response()

    monkeypatch.setattr("app.notifications.httpx.post", fake_post)
    settings = Settings(
        _env_file=None,
        telegram_bot_token="private-token",
        telegram_chat_id="123456",
        public_api_base_url="http://localhost:8000",
    )

    IncidentNotifier(settings, repository).notify(event)

    logs = repository.get_notification_logs(str(event.event_id))
    assert len(calls) == 1
    assert calls[0][0] == "https://api.telegram.org/botprivate-token/sendMessage"
    assert calls[0][1]["chat_id"] == "123456"
    assert "smoke: 91.0%" in calls[0][1]["text"]
    assert [row["status"] for row in logs] == ["sent"]
    assert [row["channel"] for row in logs] == ["telegram"]


def test_telegram_failure_does_not_store_bot_token(tmp_path, monkeypatch) -> None:
    repository = IncidentRepository(tmp_path / "notifications.db")
    event = _event()
    repository.ingest_event(event.model_dump(mode="json"), None)

    def failed_post(url, *, json, timeout):
        raise httpx.ConnectError(f"request failed: {url}")

    monkeypatch.setattr("app.notifications.httpx.post", failed_post)
    settings = Settings(
        _env_file=None,
        telegram_bot_token="private-token",
        telegram_chat_id="123456",
    )

    IncidentNotifier(settings, repository).notify(event)

    logs = repository.get_notification_logs(str(event.event_id))
    assert [row["status"] for row in logs] == ["failed"]
    assert "private-token" not in logs[0]["error"]
    incident = repository.get_incident(str(event.event_id))
    assert incident is not None
    assert "private-token" not in incident["notification_error"]


def test_telegram_retries_transient_server_failure(tmp_path, monkeypatch) -> None:
    repository = IncidentRepository(tmp_path / "notifications.db")
    event = _event()
    repository.ingest_event(event.model_dump(mode="json"), None)
    responses = iter(
        [
            type("Response", (), {"is_success": False, "status_code": 503})(),
            type("Response", (), {"is_success": True, "status_code": 200})(),
        ]
    )
    calls = []

    def fake_post(url, *, json, timeout):
        calls.append(url)
        return next(responses)

    monkeypatch.setattr("app.notifications.httpx.post", fake_post)
    monkeypatch.setattr("app.messaging.time.sleep", lambda _: None)
    settings = Settings(
        _env_file=None,
        telegram_bot_token="private-token",
        telegram_chat_id="123456",
    )

    IncidentNotifier(settings, repository).notify(event)

    logs = repository.get_notification_logs(str(event.event_id))
    assert len(calls) == 2
    assert [row["status"] for row in logs] == ["sent"]


def test_telegram_success_is_not_blocked_by_inactive_n8n_webhook(tmp_path, monkeypatch) -> None:
    repository = IncidentRepository(tmp_path / "notifications.db")
    event = _event()
    repository.ingest_event(event.model_dump(mode="json"), None)

    class Response:
        def __init__(self, status_code: int) -> None:
            self.status_code = status_code
            self.is_success = status_code < 400

    def fake_post(url, *, json, timeout):
        return Response(404 if url.startswith("http://n8n") else 200)

    monkeypatch.setattr("app.notifications.httpx.post", fake_post)
    settings = Settings(
        _env_file=None,
        telegram_bot_token="private-token",
        telegram_chat_id="123456",
        n8n_webhook_url="http://n8n:5678/webhook/fire-alert",
    )

    IncidentNotifier(settings, repository).notify(event)

    logs = repository.get_notification_logs(str(event.event_id))
    assert [(row["channel"], row["status"]) for row in logs] == [
        ("telegram", "sent"),
        ("n8n", "failed"),
    ]


def test_repository_groups_notification_logs_by_incident(tmp_path) -> None:
    repository = IncidentRepository(tmp_path / "notifications.db")
    repository.record_notification("incident-1", "telegram", "sent")
    repository.record_notification("incident-2", "n8n", "accepted")

    logs = repository.get_notification_logs_for_incidents(["incident-1", "incident-2"])

    assert [row["channel"] for row in logs["incident-1"]] == ["telegram"]
    assert [row["status"] for row in logs["incident-2"]] == ["accepted"]
    assert repository.get_notification_logs_for_incidents([]) == {}


def test_telegram_sends_photo_when_evidence_file_exists(tmp_path, monkeypatch) -> None:
    repository = IncidentRepository(tmp_path / "photo.db")
    event = _event()
    evidence_file = tmp_path / "evidence.jpg"
    evidence_file.write_bytes(b"\xff\xd8\xff\xd9")
    repository.ingest_event(event.model_dump(mode="json"), evidence_file)
    calls = []

    class Response:
        is_success = True
        status_code = 200

    def fake_post(url, *, data=None, files=None, json=None, timeout=10.0):
        calls.append((url, data, files, json, timeout))
        return Response()

    monkeypatch.setattr("app.notifications.httpx.post", fake_post)
    settings = Settings(
        _env_file=None,
        telegram_bot_token="private-token",
        telegram_chat_id="123456",
        public_api_base_url="http://localhost:8000",
    )

    IncidentNotifier(settings, repository).notify(event, evidence_file)

    assert len(calls) == 1
    url, data, files, json_payload, _ = calls[0]
    assert url == "https://api.telegram.org/botprivate-token/sendPhoto"
    assert json_payload is None
    assert data["chat_id"] == "123456"
    assert "smoke: 91.0%" in data["caption"]
    assert files["photo"][0] == "evidence.jpg"
    assert files["photo"][1] == b"\xff\xd8\xff\xd9"
