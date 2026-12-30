from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from threading import Event

from app.contracts import ConfirmedIncidentEvent
from app.messaging import IncidentEventHandler
from app.repository import IncidentRepository


class PersistedIncidentSpy:
    def __init__(self, repository: IncidentRepository) -> None:
        self._repository = repository
        self.calls = 0
        self.notified = Event()

    def notify(self, event: ConfirmedIncidentEvent, evidence_path=None) -> None:
        assert self._repository.get_incident(event.event_id) is not None
        self.calls += 1
        self.notified.set()


def test_event_handler_persists_before_one_alert_and_deduplicates(tmp_path) -> None:
    repository = IncidentRepository(tmp_path / "events.db")
    notifier = PersistedIncidentSpy(repository)
    event = ConfirmedIncidentEvent(
        event_id="evt_1",
        camera_id="camera-1",
        occurred_at=datetime.now(timezone.utc),
        timestamp_seconds=1.5,
        frame_index=45,
        model={"name": "detector", "version": "1.0"},
        decision={"positive_frames": 3, "window_frames": 5},
        detections=[{"label": "fire", "confidence": 0.9, "bbox": (1, 2, 10, 12)}],
        evidence_group_id="evt_1",
    )
    with ThreadPoolExecutor(max_workers=2) as executor:
        handler = IncidentEventHandler(
            repository,
            notifier,
            executor,
            executor,
            report_generator=None,
        )
        handler.handle(event, None)
        handler.handle(event, None)
        assert notifier.notified.wait(timeout=2)

    assert notifier.calls == 1


def test_mqtt_runtime_configures_credentials_only_when_username_is_set(tmp_path) -> None:
    from app.config import Settings
    from app.messaging import MqttRuntime

    repo = IncidentRepository(tmp_path / "mqtt.db")
    with ThreadPoolExecutor(max_workers=1) as executor:
        handler = IncidentEventHandler(
            repo,
            PersistedIncidentSpy(repo),
            executor,
            executor,
            report_generator=None,
        )
        anon_settings = Settings(_env_file=None, mqtt_enabled=False)
        anon_runtime = MqttRuntime(anon_settings, handler, tmp_path)
        assert anon_runtime._client._username is None

        auth_settings = Settings(
            _env_file=None,
            mqtt_enabled=False,
            mqtt_username="fire-user",
            mqtt_password="fire-password",
        )
        auth_runtime = MqttRuntime(auth_settings, handler, tmp_path)
        assert auth_runtime._client._username == b"fire-user"
        assert auth_runtime._client._password == b"fire-password"
