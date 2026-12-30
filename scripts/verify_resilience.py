"""Verify system resilience scenarios from Section 7.3 & Table 6 of the specification.

Runs entirely against an isolated temporary SQLite database and mocked transport so it
never modifies production PostgreSQL or sends live external alerts.
"""

import json
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from threading import Event
from typing import Any

import httpx

from app.config import Settings
from app.contracts import ConfirmedIncidentEvent
from app.domain import Detection
from app.messaging import IncidentEventHandler, IncidentNotifier
from app.repository import IncidentRepository
from app.temporal import TemporalConfirmer


class _OfflineReportGenerator:
    def __init__(self, repository: IncidentRepository) -> None:
        self._repository = repository
        self.attempted = Event()

    def generate(self, incident_id: str) -> None:
        self._repository.save_report(incident_id, "failed", error="Ollama unreachable (simulated)")
        self.attempted.set()
        raise httpx.ConnectError("Simulated Ollama offline failure")


def _sample_event(event_id: str, camera_id: str = "resilience-cam") -> ConfirmedIncidentEvent:
    return ConfirmedIncidentEvent(
        event_id=event_id,
        camera_id=camera_id,
        occurred_at=datetime.now(timezone.utc),
        timestamp_seconds=2.5,
        frame_index=60,
        model={"name": "fire_smoke_best", "version": "1.0"},
        decision={"status": "confirmed", "positive_frames": 3, "window_frames": 5},
        detections=[{"label": "fire", "confidence": 0.92, "bbox": (20, 30, 120, 140)}],
        evidence_group_id=event_id,
    )


def run_resilience_checks() -> dict[str, Any]:
    # 1. Temporal filter rejects isolated single-frame detection and confirms persistent 3/5
    confirmer = TemporalConfirmer(window_size=5, minimum_positive_frames=3)
    det = (Detection(label="fire", confidence=0.88, xyxy=(10, 10, 50, 50)),)
    single_confirmed = confirmer.add(det) is not None
    confirmer.add(())
    confirmer.add(det)
    persistent_confirmed = confirmer.add(det) is not None
    temporal_ok = (not single_confirmed) and persistent_confirmed

    # 2-5. Idempotency, cooldown, notification latency (<2s), and LLM-offline resilience
    with tempfile.TemporaryDirectory() as tmp:
        repo = IncidentRepository(Path(tmp) / "resilience.db")
        settings = Settings(
            _env_file=None,
            telegram_bot_token="mock-token",
            telegram_chat_id="123456",
            incident_cooldown_seconds=120,
        )
        sent_event = Event()
        send_count = 0
        dispatch_latency_ms = 0.0
        started_at = 0.0

        original_post = httpx.post

        def fake_post(url, **kwargs):
            nonlocal send_count, dispatch_latency_ms
            send_count += 1
            dispatch_latency_ms = round((time.perf_counter() - started_at) * 1000.0, 2)
            sent_event.set()
            return type("Resp", (), {"is_success": True, "status_code": 200})()

        httpx.post = fake_post  # type: ignore[assignment]
        try:
            notifier = IncidentNotifier(settings, repo)
            offline_llm = _OfflineReportGenerator(repo)
            with (
                ThreadPoolExecutor(max_workers=2) as notif_exec,
                ThreadPoolExecutor(max_workers=1) as report_exec,
            ):
                handler = IncidentEventHandler(
                    repo,
                    notifier,
                    notif_exec,
                    report_exec,
                    report_generator=offline_llm,
                    cooldown_seconds=120,
                )
                first = _sample_event("evt_resilience_1", "cam-A")
                started_at = time.perf_counter()
                handler.handle(first, None)
                # Retransmit identical event_id (MQTT QoS 1 duplicate)
                handler.handle(first, None)
                # Send new event_id on same camera within 120s cooldown
                second = _sample_event("evt_resilience_2", "cam-A")
                handler.handle(second, None)

                assert sent_event.wait(timeout=3.0), "Urgent notification was not dispatched"
                assert offline_llm.attempted.wait(timeout=3.0), "Offline LLM was not attempted"

            incidents = repo.get_incidents()
            logs = repo.get_notification_logs("evt_resilience_1")
            report = repo.get_report("evt_resilience_1")
        finally:
            httpx.post = original_post  # type: ignore[assignment]
            repo.engine.dispose()

    idempotency_ok = len(incidents) == 1 and send_count == 1
    cooldown_ok = len(incidents) == 1 and incidents[0]["occurrence_count"] == 2
    latency_ok = dispatch_latency_ms < 2000.0
    llm_offline_ok = (
        len(incidents) == 1
        and [row["status"] for row in logs] == ["sent"]
        and report is not None
        and report["status"] == "failed"
    )
    all_passed = all([temporal_ok, idempotency_ok, cooldown_ok, latency_ok, llm_offline_ok])
    return {
        "all_passed": all_passed,
        "checks": {
            "temporal_confirmation_filter": temporal_ok,
            "mqtt_event_id_idempotency": idempotency_ok,
            "camera_cooldown_anti_spam": cooldown_ok,
            "urgent_alert_under_2s": latency_ok,
            "urgent_alert_latency_ms": dispatch_latency_ms,
            "ollama_offline_resilience": llm_offline_ok,
        },
    }


def main() -> None:
    result = run_resilience_checks()
    print(json.dumps(result, indent=2))
    if not result["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
