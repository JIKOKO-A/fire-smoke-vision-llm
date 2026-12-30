import sqlite3
from uuid import uuid4

from app.repository import IncidentRepository


def test_analysis_and_incident_are_persisted(tmp_path) -> None:
    repository = IncidentRepository(tmp_path / "test.db")
    analysis_id = repository.create_analysis("sample.mp4", tmp_path / "sample.mp4")
    repository.set_analysis_status(analysis_id, "processing")
    evidence_path = tmp_path / "evidence.jpg"
    incident_id = repository.add_incident(
        analysis_id,
        "fire",
        0.91,
        2.5,
        75,
        evidence_path,
    )

    analysis = repository.get_analysis(analysis_id)
    incidents = repository.get_incidents(analysis_id)

    assert analysis is not None
    assert analysis["status"] == "processing"
    assert len(incidents) == 1
    assert incidents[0]["id"] == incident_id
    assert incidents[0]["evidence_path"] == str(evidence_path)


def test_confirmed_event_ingestion_is_idempotent_and_keeps_all_detections(tmp_path) -> None:
    repository = IncidentRepository(tmp_path / "events.db")
    event_id = str(uuid4())
    analysis_id = repository.create_analysis("sample.mp4", tmp_path / "sample.mp4")
    event = {
        "schema_version": "1.0",
        "event_id": event_id,
        "analysis_id": analysis_id,
        "camera_id": "warehouse-1",
        "occurred_at": "2026-12-21T00:00:00+00:00",
        "timestamp_seconds": 4.0,
        "frame_index": 120,
        "model": {"name": "fire-smoke", "version": "1.0"},
        "decision": {"status": "confirmed", "positive_frames": 4, "window_frames": 6},
        "detections": [
            {"label": "fire", "confidence": 0.9, "bbox": [1, 2, 10, 12]},
            {"label": "smoke", "confidence": 0.8, "bbox": [12, 4, 20, 15]},
        ],
        "evidence_group_id": event_id,
    }

    assert repository.ingest_event(event, tmp_path / "evidence.jpg") is True
    assert repository.ingest_event(event, tmp_path / "evidence.jpg") is False
    incidents = repository.get_incidents(analysis_id)

    assert len(incidents) == 1
    assert incidents[0]["label"] == "fire"
    assert [item["label"] for item in incidents[0]["detections"]] == ["fire", "smoke"]
    assert repository.count_incidents("How many smoke incidents?") == 1
    assert len(repository.search_incidents("smoke incidents")) == 1


def test_camera_cooldown_groups_repeated_incidents_and_suppresses_duplicate_alerts(
    tmp_path,
) -> None:
    repository = IncidentRepository(tmp_path / "cooldown.db")
    event = {
        "schema_version": "1.0",
        "event_id": str(uuid4()),
        "analysis_id": None,
        "camera_id": "warehouse-1",
        "occurred_at": "2026-12-21T00:00:00+00:00",
        "timestamp_seconds": 0.0,
        "frame_index": 0,
        "model": {"name": "fire-smoke", "version": "1.0"},
        "decision": {"status": "confirmed", "positive_frames": 3, "window_frames": 5},
        "detections": [{"label": "fire", "confidence": 0.9, "bbox": [1, 2, 10, 12]}],
        "evidence_group_id": str(uuid4()),
    }

    assert repository.ingest_event(event, None, cooldown_seconds=60) is True
    event["event_id"] = str(uuid4())
    assert repository.ingest_event(event, None, cooldown_seconds=60) is False
    incidents = repository.get_incidents()

    assert len(incidents) == 1
    assert incidents[0]["occurrence_count"] == 2


def test_repository_migrates_existing_sqlite_incidents_table(tmp_path) -> None:
    database_path = tmp_path / "legacy.db"
    with sqlite3.connect(database_path) as connection:
        connection.executescript(
            """
            CREATE TABLE analyses (
                id TEXT PRIMARY KEY, video_name TEXT NOT NULL, video_path TEXT NOT NULL,
                status TEXT NOT NULL, error TEXT, created_at TEXT NOT NULL, completed_at TEXT
            );
            CREATE TABLE incidents (
                id TEXT PRIMARY KEY, analysis_id TEXT NOT NULL, label TEXT NOT NULL,
                confidence REAL NOT NULL, timestamp_seconds REAL NOT NULL, frame_index INTEGER NOT NULL,
                evidence_path TEXT NOT NULL, notification_error TEXT, created_at TEXT NOT NULL
            );
            INSERT INTO analyses VALUES ('analysis-1', 'clip.mp4', 'clip.mp4', 'completed', NULL, '2026-01-01', NULL);
            INSERT INTO incidents VALUES ('incident-1', 'analysis-1', 'fire', 0.9, 1.0, 30, 'evidence.jpg', NULL, '2026-01-01');
            """
        )

    repository = IncidentRepository(database_path)

    incident = repository.get_incident("incident-1")

    assert incident is not None
    assert incident["detections"] == []
    assert incident["camera_id"] == "uploaded-video"
    assert incident["occurrence_count"] == 1
