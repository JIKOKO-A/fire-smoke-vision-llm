import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import pytest
from pydantic import ValidationError

from app.contracts import ConfirmedIncidentEvent


def test_confirmed_event_contract_validates_decision_counts_and_safe_ids() -> None:
    event = ConfirmedIncidentEvent(
        event_id="evt_2026_0042",
        camera_id="warehouse-2",
        occurred_at=datetime.now(timezone.utc),
        timestamp_seconds=12.0,
        frame_index=360,
        model={"name": "yolo-fire-smoke", "version": "1.0"},
        decision={"positive_frames": 4, "window_frames": 6},
        detections=[{"label": "smoke", "confidence": 0.88, "bbox": (1, 2, 20, 30)}],
        evidence_group_id="evt_2026_0042",
    )

    assert event.event_id == "evt_2026_0042"
    assert event.schema_version == "1.0"


def test_event_rejects_invalid_id_and_impossible_temporal_count() -> None:
    payload = {
        "event_id": str(uuid4()),
        "camera_id": "warehouse-2",
        "occurred_at": datetime.now(timezone.utc),
        "timestamp_seconds": 12.0,
        "frame_index": 360,
        "model": {"name": "yolo-fire-smoke", "version": "1.0"},
        "decision": {"positive_frames": 7, "window_frames": 6},
        "detections": [{"label": "fire", "confidence": 0.8, "bbox": (1, 2, 20, 30)}],
        "evidence_group_id": "group",
    }

    with pytest.raises(ValidationError):
        ConfirmedIncidentEvent(**payload)

    payload["event_id"] = "../bad"
    payload["decision"] = {"positive_frames": 4, "window_frames": 6}
    with pytest.raises(ValidationError):
        ConfirmedIncidentEvent(**payload)

    payload["event_id"] = str(uuid4())
    payload["occurred_at"] = datetime(2026, 12, 21, 12, 0)
    with pytest.raises(ValidationError):
        ConfirmedIncidentEvent(**payload)


def test_versioned_contract_files_match_pydantic_schema() -> None:
    contracts_dir = Path(__file__).resolve().parent.parent / "contracts"
    schema_path = contracts_dir / "incident-event.v1.schema.json"
    assert schema_path.is_file()
    stored_schema = json.loads(schema_path.read_text(encoding="utf-8"))
    assert stored_schema == ConfirmedIncidentEvent.model_json_schema()

    samples = sorted(contracts_dir.glob("sample-*.json"))
    assert len(samples) >= 2
    for sample_path in samples:
        event = ConfirmedIncidentEvent.model_validate_json(sample_path.read_text(encoding="utf-8"))
        assert event.schema_version == "1.0"
