from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.config import get_settings
from app.domain import Detection
from app.main import app


def _write_sample_video(path: Path, frames: int = 12, fps: float = 4.0) -> None:
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        fps,
        (160, 120),
    )
    assert writer.isOpened()
    try:
        for idx in range(frames):
            frame = np.full((120, 160, 3), (20, 30, min(255, idx * 20)), dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()


def test_analysis_timeline_and_frame_extraction_endpoints(tmp_path, monkeypatch) -> None:
    upload_dir = tmp_path / "uploads"
    evidence_dir = tmp_path / "evidence"
    upload_dir.mkdir()
    model_file = tmp_path / "dummy.pt"
    model_file.write_bytes(b"weights")

    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "visual.db"))
    monkeypatch.setenv("UPLOAD_DIR", str(upload_dir))
    monkeypatch.setenv("EVIDENCE_DIR", str(evidence_dir))
    monkeypatch.setenv("MODEL_PATH", str(model_file))
    monkeypatch.setenv("API_ACCESS_TOKEN", "")
    monkeypatch.setenv("SAMPLE_INTERVAL_SECONDS", "0.25")
    monkeypatch.setenv("CONFIRMATION_WINDOW", "3")
    monkeypatch.setenv("MIN_POSITIVE_FRAMES", "2")
    monkeypatch.setenv("MQTT_ENABLED", "false")
    monkeypatch.setenv("GENAI_ENABLED", "false")
    get_settings.cache_clear()

    video_path = upload_dir / "sample.avi"
    _write_sample_video(video_path, frames=8, fps=4.0)

    try:
        with TestClient(app) as client:
            services = client.app.state.services
            monkeypatch.setattr(
                services.detector,
                "predict",
                lambda _frame: (Detection(label="fire", confidence=0.91, xyxy=(10, 15, 90, 85)),),
            )
            analysis_id = services.repository.create_analysis("sample.avi", video_path)
            services.processor.process(analysis_id, video_path)

            listed = client.get("/api/v1/analyses")
            detail = client.get(f"/api/v1/analyses/{analysis_id}")
            frame_resp = client.get(f"/api/v1/analyses/{analysis_id}/frame?t=0.5&annotate=true")
            video_resp = client.get(f"/api/v1/analyses/{analysis_id}/video")

            outside_video = tmp_path / "outside.avi"
            _write_sample_video(outside_video, frames=4, fps=4.0)
            outside_id = services.repository.create_analysis("outside.avi", outside_video)
            outside_frame = client.get(f"/api/v1/analyses/{outside_id}/frame?t=0")
            outside_video_resp = client.get(f"/api/v1/analyses/{outside_id}/video")

        assert listed.status_code == 200
        assert any(item["id"] == analysis_id for item in listed.json())

        assert detail.status_code == 200
        payload = detail.json()
        assert payload["status"] == "completed"
        assert payload["has_video"] is True
        assert payload["duration_seconds"] > 0
        assert len(payload["timeline"]) >= 2
        assert payload["timeline"][0]["detections"][0]["label"] == "fire"
        assert len(payload["incidents"]) == 1

        assert frame_resp.status_code == 200
        assert frame_resp.headers["content-type"] == "image/jpeg"
        assert int(frame_resp.headers["x-detection-count"]) >= 1
        decoded = cv2.imdecode(np.frombuffer(frame_resp.content, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert decoded is not None and decoded.shape[:2] == (120, 160)

        assert video_resp.status_code == 200
        assert outside_frame.status_code == 404
        assert outside_video_resp.status_code == 404
    finally:
        get_settings.cache_clear()


def test_live_camera_frame_confirmation_recording_cooldown_and_reset(tmp_path, monkeypatch) -> None:
    evidence_dir = tmp_path / "evidence"
    model_file = tmp_path / "dummy.pt"
    model_file.write_bytes(b"weights")

    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "live.db"))
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("EVIDENCE_DIR", str(evidence_dir))
    monkeypatch.setenv("MODEL_PATH", str(model_file))
    monkeypatch.setenv("API_ACCESS_TOKEN", "")
    monkeypatch.setenv("CONFIRMATION_WINDOW", "3")
    monkeypatch.setenv("MIN_POSITIVE_FRAMES", "2")
    monkeypatch.setenv("INCIDENT_COOLDOWN_SECONDS", "120")
    monkeypatch.setenv("MQTT_ENABLED", "false")
    monkeypatch.setenv("GENAI_ENABLED", "false")
    get_settings.cache_clear()

    success, encoded = cv2.imencode(".jpg", np.zeros((120, 160, 3), dtype=np.uint8))
    assert success
    jpeg_bytes = encoded.tobytes()

    try:
        with TestClient(app) as client:
            services = client.app.state.services
            monkeypatch.setattr(
                services.detector,
                "predict",
                lambda _frame, **_kw: (
                    Detection(label="smoke", confidence=0.84, xyxy=(12, 18, 100, 95)),
                ),
            )

            bad_cam = client.post(
                "/api/v1/live/frame",
                files={"file": ("frame.jpg", jpeg_bytes, "image/jpeg")},
                data={"camera_id": "../escape"},
            )
            bad_img = client.post(
                "/api/v1/live/frame",
                files={"file": ("frame.jpg", b"not-an-image", "image/jpeg")},
                data={"camera_id": "webcam-1"},
            )

            first = client.post(
                "/api/v1/live/frame",
                files={"file": ("frame.jpg", jpeg_bytes, "image/jpeg")},
                data={"camera_id": "webcam-1", "record_incident": "true"},
            )
            second = client.post(
                "/api/v1/live/frame",
                files={"file": ("frame.jpg", jpeg_bytes, "image/jpeg")},
                data={"camera_id": "webcam-1", "record_incident": "true"},
            )
            third = client.post(
                "/api/v1/live/frame",
                files={"file": ("frame.jpg", jpeg_bytes, "image/jpeg")},
                data={"camera_id": "webcam-1", "record_incident": "true"},
            )
            reset = client.post("/api/v1/live/reset", json={"camera_id": "webcam-1"})
            after_reset = client.post(
                "/api/v1/live/frame",
                files={"file": ("frame.jpg", jpeg_bytes, "image/jpeg")},
                data={"camera_id": "webcam-1", "record_incident": "false"},
            )
            incidents = client.get("/api/v1/incidents")

        assert bad_cam.status_code == 422
        assert bad_img.status_code == 422

        r1 = first.json()
        assert first.status_code == 200
        assert r1["confirmed"] is False
        assert r1["incident_recorded"] is False
        assert r1["confirmation"]["positive_frames"]["smoke"] == 1

        r2 = second.json()
        assert second.status_code == 200
        assert r2["confirmed"] is True
        assert r2["confirmed_labels"] == ["smoke"]
        assert r2["incident_recorded"] is True
        assert r2["incident_id"]
        assert (evidence_dir / "live" / f"{r2['incident_id']}.jpg").is_file()

        r3 = third.json()
        assert third.status_code == 200
        assert r3["confirmed"] is True
        assert r3["incident_recorded"] is False
        assert r3["cooldown_active"] is True

        assert reset.status_code == 200
        r4 = after_reset.json()
        assert r4["frame_index"] == 1
        assert r4["confirmed"] is False

        assert incidents.status_code == 200
        assert len(incidents.json()) == 1
        assert incidents.json()[0]["camera_id"] == "webcam-1"
    finally:
        get_settings.cache_clear()


def test_triage_filters_export_analytics_and_annotated_mp4(tmp_path, monkeypatch) -> None:
    upload_dir = tmp_path / "uploads"
    evidence_dir = tmp_path / "evidence"
    upload_dir.mkdir()
    model_file = tmp_path / "dummy.pt"
    model_file.write_bytes(b"weights")

    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "triage.db"))
    monkeypatch.setenv("UPLOAD_DIR", str(upload_dir))
    monkeypatch.setenv("EVIDENCE_DIR", str(evidence_dir))
    monkeypatch.setenv("MODEL_PATH", str(model_file))
    monkeypatch.setenv("API_ACCESS_TOKEN", "")
    monkeypatch.setenv("SAMPLE_INTERVAL_SECONDS", "0.25")
    monkeypatch.setenv("CONFIRMATION_WINDOW", "3")
    monkeypatch.setenv("MIN_POSITIVE_FRAMES", "2")
    monkeypatch.setenv("MQTT_ENABLED", "false")
    monkeypatch.setenv("GENAI_ENABLED", "false")
    get_settings.cache_clear()

    video_path = upload_dir / "clip.avi"
    _write_sample_video(video_path, frames=8, fps=4.0)

    try:
        with TestClient(app) as client:
            services = client.app.state.services
            monkeypatch.setattr(
                services.detector,
                "predict",
                lambda _frame, **_kw: (
                    Detection(label="fire", confidence=0.88, xyxy=(20, 20, 90, 90)),
                ),
            )
            analysis_id = services.repository.create_analysis("clip.avi", video_path)
            services.processor.process(analysis_id, video_path)

            incidents = client.get("/api/v1/incidents").json()
            assert len(incidents) == 1
            inc_id = incidents[0]["id"]

            reviewed = client.patch(
                f"/api/v1/incidents/{inc_id}/review",
                json={"review_status": "false_alarm", "review_note": "sun reflection"},
            )
            filtered_hit = client.get(
                "/api/v1/incidents?label=fire&review_status=false_alarm&q=reflection"
            )
            filtered_miss = client.get("/api/v1/incidents?label=smoke")
            csv_export = client.get("/api/v1/incidents/export?format=csv")
            json_export = client.get("/api/v1/incidents/export?format=json")
            summary = client.get("/api/v1/analytics/summary?days=14")
            annotated_mp4 = client.get(f"/api/v1/analyses/{analysis_id}/annotated-video")

        assert reviewed.status_code == 200
        assert reviewed.json()["review_status"] == "false_alarm"
        assert reviewed.json()["review_note"] == "sun reflection"

        assert len(filtered_hit.json()) == 1
        assert filtered_miss.json() == []

        assert csv_export.status_code == 200
        assert "sun reflection" in csv_export.text
        assert json_export.status_code == 200
        assert len(json_export.json()) == 1

        stats = summary.json()
        assert stats["total_incidents"] == 1
        assert stats["fire_incidents"] == 1
        assert stats["review_counts"]["false_alarm"] == 1
        assert stats["false_alarm_rate"] == 1.0

        assert annotated_mp4.status_code == 200
        assert annotated_mp4.headers["content-type"] == "video/mp4"
        assert len(annotated_mp4.content) > 100
    finally:
        get_settings.cache_clear()


def test_live_roi_threshold_and_stream_validation(tmp_path, monkeypatch) -> None:
    from app.streams import redact_stream_url, validate_stream_url

    assert (
        redact_stream_url("rtsp://admin:supersecret@192.168.1.5:554/stream1")
        == "rtsp://admin:***@192.168.1.5:554/stream1"
    )
    assert validate_stream_url("rtsp://192.168.1.5:554/stream1").startswith("rtsp://")

    model_file = tmp_path / "dummy.pt"
    model_file.write_bytes(b"weights")
    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "roi.db"))
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("EVIDENCE_DIR", str(tmp_path / "evidence"))
    monkeypatch.setenv("MODEL_PATH", str(model_file))
    monkeypatch.setenv("API_ACCESS_TOKEN", "")
    monkeypatch.setenv("MQTT_ENABLED", "false")
    monkeypatch.setenv("GENAI_ENABLED", "false")
    get_settings.cache_clear()

    success, encoded = cv2.imencode(".jpg", np.zeros((100, 100, 3), dtype=np.uint8))
    assert success
    jpeg_bytes = encoded.tobytes()

    captured_thresholds: list[float | None] = []

    def fake_predict(_frame, confidence_threshold=None):
        captured_thresholds.append(confidence_threshold)
        return (Detection(label="fire", confidence=0.9, xyxy=(5, 5, 25, 25)),)

    try:
        with TestClient(app) as client:
            monkeypatch.setattr(client.app.state.services.detector, "predict", fake_predict)

            outside_roi = client.post(
                "/api/v1/live/frame",
                files={"file": ("f.jpg", jpeg_bytes, "image/jpeg")},
                data={"camera_id": "roi-cam", "confidence_threshold": "0.6", "roi": "0.5,0.5,1,1"},
            )
            inside_roi = client.post(
                "/api/v1/live/frame",
                files={"file": ("f.jpg", jpeg_bytes, "image/jpeg")},
                data={"camera_id": "roi-cam", "confidence_threshold": "0.6", "roi": "0,0,0.4,0.4"},
            )
            bad_roi = client.post(
                "/api/v1/live/frame",
                files={"file": ("f.jpg", jpeg_bytes, "image/jpeg")},
                data={"camera_id": "roi-cam", "roi": "0.8,0.8,0.2,0.2"},
            )
            bad_stream = client.post(
                "/api/v1/streams",
                json={"camera_id": "cam-1", "url": "file:///etc/passwd"},
            )
            empty_streams = client.get("/api/v1/streams")

        assert outside_roi.status_code == 200
        assert outside_roi.json()["detections"] == []
        assert inside_roi.status_code == 200
        assert len(inside_roi.json()["detections"]) == 1
        assert captured_thresholds == [0.6, 0.6]
        assert bad_roi.status_code == 422
        assert bad_stream.status_code == 422
        assert empty_streams.status_code == 200
        assert empty_streams.json() == []
    finally:
        get_settings.cache_clear()


def test_stale_reports_are_recovered_on_startup_and_retry_regenerates(
    tmp_path, monkeypatch
) -> None:
    db_path = tmp_path / "stale.db"
    monkeypatch.setenv("DATABASE_PATH", str(db_path))
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("EVIDENCE_DIR", str(tmp_path / "evidence"))
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing.pt"))
    monkeypatch.setenv("API_ACCESS_TOKEN", "")
    monkeypatch.setenv("MQTT_ENABLED", "false")
    monkeypatch.setenv("GENAI_ENABLED", "true")
    get_settings.cache_clear()

    from app.repository import IncidentRepository

    repo = IncidentRepository(db_path)
    repo.ingest_event(
        {
            "schema_version": "1.0",
            "event_id": "stale_evt_1",
            "analysis_id": None,
            "camera_id": "cam-stale",
            "occurred_at": "2026-12-29T00:00:00+00:00",
            "timestamp_seconds": 0.0,
            "frame_index": 1,
            "model": {"name": "detector", "version": "1.0"},
            "decision": {"status": "confirmed", "positive_frames": 3, "window_frames": 5},
            "detections": [{"label": "fire", "confidence": 0.85, "bbox": [1, 2, 10, 12]}],
            "evidence_group_id": "stale_evt_1",
        },
        None,
    )
    repo.save_report("stale_evt_1", "generating")
    repo.engine.dispose()

    try:
        with TestClient(app) as client:
            before = client.get("/api/v1/incidents/stale_evt_1/report").json()
            assert before["status"] == "failed"
            assert "restart" in before["error"]

            regenerated: list[tuple[str, str]] = []
            monkeypatch.setattr(
                client.app.state.services.nlp,
                "generate",
                lambda iid, language="en": (
                    regenerated.append((iid, language)),
                    client.app.state.services.repository.save_report(
                        iid, "ready", content='{"title":"ok"}'
                    ),
                ),
            )
            retry = client.post(
                "/api/v1/incidents/stale_evt_1/report/retry",
                json={"language": "fr"},
            )
            after = client.get("/api/v1/incidents/stale_evt_1/report").json()

        assert retry.status_code == 202
        assert retry.json()["language"] == "fr"
        assert regenerated == [("stale_evt_1", "fr")]
        assert after["status"] == "ready"
    finally:
        get_settings.cache_clear()


def test_delete_incident_and_sse_event_broker(tmp_path, monkeypatch) -> None:
    import asyncio
    import json

    from app.events import EventBroker

    evidence_dir = tmp_path / "evidence"
    evidence_dir.mkdir()
    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "del.db"))
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("EVIDENCE_DIR", str(evidence_dir))
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing.pt"))
    monkeypatch.setenv("API_ACCESS_TOKEN", "")
    monkeypatch.setenv("MQTT_ENABLED", "false")
    monkeypatch.setenv("GENAI_ENABLED", "false")
    get_settings.cache_clear()

    ev_file = evidence_dir / "del_evt.jpg"
    ev_file.write_bytes(b"\xff\xd8\xff\xd9")

    try:
        with TestClient(app) as client:
            repo = client.app.state.services.repository
            repo.ingest_event(
                {
                    "schema_version": "1.0",
                    "event_id": "del_evt_1",
                    "analysis_id": None,
                    "camera_id": "cam-del",
                    "occurred_at": "2026-12-29T00:00:00+00:00",
                    "timestamp_seconds": 0.0,
                    "frame_index": 1,
                    "model": {"name": "detector", "version": "1.0"},
                    "decision": {"status": "confirmed", "positive_frames": 3, "window_frames": 5},
                    "detections": [{"label": "smoke", "confidence": 0.8, "bbox": [1, 2, 10, 12]}],
                    "evidence_group_id": "del_evt_1",
                },
                ev_file,
            )
            deleted = client.delete("/api/v1/incidents/del_evt_1")
            missing = client.delete("/api/v1/incidents/del_evt_1")
            remaining = client.get("/api/v1/incidents").json()

        assert deleted.status_code == 200
        assert missing.status_code == 404
        assert remaining == []
        assert not ev_file.exists()
    finally:
        get_settings.cache_clear()

    async def _check_broker() -> str:
        broker = EventBroker()
        stream = broker.subscribe(heartbeat_seconds=1.0)
        connected = await anext(stream)
        assert connected == ": connected\n\n"
        broker.publish("incident_created", {"incident_id": "sse_1", "label": "fire"})
        chunk = await anext(stream)
        await stream.aclose()
        return chunk

    sse_chunk = asyncio.run(_check_broker())
    assert sse_chunk.startswith("event: incident_created\ndata: ")
    payload = json.loads(sse_chunk.split("data: ", 1)[1])
    assert payload["data"]["incident_id"] == "sse_1"


def test_live_detection_quality_options_and_health_config(tmp_path, monkeypatch) -> None:
    model_file = tmp_path / "dummy.onnx"
    model_file.write_bytes(b"weights")

    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "qual.db"))
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("EVIDENCE_DIR", str(tmp_path / "evidence"))
    monkeypatch.setenv("MODEL_PATH", str(model_file))
    monkeypatch.setenv("API_ACCESS_TOKEN", "")
    monkeypatch.setenv("CONFIRMATION_WINDOW", "3")
    monkeypatch.setenv("MIN_POSITIVE_FRAMES", "2")
    monkeypatch.setenv("MQTT_ENABLED", "false")
    monkeypatch.setenv("GENAI_ENABLED", "false")
    get_settings.cache_clear()

    static_img = np.full((120, 160, 3), 50, dtype=np.uint8)
    ok, enc_static = cv2.imencode(".jpg", static_img)
    assert ok
    captured_kwargs: list[dict] = []

    try:
        with TestClient(app) as client:
            services = client.app.state.services

            def fake_predict(_frame, **kwargs):
                captured_kwargs.append(kwargs)
                return (Detection(label="fire", confidence=0.82, xyxy=(20, 20, 80, 80)),)

            monkeypatch.setattr(services.detector, "predict", fake_predict)

            health = client.get("/health").json()
            assert health["detection_config"]["min_spatial_iou"] == 0.1
            assert health["detection_config"]["enhance_low_light"] is True

            # Frame 1 with motion_filter=true passes (baseline frame)
            r1 = client.post(
                "/api/v1/live/frame",
                files={"file": ("f1.jpg", enc_static.tobytes(), "image/jpeg")},
                data={
                    "camera_id": "cam-qual",
                    "fire_confidence_threshold": "0.45",
                    "smoke_confidence_threshold": "0.25",
                    "enhance_low_light": "true",
                    "tiling": "false",
                    "motion_filter": "true",
                },
            )
            # Frame 2 identical static image -> motion filter rejects static box!
            r2 = client.post(
                "/api/v1/live/frame",
                files={"file": ("f2.jpg", enc_static.tobytes(), "image/jpeg")},
                data={
                    "camera_id": "cam-qual",
                    "fire_confidence_threshold": "0.45",
                    "smoke_confidence_threshold": "0.25",
                    "enhance_low_light": "true",
                    "tiling": "false",
                    "motion_filter": "true",
                },
            )

        assert r1.status_code == 200
        assert r2.status_code == 200
        d1 = r1.json()
        d2 = r2.json()
        assert d1["fire_confidence_threshold"] == 0.45
        assert d1["smoke_confidence_threshold"] == 0.25
        assert d1["motion_filter"] is True
        assert len(d1["detections"]) == 1
        assert d2["detections"] == []
        assert d2["confirmed"] is False
        assert captured_kwargs[0]["fire_threshold"] == 0.45
        assert captured_kwargs[0]["smoke_threshold"] == 0.25
    finally:
        get_settings.cache_clear()
