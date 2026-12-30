# Versioned Event Contract (`schema_version: "1.0"`)

This directory stores the shared interface contract between the **Vision** producer (`OpenCV + YOLO + TemporalConfirmer`) and the **Backend / IoT / GenAI** consumer (`Mosquitto + FastAPI + PostgreSQL + LangChain/Ollama`).

## Files

- `incident-event.v1.schema.json`: Canonical JSON Schema generated from `app.contracts.ConfirmedIncidentEvent`.
- `sample-fire-event.json`: Validated example payload with both `fire` and `smoke` detections.
- `sample-smoke-event.json`: Validated example payload from an uploaded video analysis.

## Transport Rules

1. **MQTT Metadata Only:** Published with QoS `1` (`retain=False`) to `fire/alerts/{camera_id}`. Image binaries are never placed in MQTT payloads.
2. **HTTP Evidence Upload:** Annotated JPEG evidence is uploaded separately via `POST /api/v1/incidents/{event_id}/evidence` (`multipart/form-data`, `Authorization: Bearer <INTERNAL_API_TOKEN>`).
3. **Idempotency & Cooldown:** The backend deduplicates retransmissions by `event_id` and aggregates repeated events per `camera_id` within `INCIDENT_COOLDOWN_SECONDS`.
4. **Contract Protection:** `tests/test_contracts.py` automatically verifies that `incident-event.v1.schema.json` stays synchronized with `ConfirmedIncidentEvent` and that all `sample-*.json` payloads validate cleanly.
