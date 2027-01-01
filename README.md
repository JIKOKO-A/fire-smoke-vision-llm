<div align="center">

# Early Fire & Smoke Detection

**Real-time computer vision, event-driven IoT alerting, and grounded local GenAI incident intelligence — architected for deterministic, low-latency safety workflows.**

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?style=flat-square&logo=fastapi&logoColor=white)](app/main.py)
[![YOLO11m ONNX](https://img.shields.io/badge/Vision-YOLO11m%20ONNX-FF453A?style=flat-square)](app/detection.py)
[![MQTT QoS 1](https://img.shields.io/badge/IoT-MQTT%20QoS%201-660066?style=flat-square&logo=eclipsemosquitto&logoColor=white)](app/messaging.py)
[![PostgreSQL 17](https://img.shields.io/badge/Database-PostgreSQL%2017-4169E1?style=flat-square&logo=postgresql&logoColor=white)](docker-compose.yml)
[![Ollama & LangChain](https://img.shields.io/badge/GenAI-Ollama%20%2B%20LangChain-111111?style=flat-square)](app/nlp.py)
[![Docker Compose](https://img.shields.io/badge/Deploy-Docker%20Compose-2496ED?style=flat-square&logo=docker&logoColor=white)](docker-compose.yml)
[![Tests](https://img.shields.io/badge/Tests-66%20Passing-059669?style=flat-square)](tests/)

[Overview](#overview) · [Architecture](#system-architecture) · [Capabilities](#core-capabilities) · [Quick Start](#quick-start) · [Benchmarks](#benchmarks--evaluation) · [API Reference](#api-reference) · [Repository](#repository-structure) · [Team](#team--contributions)

</div>

---

> [!WARNING]
> **Safety Notice:** This repository is an academic engineering prototype — **not** a certified fire detection or life-safety alarm system. Always maintain certified fire alarms and approved emergency procedures, and never rely on this prototype as the sole basis for safety decisions.

---

## Overview

**Early Fire & Smoke Detection** combines a deterministic **Computer Vision pipeline** (OpenCV + YOLO11m ONNX + spatio-temporal confirmation) with an **event-driven IoT backend** (Mosquitto MQTT + FastAPI + PostgreSQL + Telegram/n8n/SMTP) and a **100% local GenAI & RAG layer** (LangChain + Ollama `qwen2.5:3b`).

The core architectural guarantee is strict **path separation**: incident confirmation and urgent notifications run deterministically in milliseconds and **never** depend on or wait for the LLM. If Ollama, RAG, or any external webhook is unavailable, incidents remain persisted and priority alerts still fire.

### Key Measured Metrics

| Metric | Result | Benchmark Scope |
| :--- | :---: | :--- |
| **Urgent Alert Dispatch Latency** | **`16.2 ms`** | Isolated end-to-end resilience check (`< 2s` target) |
| **Smoke Detection (FIRESENSE)** | **`100.0%` F1** | 22 clips (13+, 9−): `100%` precision, `100%` recall, `0` FP |
| **Fire Detection (FIRESENSE)** | **`95.7%` F1** | 27 clips (11+, 16−): `100%` recall; `0` FP with IoU ≥ `0.10` + CLAHE |
| **BM25 SOP Retrieval (EN / FR)** | **`1.000` MRR** | `100%` Recall@1 & Recall@3 across 5 bilingual safety docs |
| **LLM Structured JSON Compliance** | **`100%`** | First-pass Pydantic schema validity (`qwen2.5:3b` on CPU) |
| **Automated Test Suite** | **`66 / 66`** | Unit, contract, temporal, vision, API, SSE, and RAG tests |

---

## System Architecture

### Dual-Path Event Flow

```mermaid
flowchart LR
    subgraph Vision["Computer Vision Pole (Deterministic)"]
        SRC["Video / Webcam / RTSP"] --> CV["OpenCV Sampling + LAB CLAHE"]
        CV --> YOLO["YOLO11m ONNX + Optional 2x2 Tiling"]
        YOLO --> TEMP["Motion Filter + Spatio-Temporal IoU (3/5)"]
        TEMP --> EV["Annotated Evidence JPEG"]
    end

    subgraph Priority["Priority Alert Path (Non-Blocking)"]
        EV -->|"HTTP POST multipart"| API["FastAPI Backend"]
        TEMP -->|"JSON Metadata (MQTT QoS 1)"| MQTT["Mosquitto Broker"]
        MQTT --> API
        API --> DB[("PostgreSQL 17\nIdempotency + 120s Cooldown")]
        DB --> NOTIF["Telegram Photo / n8n / SMTP\n(Auto-Retry)"]
        API -->|"SSE text/event-stream"| UI["Operations Dashboard"]
    end

    subgraph GenAI["Async GenAI & RAG Path (Decoupled)"]
        DB -.->|"Async Background Task"| LLM["LangChain + Ollama (Qwen2.5 / Llama)"]
        DOCS[("docs/safety/*.md\nBM25 Index")] -.-> LLM
        LLM -.->|"Pydantic JSON Reports + Citations"| UI
    end
```

### Vision Confirmation Pipeline

```mermaid
flowchart LR
    F["Raw Frame"] --> L["Adaptive LAB CLAHE\n(Low-Light / Hazy Only)"]
    L --> Y["YOLO11m ONNX\nPer-Class Fire / Smoke Thresholds"]
    Y --> N["Min-Area Filter +\nClass-Aware NMS"]
    N --> M["Optional MotionVerifier\ncv2.absdiff Flicker Check"]
    M --> T["TemporalConfirmer\nWindow 5 · Min 3 · IoU >= 0.10"]
    T -->|"Confirmed"| OUT["Aligned Box + Evidence JPEG\n+ Versioned JSON v1.0"]
```

### Engineering Principles

1. **Deterministic Safety Decisions** — Confirmation relies strictly on explicit vision thresholds, spatial IoU tracking, and configurable temporal rules. The LLM summarizes persisted facts and retrieves SOPs; it never overrides detection state or delays notifications.
2. **Decoupled Media & Telemetry** — Heavy image binaries never traverse MQTT. Annotated JPEG evidence is uploaded via authenticated HTTP multipart (`POST /api/v1/incidents/{event_id}/evidence`), while lightweight versioned JSON metadata publishes over MQTT QoS 1 (`fire/alerts/{camera_id}`).
3. **Idempotency & Anti-Spam** — MQTT retransmissions are deduplicated by `event_id`; sustained incidents on the same `camera_id` aggregate inside a configurable cooldown window (`INCIDENT_COOLDOWN_SECONDS=120`) instead of flooding operators.
4. **Graceful Degradation** — Notification channels (Telegram, n8n, SMTP) execute independently with up to 2 automatic retries on transient failures. Local fallback persists incidents even if MQTT or Ollama is offline.

---

## Core Capabilities

<table>
<tr>
<td width="50%" valign="top">

### Vision & Real-Time Perception
- **YOLO11m ONNX Inference:** Thread-safe CPU/CUDA execution via Ultralytics + ONNX Runtime (`app/detection.py`).
- **Per-Class Thresholds & Noise Rejection:** Independent `fire` and `smoke` confidence thresholds, configurable NMS IoU (`0.45`), and speckle filtering (`MIN_BOX_AREA_RATIO`).
- **Adaptive LAB CLAHE:** Boosts luminance (`L` channel) only on dark (`mean < 65`) or hazy (`std < 30`) scenes while preserving flame/smoke chromaticity (`A/B` channels).
- **2×2 Overlapping Tiling:** Optional 15%-overlap crop inference + class-aware NMS for small/distant flames and early smoke.
- **Spatio-Temporal IoU Tracking:** Sliding window (`3/5` frames) with connected spatial clustering (`MIN_SPATIAL_IOU=0.10`) rejects scattered reflections and aligns evidence boxes to the confirmed frame.
- **Static-Object Motion Filter:** Optional blurred `cv2.absdiff` check (`MotionVerifier`) rejects stationary lamps/exit signs while tolerating camera pan/shake.
- **Live & RTSP Monitoring:** Up to `928px` live webcam analysis with draggable **Watch Zone (ROI)** plus up to 4 concurrent background `rtsp://` / `http://` camera streams with credential redaction.

</td>
<td width="50%" valign="top">

### Backend, Operations & Grounded GenAI
- **Event-Driven FastAPI + PostgreSQL:** SQLAlchemy persistence for analyses, incidents, detections, evidence paths, reports, and notification audit logs.
- **Real-Time Multi-Channel Alerts:** Telegram `sendPhoto` (annotated evidence attached, `sendMessage` fallback), importable n8n webhook (`n8n/fire-alert-workflow.json`), and direct SMTP email with retry & delivery history.
- **Minimal Operations Dashboard (`/`):** Four-tab web console (`Incidents`, `Live`, `Analytics`, `Assistant`) with Light/Dark theme toggle, real-time SSE toast alerts, visual timeline/heatmap/confidence-curve Inspector, frame scrubber, downloadable annotated `.mp4`, operator triage (`open` / `confirmed` / `false_alarm`), printable incident dossiers, and CSV/JSON export.
- **Bilingual Structured Reports (EN / FR):** Local Ollama (`qwen2.5:3b` / Llama) via LangChain producing Pydantic-validated JSON incident reports and periodic surveillance summaries (24h / 7d / 30d).
- **Multi-Turn Safety Assistant (BM25 RAG):** Conversational Q&A over persisted incident records (fixed read-only queries, zero arbitrary SQL) and `docs/safety/*.md` returning verbatim cited SOP excerpts and explicit `insufficient_data` signaling.

</td>
</tr>
</table>

---

## Quick Start

### 1. Run the Full Stack with Docker Compose (Recommended)

Requires **Docker Desktop** with Compose v2. From PowerShell in the repository root:

```powershell
# 1. Create your local environment file
Copy-Item .env.example .env
```

Edit `.env` and set local values for `POSTGRES_PASSWORD` (alphanumeric), `INTERNAL_API_TOKEN`, and `N8N_ENCRYPTION_KEY`. Place your compatible fire/smoke ONNX or PyTorch checkpoint in `models/` (default container path: `models/fire_smoke_best.onnx`). Keep `.env` private and never commit secrets.

```powershell
# 2. Build and launch all 5 services (api, postgres, mosquitto, n8n, ollama)
docker compose up --build -d

# 3. Verify container health
docker compose ps
```

### 2. Enable Local GenAI Reports & RAG Assistant (Optional)

Ollama starts automatically without pre-downloading weights. Pull the configured model, enable `GENAI_ENABLED=true` in `.env`, and recreate the API container:

```powershell
docker compose exec ollama ollama pull qwen2.5:3b
docker compose up -d --force-recreate api
```

### Service Endpoints

| Service | Local URL | Purpose |
| :--- | :--- | :--- |
| **Operations Dashboard** | http://localhost:8000/ | Minimal 4-tab console (`Incidents`, `Live`, `Analytics`, `Assistant`) |
| **OpenAPI / Swagger UI** | http://localhost:8000/docs | Interactive REST API documentation |
| **Health & Readiness** | http://localhost:8000/health | Model, MQTT, notification, GenAI, and threshold status |
| **n8n Workflow UI** | http://localhost:5678/ | Optional alert automation (`n8n/fire-alert-workflow.json`) |

> [!NOTE]
> All published ports bind strictly to `127.0.0.1` (loopback) by default. The full stack starts even without a model checkpoint (`model_ready: false`), returning HTTP `503` on video inference requests until a compatible checkpoint is placed in `models/`.

---

<details>
<summary><strong>Run Directly on Windows (Without Docker)</strong></summary>

Python 3.12 is recommended. In PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
# For CUDA GPU inference/training, install a compatible PyTorch build from pytorch.org first.
python -m pip install -e ".[dev,genai]"
Copy-Item .env.example .env
```

Set `MODEL_PATH=models/fire_smoke_best.onnx` (or `.pt`) and keep `MQTT_ENABLED=false` for standalone SQLite operation (`data/fire_smoke.db`), then start the server:

```powershell
uvicorn app.main:app --reload
```

</details>

<details>
<summary><strong>Configure Alert Channels (Telegram, n8n, or SMTP)</strong></summary>

Each configured channel runs independently; a failure in one never blocks delivery to others.

**Telegram (Direct Photo + Caption — No n8n or SMTP Required)**
1. Create a bot via `@BotFather` and store the token securely.
2. Send `/start` to your bot, then fetch your `chat.id` from `https://api.telegram.org/bot<BOT_TOKEN>/getUpdates`.
3. Set `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` in `.env` (never commit tokens to Git, screenshots, or workflows).
4. Recreate the API service: `docker compose up -d --force-recreate api`.

**n8n Webhook Workflow**
1. Open http://localhost:5678/ and finish local setup.
2. Import `n8n/fire-alert-workflow.json`, configure the destination email/SMTP credential, and activate the workflow.
3. Set `N8N_WEBHOOK_URL=http://n8n:5678/webhook/fire-alert` in `.env` and recreate `api`.
4. Note: `n8n: accepted` confirms webhook receipt; inspect n8n **Executions** to verify downstream node completion.

**Direct SMTP Fallback**
- Set `SMTP_HOST`, `SMTP_PORT`, `SMTP_USERNAME`, `SMTP_PASSWORD`, `SMTP_FROM`, and `ALERT_EMAIL_TO` in `.env` and recreate `api`.

</details>

<details>
<summary><strong>Security, API Access Token & Media Retention</strong></summary>

**API Bearer Token (`API_ACCESS_TOKEN`)**
When non-empty in `.env`, all `/api/v1/*` routes require `Authorization: Bearer <token>` (while `/health`, `/`, and `/docs` stay reachable for local readiness checks). Generate a token locally:

```powershell
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

Enter the token in the dashboard prompt for in-memory session auth only (never stored in browser `localStorage`).

**Media Retention Cleanup (`scripts/purge_media.py`)**
The prototype does not automatically delete uploaded footage or evidence images. Run a dry run first, inspect the listed files, then pass `--apply` to delete files only (database records remain intact):

```powershell
# Dry run
docker compose exec -T api python scripts/purge_media.py --older-than-days 30

# Apply deletion
docker compose exec -T api python scripts/purge_media.py --older-than-days 30 --apply
```

</details>

<details>
<summary><strong>Key Environment Variables (<code>.env.example</code>)</strong></summary>

| Variable | Default | Description |
| :--- | :--- | :--- |
| `MODEL_PATH_IN_CONTAINER` | `/app/models/fire_smoke_best.onnx` | YOLO checkpoint path inside Docker |
| `CONFIDENCE_THRESHOLD` | `0.35` | Base detection threshold (override with `FIRE_CONFIDENCE_THRESHOLD` / `SMOKE_CONFIDENCE_THRESHOLD`) |
| `NMS_IOU_THRESHOLD` | `0.45` | Class-aware NMS IoU merge threshold |
| `MIN_BOX_AREA_RATIO` | `0.0004` | Minimum bounding box area fraction to suppress speckle noise |
| `MIN_SPATIAL_IOU` | `0.10` | Minimum cross-frame IoU for spatio-temporal cluster confirmation |
| `ENHANCE_LOW_LIGHT` | `true` | Adaptive LAB-luminance CLAHE on dark/hazy frames |
| `TILING_ENABLED` | `false` | Optional 2×2 overlapping tiled inference for small/distant targets |
| `MOTION_FILTER_ENABLED` | `false` | Optional `cv2.absdiff` flicker/motion filter for static cameras |
| `SAMPLE_INTERVAL_SECONDS` | `0.5` | Video frame sampling interval (seconds) |
| `CONFIRMATION_WINDOW` / `MIN_POSITIVE_FRAMES` | `5` / `3` | Sliding window size and minimum distinct overlapping positive frames |
| `INCIDENT_COOLDOWN_SECONDS` | `120` | Per-camera anti-spam incident aggregation window |
| `MQTT_ENABLED` / `MQTT_HOST` / `MQTT_TOPIC` | `true` / `mosquitto` / `fire/alerts/+` | MQTT broker settings (`MQTT_USERNAME` / `MQTT_PASSWORD` optional) |
| `GENAI_ENABLED` / `OLLAMA_MODEL` | `false` / `qwen2.5:3b` | Toggle async LangChain + Ollama reports and RAG assistant |

</details>

---

## Benchmarks & Evaluation

### Vision Benchmark — FIRESENSE (49 Public Video Clips)

Evaluated clip-by-clip using `models/fire_smoke_best.onnx` (`CONFIDENCE_THRESHOLD=0.35`, `SAMPLE_INTERVAL_SECONDS=0.5`, `3/5` frame confirmation) on the open Zenodo FIRESENSE video subsets (`data/eval/firesense/`, gitignored):

| Subset | Target Class | TP | FP | FN | TN | Precision | Recall | F1 | Specificity |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Smoke** (22 clips: 13+, 9−) | `smoke` | 13 | 0 | 0 | 9 | **100.0%** | **100.0%** | **100.0%** | **100.0%** |
| **Fire** (27 clips: 11+, 16−) | `fire` | 11 | 1 | 0 | 15 | **91.7%** | **100.0%** | **95.7%** | **93.8%** |

**Spatio-Temporal Ablation:** Enabling **`MIN_SPATIAL_IOU=0.10`** + **`ENHANCE_LOW_LIGHT=true`** eliminated the single Fire false positive (`negsVideo1.858.avi`, a fast-moving non-fire object with `mean_iou=0.011`) while preserving **`100.0%` recall** and **`1.20–1.25s`** mean time-to-first-confirmation across the lowest-IoU positive fire and smoke clips (`posVideo1.868.avi`, `posVideo10.869.avi`, `testpos03.819.avi`, `testpos06.822.avi`).

> *Note: FIRESENSE labels fire and smoke subsets separately (without cross-class annotations); 3 clips per subset also triggered the complementary class. Clip-level metrics on a small public benchmark do not replace bounding-box mAP or site-specific camera evaluation.*

### NLP / GenAI & Resilience Benchmarks

Measured live against local Ollama (`qwen2.5:3b` on CPU) over the 5 bilingual EN/FR SOP documents in `docs/safety/` (`scripts/evaluate_nlp.py` & `scripts/verify_resilience.py`):

| Dimension | Metric | Measured Result |
| :--- | :--- | :--- |
| **BM25 RAG Retrieval** (8 EN/FR queries) | Recall@1 / Recall@3 / MRR | **`100%`** / **`100%`** / **`1.000`** |
| **Incident Reports** (3 scenarios) | First-try Pydantic JSON / Faithfulness | **`100%`** / **`100%`** (mean `70.0s` CPU) |
| **RAG Operator Assistant** (4 scenarios) | JSON Compliance / Groundedness | **`100%`** / **`100%`** (`0.04s` DB count, `37–47s` LLM) |
| **Unanswerable Query** (room temperature) | `insufficient_data` Guardrail | **`true`** (cites `prototype-safety.md`, 0 hallucination) |
| **System Resilience** (isolated DB) | Alert Dispatch / Ollama-Offline Fallback | **`16.2 ms`** dispatch; full persistence & alert delivery |

### Running Evaluation, Training & Verification Suites

```powershell
# Full automated verification (mirrors .github/workflows/ci.yml)
python -m pytest
ruff check .
ruff format --check .
python scripts\verify_resilience.py
python scripts\evaluate_nlp.py --retrieval-only
docker compose config

# Live Ollama NLP benchmark inside Docker
docker compose exec -T api python scripts/evaluate_nlp.py

# Clip-level labeled video evaluation with CLI A/B overrides
python scripts\evaluate_videos.py path\to\labels.csv --fire-conf 0.35 --smoke-conf 0.35 --min-iou 0.10 --enhance-low-light

# Audit & safely extract an authorized FASDD archive (blocks Zip-Slip & checks splits/labels)
python scripts\verify_fasdd.py C:\datasets\FASDD_CV.zip --extract-to C:\datasets\FASDD_CV

# Fine-tune YOLO and optionally export to ONNX for CPU deployment
python -m app.training.train --data C:\datasets\fire-smoke\data.yaml --model yolo11m.pt --epochs 60 --imgsz 640 --batch 8 --device 0 --export-onnx
```

---

## API Reference

| Group | Method & Endpoint | Description |
| :--- | :--- | :--- |
| **System & UI** | `GET /` · `GET /health` | Operations dashboard (`Cache-Control: no-cache`) & service/model readiness |
| **Video Analysis** | `POST /api/v1/analyses` · `GET /api/v1/analyses` | Upload video for async detection (presets/thresholds/tiling/motion) or list recent analyses |
| | `GET /api/v1/analyses/{id}` | Full analysis status, metadata, detection timeline, and linked incidents |
| | `GET /api/v1/analyses/{id}/video` · `/frame` · `/annotated-video` | Stream uploaded clip, extract annotated JPEG at `?t=<sec>`, or export annotated `.mp4` |
| **Live & Streams** | `POST /api/v1/live/frame` · `POST /api/v1/live/reset` | Analyze live webcam frame (with optional normalized `roi`) or reset temporal state |
| | `GET / POST /api/v1/streams` · `DELETE /api/v1/streams/{id}` | List, launch (up to 4), or stop background `rtsp://` / `http://` stream workers |
| | `GET /api/v1/streams/{id}/snapshot` | Retrieve latest annotated JPEG snapshot from a running stream |
| **Incidents & SSE** | `GET /api/v1/incidents` · `GET /api/v1/incidents/export` | Filter/search (`?label=`, `?review_status=`, `?q=`) or export CSV / JSON |
| | `PATCH /api/v1/incidents/{id}/review` · `DELETE /api/v1/incidents/{id}` | Update triage (`open` / `confirmed` / `false_alarm`) + note, or delete incident & media |
| | `GET /api/v1/incidents/{id}/evidence` · `POST /api/v1/incidents/{event_id}/evidence` | Fetch evidence JPEG or upload internal authenticated evidence (`INTERNAL_API_TOKEN`) |
| | `GET /api/v1/incidents/{id}/notifications` · `POST .../notifications/retry` | Inspect delivery audit trail or queue retries for failed channels |
| | `GET /api/v1/events/stream` | Real-time Server-Sent Events (`text/event-stream`) feed |
| **Analytics & GenAI** | `GET /api/v1/analytics/summary` | 14-day daily counts, triage stats, false-alarm rate, confidence buckets, top sources |
| | `GET /api/v1/incidents/{id}/report` · `POST .../report/retry` | Retrieve or regenerate (`{"language": "en"|"fr"}`) Ollama incident report |
| | `GET / POST /api/v1/reports/periodic` · `GET .../periodic/{id}` | Queue or retrieve bilingual periodic surveillance reports (up to 31 days) |
| | `POST /api/v1/assistant/ask` | Multi-turn grounded Q&A (`question`, `history`) returning answer + verbatim `citations` |

<details>
<summary><strong>Versioned Event Contract (<code>contracts/incident-event.v1.schema.json</code>)</strong></summary>

Validated automatically by `tests/test_contracts.py` on every CI run. Published over MQTT QoS 1 (`retain=False`) to `fire/alerts/{camera_id}`:

```json
{
  "schema_version": "1.0",
  "event_id": "evt_2026_fire_0001",
  "analysis_id": null,
  "camera_id": "cam_warehouse_01",
  "occurred_at": "2026-12-29T12:00:00Z",
  "timestamp_seconds": 12.5,
  "frame_index": 300,
  "model": { "name": "fire_smoke_best", "version": "1.0" },
  "decision": { "status": "confirmed", "positive_frames": 3, "window_frames": 5 },
  "detections": [
    { "label": "fire", "confidence": 0.91, "bbox": [42, 180, 128, 260] },
    { "label": "smoke", "confidence": 0.78, "bbox": [24, 90, 165, 220] }
  ],
  "evidence_group_id": "evt_2026_fire_0001"
}
```

</details>

---

## Repository Structure

```text
fire-smoke-detection/
├── app/
│   ├── main.py                # FastAPI endpoints, SSE stream, auth, dashboard serving
│   ├── config.py              # Pydantic Settings & environment validation
│   ├── contracts.py           # Versioned v1.0 MQTT/API event schema (ConfirmedIncidentEvent)
│   ├── detection.py           # YOLO11m ONNX detector, LAB CLAHE, 2×2 tiling, NMS, annotation
│   ├── temporal.py            # Spatio-temporal IoU TemporalConfirmer & MotionVerifier
│   ├── processor.py           # OpenCV video sampling, timeline generation, evidence & publish
│   ├── live.py                # Live webcam frame analysis, Watch Zone ROI, session cooldown
│   ├── streams.py             # Background RTSP/HTTP camera workers & credential redaction
│   ├── messaging.py           # MQTT QoS 1 runtime, HTTP evidence uploader, async orchestrator
│   ├── notifications.py       # Telegram photo/text & SMTP notifiers with retry classification
│   ├── repository.py          # SQLAlchemy ORM (PostgreSQL / SQLite), idempotency, analytics
│   ├── nlp.py                 # LangChain + Ollama bilingual reports & multi-turn BM25 RAG
│   ├── events.py              # In-process SSE EventBroker
│   ├── evaluation.py          # Clip-level binary metrics & labeled-video evaluator
│   ├── training/train.py      # YOLO fine-tuning & ONNX export CLI
│   └── static/index.html      # Minimal 4-tab Operations Dashboard (light/dark, zero build step)
├── contracts/                 # Canonical v1.0 JSON Schema & validated sample payloads
├── docs/safety/               # 5 bilingual EN/FR SOP & triage documents indexed by BM25 RAG
├── mosquitto/                 # Eclipse Mosquitto 2 broker config
├── n8n/                       # Importable n8n fire-alert workflow JSON
├── scripts/                   # verify_fasdd.py, evaluate_videos.py, evaluate_nlp.py,
│                              # verify_resilience.py, purge_media.py
├── tests/                     # 66 automated pytest tests (vision, temporal, contracts, API, NLP)
├── docker-compose.yml         # 5-service stack: api, postgres, mosquitto, n8n, ollama
├── Dockerfile                 # Layer-cached CPU PyTorch + ONNX Runtime Python 3.12 image
└── .github/workflows/ci.yml   # Automated pytest, contract sync, and ruff CI pipeline
```

---

## Team & Contributions

Organized around two specialized engineering poles joined by a shared versioned contract ([`contracts/incident-event.v1.schema.json`](contracts/incident-event.v1.schema.json)):

| Pole | Owner | Core Scope |
| :--- | :--- | :--- |
| **Computer Vision** | **Aymen** | Dataset audit & anti-leakage (`verify_fasdd.py`), YOLO11m ONNX detection (`detection.py`, `train.py`), adaptive LAB CLAHE, 2×2 tiling & NMS, spatio-temporal IoU confirmation & static-object motion filtering (`temporal.py`), video/live/RTSP processing (`processor.py`, `live.py`, `streams.py`), visual evidence & MQTT/HTTP publication, clip-level Vision evaluation (`evaluation.py`) |
| **Backend, IoT & GenAI** | **Ayoub** | Docker Compose stack, Mosquitto MQTT broker & consumer (`messaging.py`), FastAPI REST & SSE layer (`main.py`, `events.py`), PostgreSQL schema with idempotency & cooldown (`repository.py`), Telegram/n8n/SMTP notifications (`notifications.py`), LangChain + Ollama bilingual structured reports & multi-turn BM25 RAG assistant (`nlp.py`), resilience & NLP benchmarks |
| **Shared** | **Aymen & Ayoub** | Versioned JSON event contract (`contracts/`), Operations Dashboard (`app/static/index.html`), end-to-end integration, CI & verification (`tests/`) |

---

## Model Provenance & Known Limitations

### Model Provenance & Attribution
Model binaries are intentionally excluded from Git. The local stack uses `models/fire_smoke_best.onnx`, converted locally from [FireViewer's pinned YOLO11m checkpoint](https://huggingface.co/fireviewer/yolo11m-fire-smoke-histrical-first/tree/96c02e0404ff47db85b0aca2b66046d3564bb8b9):
- **Revision:** `96c02e0404ff47db85b0aca2b66046d3564bb8b9`
- **SHA-256:** `a820dd96a3088e8666da88219f11fabf8468d601fb558f1cedce49dfcfac822f`
- **Author-reported research metrics (filtered FASDD_CV V9):** mAP50-95 `46.79%`, box recall `69.15%`, detections on `5.98%` of negative images at the author's threshold.
- **License:** Upstream repository declares **AGPL-3.0**. Retain attribution and review model/dependency licenses before redistribution.

*(An alternate pretrained CCTV ONNX baseline is also loadable, but its model card reports `51.7%` smoke recall and should not be treated as an adequate safety detector.)*

### Known Limitations & Security Posture
- **Dataset & checkpoint setup:** No dataset archive or trained weights are committed; verify dataset licenses, class order, and split independence before fine-tuning.
- **Visual edge cases:** Dense steam, fog, lens glare, and bright warm reflections remain challenging for RGB-only detectors; calibrate thresholds and Watch Zone ROIs on target camera footage.
- **Local-first networking:** Default Docker Compose uses loopback-bound ports and anonymous internal MQTT. Before any multi-host deployment, enable Mosquitto authentication (`allow_anonymous false` + `password_file`), set `API_ACCESS_TOKEN`, enforce TLS/HTTPS, and complete a full security review.
- **CPU latency trade-offs:** 2×2 tiling increases CPU inference time, and local Ollama (`qwen2.5:3b`) report latency depends on host CPU/RAM—by design, LLM latency never delays alert dispatch.
- **Media privacy:** Uploaded clips and annotated evidence may capture people or private spaces; enforce consent and apply `scripts/purge_media.py` on your chosen retention schedule.
