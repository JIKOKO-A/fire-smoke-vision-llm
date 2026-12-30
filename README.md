# Early Fire and Smoke Detection

An educational prototype for video-based fire/smoke detection, temporal confirmation, evidence
capture, incident storage, urgent notifications, and NLP/GenAI incident reporting and Q&A.

> **Safety notice:** This is not a certified fire detection or alarm system. Keep approved alarms
> and emergency procedures in place; do not use this prototype as the sole basis for safety
> decisions.

## Architecture

```text
Video upload
  -> OpenCV frame sampling -> YOLO fire/smoke detections
  -> per-class multi-frame confirmation + cooldown
  -> annotated evidence upload over HTTP
  -> confirmed JSON event over MQTT (QoS 1)
  -> FastAPI event consumer -> PostgreSQL (idempotent incident records)
  -> Telegram, n8n, and/or SMTP notifications

Persisted incident -> asynchronous Qwen/Llama report through LangChain
                 -> read-only incident lookup + safety-document RAG assistant
```

The notification path is deterministic and does not wait for the LLM. If Ollama, RAG, or n8n is
unavailable, the incident remains persisted; notification/report errors are recorded separately.
The MQTT event uses a versioned Pydantic schema, and image evidence is sent separately over HTTP.
Repeated camera events within the configurable cooldown update the existing incident rather than
creating an alert for every message.

## Components included

- **Vision:** OpenCV video reader, Ultralytics YOLO adapter with per-class (`fire`/`smoke`)
  confidence thresholds, configurable NMS IoU and minimum box-area speckle filtering, adaptive
  LAB-luminance low-light/hazy contrast enhancement (CLAHE), optional 2×2 overlapping tiled
  inference for small/distant flames and early smoke, spatio-temporal IoU track confirmation
  (rejecting scattered/fast-moving false positives while aligning evidence boxes to the confirmed
  frame), optional static-object flicker/motion verification, color-coded annotated evidence,
  per-timestamp video detection timelines, on-demand frame scrubbing, downloadable annotated `.mp4`
  export, HD (`928px`) live webcam frame detection with Watch Zone (ROI) and quality presets, and
  background IP/RTSP stream monitors.
- **Backend:** FastAPI endpoints, PostgreSQL through SQLAlchemy, versioned MQTT event contract,
  event-ID idempotency, real-time Server-Sent Events (`GET /api/v1/events/stream`), evidence
  upload/retrieval, incident triage (`open`/`confirmed`/`false_alarm`), safe incident deletion,
  filtering/search, CSV/JSON export, analytics summary, and notification logs.
- **Notifications:** optional Telegram Bot API (sends annotated evidence photos via `sendPhoto`
  with text fallback via `sendMessage`), n8n webhook, and SMTP channels. Each configured channel is
  attempted independently, transient network/server failures receive up to two automatic retries,
  and delivery status is recorded. An importable n8n example workflow is in
  `n8n/fire-alert-workflow.json`.
- **Review and evaluation:** a local multi-tab dashboard at `/` with Dark/Light theme toggle,
  real-time SSE updates and live toast notifications (Video Review & Incidents with visual
  timeline, spatial detection heatmap overlay, confidence-over-time curve, frame scrubber, MP4
  export, printable incident dossier, incident deletion, and triage; Live Camera & IP/RTSP Streams;
  Analytics & Bilingual EN/FR Ollama Periodic Reports; Multi-Turn Safety Assistant with expandable
  SOP citations), API-level delivery status/retry, and a clip-level labeled-video evaluation CLI.
  Evaluation results are not detector certification.
- **NLP/GenAI:** optional LangChain + Ollama (Qwen/Llama) bilingual (`en`/`fr`) structured reports
  with schema-enforced JSON outputs, startup recovery + EN/FR regeneration for incident reports,
  bilingual periodic surveillance summaries, and a constrained multi-turn BM25 RAG safety-document
  assistant returning verbatim cited SOP excerpts. The assistant retrieves incident records using
  fixed filters and retrieves relevant local safety-document passages before asking the LLM to
  answer. It does not generate arbitrary SQL.
- **Training:** the existing YOLO fine-tuning CLI remains available for an authorized YOLO-format
  dataset. The dataset, class order, and license must be verified before training.

## Run the full local stack with Docker Compose

Docker Desktop with Compose is required. From PowerShell in this project folder:

```powershell
Copy-Item .env.example .env
```

Edit `.env`: replace `POSTGRES_PASSWORD`, `INTERNAL_API_TOKEN`, and `N8N_ENCRYPTION_KEY` with
local values. Use an alphanumeric database password in the sample URL. Keep `.env` private and
never commit secrets. `API_ACCESS_TOKEN` is optional for loopback-only local demos; configure it
with a long random value before allowing other machines to access the API. Then start the services:

```powershell
docker compose up --build -d
docker compose ps
```

The dashboard is at `http://localhost:8000/`, API docs at `http://localhost:8000/docs`, and n8n at
`http://localhost:5678`. Ports are bound to localhost for a local demonstration. The model directory is mounted read-only at
`models/`; the app reports `model_ready=false` until a compatible fire/smoke checkpoint is placed
there. The API container uses CPU-only PyTorch because Compose does not configure GPU access. The
full stack can start without the checkpoint, but video analysis requests will return 503 until it
is present.

### Configure n8n email alerts

1. Open n8n and complete its initial local user setup.
2. Import `n8n/fire-alert-workflow.json` through the n8n workflow UI.
3. Edit the email node: set the destination, select an SMTP credential, and review the message.
4. Activate the workflow. Set `N8N_WEBHOOK_URL=http://n8n:5678/webhook/fire-alert` in `.env`, then
   recreate the API service:

   ```powershell
   docker compose up -d --force-recreate api
   ```

If n8n is not configured, set the SMTP environment variables in `.env` to use the app's direct
email fallback. Test only with an address you control. The default local ports are not intended
for exposure to the public internet.

### Configure Telegram alerts (SMTP alternative)

Telegram delivery is sent directly by the API and does not require the n8n workflow or SMTP. When
an annotated evidence JPEG is available, the API uses `sendPhoto` to attach the marked-up frame
directly in Telegram (falling back to `sendMessage` if no image is stored):

1. In Telegram, create a bot with `@BotFather` and keep its token private.
2. Start a chat with your bot (`/start` or any message), then read `chat.id` from
   `https://api.telegram.org/bot<YOUR_BOT_TOKEN>/getUpdates` (or via a temporary n8n Telegram Trigger).
3. Set `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` in the local `.env`. Never put either value in
   the workflow JSON, Git, screenshots, or chat messages.
4. If you want Telegram to be the only destination, clear `N8N_WEBHOOK_URL` and leave SMTP
   settings blank. If multiple destinations are configured, each will be attempted independently;
   one failing channel does not prevent attempts to the others.
5. Rebuild and recreate the API container with
   `docker compose up -d --build --force-recreate api`, then check
   `/health` and `GET /api/v1/incidents` after a controlled clip creates a confirmed incident.

The bot cannot initiate a private conversation until you start it. A Telegram token is a secret;
rotate it with BotFather if it is exposed.

An `n8n: accepted` status means only that the webhook returned success; because the example
workflow responds when it receives the request, inspect n8n **Executions** to confirm the email
node actually completed.

### Choose and apply a media-retention period

Uploaded clips and evidence may include sensitive content. Choose a retention period that fits
your use case and get any needed consent before collecting footage. The app does not automatically
delete media. The cleanup command only considers files under the configured upload/evidence
directories and is a dry run unless `--apply` is passed:

```powershell
docker compose exec -T api python scripts/purge_media.py --older-than-days 30
```

Review the listed paths. If they are the files you intend to remove, run the same command with
`--apply`. This deletes the media files only; incident records and notification logs remain in the
database, and purged evidence links will no longer return an image. The command does not delete
database volumes or model files.

### Review incidents, live cameras, analytics, and retries

Open `http://localhost:8000/` for the local dashboard with a **Dark/Light Mode** toggle, live
Server-Sent Events toast notifications, and four tabs:

- **Video Review & Incidents:** upload and analyze `.mp4`/`.avi`/`.mov`/`.mkv` videos with
  detection quality presets (*Balanced*, *High Sensitivity*, *Strict CCTV*), independent
  fire/smoke thresholds, auto low-light boost, optional 2×2 small-fire tiling, and motion
  filtering; inspect mini-timelines, search/filter by class or triage status, export CSV/JSON,
  retry failed alerts, and open the **Visual Inspector** modal (interactive timeline bar,
  toggleable **spatial fire/smoke heatmap overlay**, clickable confidence-over-time curve,
  annotated frame scrubber, downloadable annotated `.mp4`, **Print Dossier**, safe **Delete
  Incident**, operator triage/notes, and bilingual **EN/FR** Ollama incident reports with
  **Regenerate** support).
- **Live Camera & Streams:** monitor a browser webcam (captured up to `928px` to match the YOLO11m
  input) with real-time bounding boxes, spatio-temporal confirmation meter, quality presets,
  separate fire/smoke confidence sliders, low-light/tiling/static-motion toggles, draggable **Watch
  Zone (ROI)**, optional local audio chime, and Telegram photo alerts; also add up to 4 background
  `rtsp://`/`http://` IP camera streams with live annotated snapshots and credential redaction.
- **Analytics & Reports:** view 14-day daily incident trends, confidence distribution, false-alarm
  rate, top camera/video sources, and generate/download bilingual (**English / Français**) Ollama
  periodic surveillance reports.
- **Safety Assistant (RAG Chat):** multi-turn conversational Q&A in English or French over stored
  incidents and `docs/safety/*.md`, with expandable verbatim SOP citation excerpts.

`GET /api/v1/incidents/{incident_id}/notifications` returns the delivery history. If an API access
token is configured, enter it in the dashboard for the current page session or send it as a bearer
token. Do not store it in browser local storage.

### Enable local GenAI reports and assistant

The Ollama service is included but does not download a model automatically. Pull the configured
model (the 3B Qwen model can require several gigabytes of memory):

```powershell
docker compose exec ollama ollama pull qwen2.5:3b
```

Set `GENAI_ENABLED=true` in `.env` and recreate the API:

```powershell
docker compose up -d --force-recreate api
```

Confirmed events will then request report generation asynchronously. Retrieve report state with
`GET /api/v1/incidents/{incident_id}/report`. Ask questions using
`POST /api/v1/assistant/ask`. Create a date-range monitoring summary with
`POST /api/v1/reports/periodic`, then retrieve it with `GET /api/v1/reports/periodic/{report_id}`.
The assistant uses stored incidents and documents in `docs/safety/`; it must report when data is
insufficient and cannot decide whether an incident is real.

## Run the API directly on Windows

Python 3.12 is recommended. In PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
# If you need CUDA, first select/install the compatible PyTorch build from pytorch.org.
python -m pip install -e ".[dev,genai]"
Copy-Item .env.example .env
```

For local video detection without Docker, place a checkpoint at `models/fire_smoke_best.pt` (or
set `MODEL_PATH`). Keep `MQTT_ENABLED=false` for local SQLite operation; set `GENAI_ENABLED=true`
only after Ollama is running and the selected model has been pulled. For CUDA inference/training,
install a PyTorch build compatible with the installed NVIDIA driver using the official PyTorch
selector, then verify `torch.cuda.is_available()`.

Run the API:

```powershell
uvicorn app.main:app --reload
```

Upload recorded video through `POST /api/v1/analyses`, poll
`GET /api/v1/analyses/{analysis_id}`, list incidents with `GET /api/v1/incidents`, and view
evidence at `GET /api/v1/incidents/{incident_id}/evidence`.

## Model and dataset

The app requires a YOLO model with fire and/or smoke classes; a generic COCO model alone does not
include those classes. Compose reads `MODEL_PATH_IN_CONTAINER` from `.env` (default
`/app/models/fire_smoke_best.pt`); the checked-in `.env.example` selects
`/app/models/fire_smoke_best.onnx`. The current local stack uses that ONNX file, converted from the
pinned YOLO11m checkpoint below; model binaries are intentionally not committed.

The pretrained YOLO11m checkpoint evaluated on a filtered FASDD_CV V9 test subset is documented at
[FireViewer's pinned model card](https://huggingface.co/fireviewer/yolo11m-fire-smoke-histrical-first/tree/96c02e0404ff47db85b0aca2b66046d3564bb8b9):
reported mAP50-95 46.79%, box recall 69.15%, and detections on 5.98% of negative images at its
reported threshold. Its source checkpoint is pinned to revision
`96c02e0404ff47db85b0aca2b66046d3564bb8b9` (SHA-256
`a820dd96a3088e8666da88219f11fabf8468d601fb558f1cedce49dfcfac822f`) and was converted locally
to ONNX for inference. These are author-reported research results, not independently verified
performance on our camera footage; the repository declares AGPL-3.0. Use only for offline research,
not emergency decisions, and retain the model's license/attribution.

The app also supports another pretrained CCTV ONNX baseline, but its model card reports smoke
recall of only 51.7%; it should not be treated as an adequate fire-safety detector. Before using
any checkpoint, check its provenance and license, then evaluate on separate whole video clips.
The installed model has passed an ONNX load and CPU inference smoke test, but no real video clips
are present in this workspace, so camera-level accuracy has not been evaluated.

Fine-tune only after checking dataset access, license, annotation IDs, and split quality:

```powershell
python -m app.training.train --data C:\datasets\fire-smoke\data.yaml --model yolo11n.pt --epochs 50 --imgsz 512 --batch 2 --device 0
```

Verify a ZIP archive and extract it to a new, empty destination:

```powershell
python scripts\verify_fasdd.py C:\datasets\FASDD_CV.zip --extract-to C:\datasets\FASDD_CV
```

The verifier checks archive integrity and safe extraction, image/label pairing, YOLO annotations,
class IDs, and configured splits. Review the output and resolve any reported issues before creating
or using `data.yaml` for training. FASDD is an image dataset, so reserve separate whole video clips
for temporal testing. Do not treat dataset or model-card metrics as proof of performance on your
camera footage. Review the model and dependency licenses before redistribution.

## API endpoints

| Endpoint | Purpose |
| --- | --- |
| `GET /health` | Service and model readiness |
| `GET /` | Local visual dashboard (video review, live cam/streams, analytics, assistant) |
| `POST /api/v1/analyses` | Upload a recorded video for asynchronous analysis |
| `GET /api/v1/analyses` | List recent video analyses with timeline summaries |
| `GET /api/v1/analyses/{analysis_id}` | Analysis status, timeline points, metadata, and incidents |
| `GET /api/v1/analyses/{analysis_id}/video` | Stream the uploaded video file (for browser-playable formats) |
| `GET /api/v1/analyses/{analysis_id}/frame` | Extract a JPEG frame at `?t=<seconds>` with optional boxes |
| `GET /api/v1/analyses/{analysis_id}/annotated-video` | Render and download an annotated `.mp4` with boxes and HUD |
| `GET /api/v1/incidents` | Incident history (supports `?label=`, `?review_status=`, `?q=`) |
| `GET /api/v1/incidents/export` | Export filtered incidents as CSV or JSON (`?format=csv\|json`) |
| `PATCH /api/v1/incidents/{incident_id}/review` | Update operator triage (`open`/`confirmed`/`false_alarm`) and note |
| `DELETE /api/v1/incidents/{incident_id}` | Delete an incident, its logs/reports, and stored evidence JPEG |
| `GET /api/v1/events/stream` | Real-time Server-Sent Events (`text/event-stream`) feed for live updates |
| `GET /api/v1/incidents/{incident_id}/notifications` | Notification delivery history |
| `POST /api/v1/incidents/{incident_id}/notifications/retry` | Queue retry for failed delivery channel(s) |
| `POST /api/v1/incidents/{event_id}/evidence` | Internal authenticated JPEG evidence upload |
| `GET /api/v1/incidents/{incident_id}/evidence` | Retrieve annotated evidence JPEG |
| `GET /api/v1/incidents/{incident_id}/report` | Retrieve generated Ollama report/status |
| `POST /api/v1/incidents/{incident_id}/report/retry` | Queue EN/FR regeneration of an Ollama incident report (`{"language": "en"\|"fr"}`) |
| `GET /api/v1/analytics/summary` | Aggregate incident counts, triage stats, confidence buckets, daily trends |
| `POST /api/v1/live/frame` | Analyze a live camera JPEG frame with optional `confidence_threshold` and `roi` |
| `POST /api/v1/live/reset` | Reset live temporal confirmation state for a `camera_id` |
| `GET / POST /api/v1/streams` | List or start background `rtsp://`/`http://` camera stream monitors |
| `DELETE /api/v1/streams/{stream_id}` | Stop and remove a background camera stream |
| `GET /api/v1/streams/{stream_id}/snapshot` | Retrieve the latest annotated JPEG snapshot from a stream |
| `POST /api/v1/assistant/ask` | Multi-turn grounded Q&A (`question`, `history`) returning answer + verbatim `citations` |
| `GET / POST /api/v1/reports/periodic` | List or queue EN/FR periodic Ollama surveillance reports (up to 31 days) |
| `GET /api/v1/reports/periodic/{report_id}` | Retrieve periodic report status and content |

### Optional API access token

When `API_ACCESS_TOKEN` is non-empty, all `/api/v1/` endpoints require
`Authorization: Bearer <token>`. The internal JPEG evidence-upload endpoint continues to use
`INTERNAL_API_TOKEN`. `/health`, the dashboard HTML, and API docs remain available for local
readiness checks. Generate a token locally, for example:

```powershell
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

Put the generated value only in the ignored `.env`, then recreate the API. The Compose ports bind
to loopback by default; do not expose this prototype publicly without HTTPS, broker authentication,
network controls, and a deployment security review.

## Evaluate labeled video clips

Create a CSV with one row per independent video clip and binary `fire`/`smoke` labels (1 means
that class is visibly present; 0 means absent). Resolve labels before looking at predictions and
keep clips from the same source/session in only one split. Example:

```csv
video_path,fire,smoke
positive/fire_clip_01.mp4,1,0
positive/smoke_clip_02.mp4,0,1
negative/empty_scene_01.mp4,0,0
```

Paths may be absolute or relative to the CSV file. Evaluate with the same model and environment
used by the app:

```powershell
python scripts\evaluate_videos.py C:\datasets\fire-smoke\test-labels.csv
```

The command reports per-class clip-level confusion counts, precision, recall, F1, specificity,
mean time-to-first-confirmation (seconds), and per-clip false-positive / false-negative lists. It
also supports CLI overrides (`--model`, `--fire-conf`, `--smoke-conf`, `--min-iou`, `--tiling`,
`--enhance-low-light`, `--motion-filter`) for A/B testing detection settings without editing `.env`.
It does not calculate bounding-box mAP and cannot replace a larger, independent evaluation. Keep
the report with the dataset/split description; do not tune thresholds using the final held-out test
clips.

### Benchmark check on FIRESENSE (49 public clips)

Using `models/fire_smoke_best.onnx` with default thresholds (`CONFIDENCE_THRESHOLD=0.35`,
`SAMPLE_INTERVAL_SECONDS=0.5`, `3/5` frame confirmation) on the open Zenodo FIRESENSE video
subsets (downloaded locally to gitignored `data/eval/firesense/`):

| Subset | Target Class | TP | FP | FN | TN | Precision | Recall | F1 | Specificity |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Smoke (22 clips: 13+, 9−) | `smoke` | 13 | 0 | 0 | 9 | 100.0% | 100.0% | 100.0% | 100.0% |
| Fire (27 clips: 11+, 16−) | `fire` | 11 | 1 | 0 | 15 | 91.7% | 100.0% | 95.7% | 93.8% |

Adding **spatio-temporal IoU track confirmation** (`MIN_SPATIAL_IOU=0.10`) plus adaptive low-light
enhancement (`ENHANCE_LOW_LIGHT=true`) eliminated the single false positive (`negsVideo1.858.avi`,
a fast-moving non-fire object crossing the frame with `mean_iou=0.011`) while preserving `100.0%`
recall (`1.20–1.25s` mean time-to-first-confirmation) on the lowest-IoU positive fire and smoke
clips (`posVideo1.868.avi`, `posVideo10.869.avi`, `testpos03.819.avi`, `testpos06.822.avi`).

Because FIRESENSE annotates fire and smoke subsets separately (without cross-class labels), 3 clips
in each subset also triggered the other class. These results are clip-level checks on a small
public benchmark—not bounding-box mAP and not a substitute for evaluating on target camera footage.

## Evaluate NLP / GenAI and system resilience

### NLP / RAG benchmark (`scripts/evaluate_nlp.py`)

Run the deterministic BM25 RAG retrieval check offline, or run the full live benchmark against
Ollama (`qwen2.5:3b`) inside Docker:

```powershell
python scripts\evaluate_nlp.py --retrieval-only
docker compose exec -T api python scripts/evaluate_nlp.py
```

Measured live against local Ollama (`qwen2.5:3b`, CPU) across the 5 bilingual EN/FR safety
documents in `docs/safety/`:

| Dimension | Metric | Measured Result |
| --- | --- | --- |
| **BM25 RAG Retrieval** (8 EN/FR queries) | Recall@1 / Recall@3 / MRR | `100%` / `100%` / `1.000` |
| **Incident Reports** (3 scenarios) | First-try Pydantic JSON compliance / Faithfulness | `100%` / `100%` (mean `70.0s` CPU) |
| **RAG Operator Assistant** (4 scenarios) | JSON compliance / Groundedness | `100%` / `100%` (`0.04s` DB count, `37–47s` LLM) |
| **Unanswerable Query** (room temperature) | `insufficient_data` detection | `true` (cited `prototype-safety.md`, no hallucination) |

### System resilience check (`scripts/verify_resilience.py`)

Verifies temporal confirmation filtering, MQTT `event_id` idempotency, per-camera cooldown
anti-spam, urgent notification dispatch latency (`< 2s`), and Ollama-offline fallback in an
isolated temporary database:

```powershell
python scripts\verify_resilience.py
```

Measured inside Docker: all checks passed with **16.2 ms** urgent alert dispatch latency and full
incident persistence + Telegram dispatch even when Ollama is offline.

### Versioned event contract (`contracts/`)

Canonical JSON Schema (`contracts/incident-event.v1.schema.json`) and validated v1.0 sample
payloads (`contracts/sample-fire-event.json`, `contracts/sample-smoke-event.json`) are checked
automatically by `tests/test_contracts.py` on every test run and in GitHub Actions CI
(`.github/workflows/ci.yml`).

## Verification

```powershell
python -m pytest
ruff check .
ruff format --check .
python scripts\verify_resilience.py
python scripts\evaluate_nlp.py --retrieval-only
docker compose config
```

Tests (`66` passing) cover spatio-temporal IoU tracking, static-object motion verification,
per-class thresholds, low-light CLAHE enhancement, 2×2 tiled inference and NMS, versioned
contracts, event idempotency and cooldown, real-time SSE event broadcasting, incident deletion,
optional MQTT credentials, notification photo/text logging and retry, dashboard/API behavior, video
timeline/frame/MP4 export, live camera ROI/threshold/streams, dataset verification, BM25
safety-document retrieval, multi-turn RAG citations, and bilingual EN/FR Ollama schema grounding.

## Known setup requirements and limitations

- No trained checkpoint or authorized dataset archive is included. Dataset permission, annotation
  verification, training/evaluation, and model placement remain user/project setup tasks.
- Docker Compose uses local anonymous MQTT networking by default; optional `MQTT_USERNAME` and
  `MQTT_PASSWORD` support is built into the API client. Before any networked deployment, enable
  Mosquitto password authentication (`allow_anonymous false` + `password_file`), set
  `API_ACCESS_TOKEN`, add HTTPS/TLS, and complete a deployment security review.
- Ollama report generation is optional and its latency depends on the selected model and host
  resources. Model output is constrained and validated but still requires review.
- The temporal rule and cooldown are configurable starting points, not validated alarm thresholds.
- Uploaded video and evidence can contain sensitive content. Restrict access and delete files
  according to the retention policy you choose; the prototype does not automatically delete media.
