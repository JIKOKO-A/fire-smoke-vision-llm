import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from sqlalchemy import (
    Column,
    Float,
    Index,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    delete,
    func,
    insert,
    inspect,
    or_,
    select,
    text,
    update,
)
from sqlalchemy.engine import Engine

_metadata = MetaData()
_analyses = Table(
    "analyses",
    _metadata,
    Column("id", String(36), primary_key=True),
    Column("video_name", Text, nullable=False),
    Column("video_path", Text, nullable=False),
    Column("status", String(32), nullable=False),
    Column("error", Text),
    Column("duration_seconds", Float),
    Column("fps", Float),
    Column("frame_count", Integer),
    Column("width", Integer),
    Column("height", Integer),
    Column("timeline_json", Text),
    Column("created_at", String(40), nullable=False),
    Column("completed_at", String(40)),
)
_incidents = Table(
    "incidents",
    _metadata,
    Column("id", String(64), primary_key=True),
    Column("analysis_id", String(36)),
    Column("camera_id", String(255), nullable=False, default="uploaded-video"),
    Column("label", String(32), nullable=False),
    Column("detections_json", Text, nullable=False, default="[]"),
    Column("confidence", Float, nullable=False),
    Column("timestamp_seconds", Float, nullable=False, default=0.0),
    Column("frame_index", Integer, nullable=False, default=0),
    Column("evidence_path", Text),
    Column("notification_error", Text),
    Column("schema_version", String(16), nullable=False, default="1.0"),
    Column("model_name", String(128), nullable=False, default="unknown"),
    Column("positive_frames", Integer, nullable=False, default=1),
    Column("window_frames", Integer, nullable=False, default=1),
    Column("occurred_at", String(40), nullable=False),
    Column("last_seen_at", String(40), nullable=False),
    Column("occurrence_count", Integer, nullable=False, default=1),
    Column("review_status", String(32), nullable=False, default="open"),
    Column("review_note", Text),
    Column("reviewed_at", String(40)),
    Column("created_at", String(40), nullable=False),
)
_incidents_created_idx = Index("incidents_created_at_idx", _incidents.c.created_at)
_incidents_camera_label_idx = Index(
    "incidents_camera_label_idx", _incidents.c.camera_id, _incidents.c.label
)
_reports = Table(
    "reports",
    _metadata,
    Column("incident_id", String(64), primary_key=True),
    Column("status", String(32), nullable=False),
    Column("content", Text),
    Column("error", Text),
    Column("updated_at", String(40), nullable=False),
)
_notification_logs = Table(
    "notification_logs",
    _metadata,
    Column("id", String(36), primary_key=True),
    Column("incident_id", String(64), nullable=False),
    Column("channel", String(32), nullable=False),
    Column("status", String(32), nullable=False),
    Column("error", Text),
    Column("created_at", String(40), nullable=False),
)
_event_receipts = Table(
    "event_receipts",
    _metadata,
    Column("event_id", String(64), primary_key=True),
    Column("incident_id", String(64), nullable=False),
    Column("created_at", String(40), nullable=False),
)
_periodic_reports = Table(
    "periodic_reports",
    _metadata,
    Column("id", String(36), primary_key=True),
    Column("period_start", String(40), nullable=False),
    Column("period_end", String(40), nullable=False),
    Column("status", String(32), nullable=False),
    Column("content", Text),
    Column("error", Text),
    Column("created_at", String(40), nullable=False),
    Column("updated_at", String(40), nullable=False),
)


class IncidentRepository:
    def __init__(self, database: Path | str) -> None:
        if isinstance(database, Path):
            database.parent.mkdir(parents=True, exist_ok=True)
            self._engine = create_engine(f"sqlite:///{database.as_posix()}", future=True)
        else:
            if database.startswith("sqlite:///"):
                db_path = Path(database.removeprefix("sqlite:///"))
                if str(db_path) != ":memory:":
                    db_path.parent.mkdir(parents=True, exist_ok=True)
            self._engine = create_engine(database, pool_pre_ping=True, future=True)
        self.initialize()

    @property
    def engine(self) -> Engine:
        return self._engine

    def initialize(self) -> None:
        _metadata.create_all(self._engine)
        existing_analysis_columns = {
            column["name"] for column in inspect(self._engine).get_columns("analyses")
        }
        analysis_migrations = {
            "duration_seconds": "FLOAT",
            "fps": "FLOAT",
            "frame_count": "INTEGER",
            "width": "INTEGER",
            "height": "INTEGER",
            "timeline_json": "TEXT",
        }
        existing_columns = {
            column["name"] for column in inspect(self._engine).get_columns("incidents")
        }
        migrations = {
            "camera_id": "VARCHAR(255) NOT NULL DEFAULT 'uploaded-video'",
            "detections_json": "TEXT NOT NULL DEFAULT '[]'",
            "schema_version": "VARCHAR(16) NOT NULL DEFAULT '1.0'",
            "model_name": "VARCHAR(128) NOT NULL DEFAULT 'unknown'",
            "positive_frames": "INTEGER NOT NULL DEFAULT 1",
            "window_frames": "INTEGER NOT NULL DEFAULT 1",
            "occurred_at": "VARCHAR(40) NOT NULL DEFAULT '1970-01-01T00:00:00+00:00'",
            "last_seen_at": "VARCHAR(40) NOT NULL DEFAULT '1970-01-01T00:00:00+00:00'",
            "occurrence_count": "INTEGER NOT NULL DEFAULT 1",
            "review_status": "VARCHAR(32) NOT NULL DEFAULT 'open'",
            "review_note": "TEXT",
            "reviewed_at": "VARCHAR(40)",
        }
        with self._engine.begin() as connection:
            for name, declaration in analysis_migrations.items():
                if name not in existing_analysis_columns:
                    connection.execute(
                        text(f"ALTER TABLE analyses ADD COLUMN {name} {declaration}")
                    )
            for name, declaration in migrations.items():
                if name not in existing_columns:
                    connection.execute(
                        text(f"ALTER TABLE incidents ADD COLUMN {name} {declaration}")
                    )
        _incidents_created_idx.create(self._engine, checkfirst=True)
        _incidents_camera_label_idx.create(self._engine, checkfirst=True)

    def create_analysis(self, video_name: str, video_path: Path) -> str:
        analysis_id = str(uuid4())
        with self._engine.begin() as connection:
            connection.execute(
                insert(_analyses).values(
                    id=analysis_id,
                    video_name=video_name,
                    video_path=str(video_path),
                    status="queued",
                    created_at=_now(),
                )
            )
        return analysis_id

    def set_analysis_status(self, analysis_id: str, status: str, error: str | None = None) -> None:
        completed_at = _now() if status in {"completed", "failed"} else None
        with self._engine.begin() as connection:
            connection.execute(
                update(_analyses)
                .where(_analyses.c.id == analysis_id)
                .values(
                    status=status,
                    error=error,
                    completed_at=completed_at,
                )
            )

    def save_analysis_timeline(
        self,
        analysis_id: str,
        *,
        duration_seconds: float,
        fps: float,
        frame_count: int,
        width: int,
        height: int,
        timeline: list[dict[str, Any]],
    ) -> None:
        with self._engine.begin() as connection:
            connection.execute(
                update(_analyses)
                .where(_analyses.c.id == analysis_id)
                .values(
                    duration_seconds=duration_seconds,
                    fps=fps,
                    frame_count=frame_count,
                    width=width,
                    height=height,
                    timeline_json=json.dumps(timeline),
                )
            )

    def add_incident(
        self,
        analysis_id: str,
        label: str,
        confidence: float,
        timestamp_seconds: float,
        frame_index: int,
        evidence_path: Path,
    ) -> str:
        incident_id = str(uuid4())
        occurred_at = _now()
        with self._engine.begin() as connection:
            connection.execute(
                insert(_incidents).values(
                    id=incident_id,
                    analysis_id=analysis_id,
                    camera_id="uploaded-video",
                    label=label,
                    detections_json=json.dumps([{"label": label, "confidence": confidence}]),
                    confidence=confidence,
                    timestamp_seconds=timestamp_seconds,
                    frame_index=frame_index,
                    evidence_path=str(evidence_path),
                    occurred_at=occurred_at,
                    last_seen_at=occurred_at,
                    created_at=occurred_at,
                )
            )
        return incident_id

    def ingest_event(
        self,
        event: dict[str, Any],
        evidence_path: Path | None,
        cooldown_seconds: int = 0,
    ) -> bool:
        """Persist a confirmed event once; return False for a duplicate event_id."""
        decision = event["decision"]
        detections = event["detections"]
        if not detections:
            raise ValueError("A confirmed event must include at least one detection")
        # One incident row per event. Preserve the strongest class as the primary label;
        # the complete detector output remains available in the event payload/report.
        strongest = max(detections, key=lambda item: item["confidence"])
        event_id = event["event_id"]
        occurred_at = event["occurred_at"]
        received_at = _now()
        cutoff = (datetime.now(timezone.utc) - timedelta(seconds=cooldown_seconds)).isoformat()
        with self._engine.begin() as connection:
            existing = connection.execute(
                select(_event_receipts.c.event_id).where(_event_receipts.c.event_id == event_id)
            ).first()
            if existing is not None:
                return False
            recent = None
            if cooldown_seconds:
                recent = (
                    connection.execute(
                        select(
                            _incidents.c.id,
                            _incidents.c.detections_json,
                        )
                        .where(
                            _incidents.c.camera_id == event["camera_id"],
                            _incidents.c.last_seen_at >= cutoff,
                        )
                        .order_by(_incidents.c.last_seen_at.desc())
                        .limit(1)
                    )
                    .mappings()
                    .first()
                )
            if recent is not None:
                combined_detections = {
                    item["label"]: item for item in json.loads(recent["detections_json"] or "[]")
                }
                for detection in detections:
                    prior = combined_detections.get(detection["label"])
                    if prior is None or detection["confidence"] > prior["confidence"]:
                        combined_detections[detection["label"]] = detection
                strongest_label = max(
                    combined_detections.values(), key=lambda item: item["confidence"]
                )["label"]
                highest_confidence = max(
                    item["confidence"] for item in combined_detections.values()
                )
                connection.execute(
                    update(_incidents)
                    .where(_incidents.c.id == recent.id)
                    .values(
                        last_seen_at=received_at,
                        occurrence_count=_incidents.c.occurrence_count + 1,
                        label=strongest_label,
                        confidence=highest_confidence,
                        detections_json=json.dumps(list(combined_detections.values())),
                    )
                )
                connection.execute(
                    insert(_event_receipts).values(
                        event_id=event_id,
                        incident_id=recent.id,
                        created_at=received_at,
                    )
                )
                return False
            connection.execute(
                insert(_incidents).values(
                    id=event_id,
                    analysis_id=event.get("analysis_id"),
                    camera_id=event["camera_id"],
                    label=strongest["label"],
                    detections_json=json.dumps(detections),
                    confidence=strongest["confidence"],
                    timestamp_seconds=event.get("timestamp_seconds", 0.0),
                    frame_index=event.get("frame_index", 0),
                    evidence_path=str(evidence_path) if evidence_path else None,
                    schema_version=event["schema_version"],
                    model_name=event["model"]["name"],
                    positive_frames=decision["positive_frames"],
                    window_frames=decision["window_frames"],
                    occurred_at=occurred_at,
                    last_seen_at=received_at,
                    occurrence_count=1,
                    created_at=_now(),
                )
            )
            connection.execute(
                insert(_event_receipts).values(
                    event_id=event_id,
                    incident_id=event_id,
                    created_at=received_at,
                )
            )
        return True

    def set_notification_error(self, incident_id: str, error: str) -> None:
        with self._engine.begin() as connection:
            connection.execute(
                update(_incidents)
                .where(_incidents.c.id == incident_id)
                .values(notification_error=error)
            )

    def set_incident_evidence(self, incident_id: str, evidence_path: Path) -> None:
        with self._engine.begin() as connection:
            connection.execute(
                update(_incidents)
                .where(_incidents.c.id == incident_id)
                .values(evidence_path=str(evidence_path))
            )

    def record_notification(
        self,
        incident_id: str,
        channel: str,
        status: str,
        error: str | None = None,
    ) -> None:
        with self._engine.begin() as connection:
            connection.execute(
                insert(_notification_logs).values(
                    id=str(uuid4()),
                    incident_id=incident_id,
                    channel=channel,
                    status=status,
                    error=error,
                    created_at=_now(),
                )
            )

    def get_notification_logs(self, incident_id: str) -> list[dict[str, Any]]:
        query = (
            select(_notification_logs)
            .where(_notification_logs.c.incident_id == incident_id)
            .order_by(_notification_logs.c.created_at.asc())
        )
        with self._engine.connect() as connection:
            rows = connection.execute(query).mappings().all()
        return [dict(row) for row in rows]

    def get_notification_logs_for_incidents(
        self, incident_ids: list[str]
    ) -> dict[str, list[dict[str, Any]]]:
        if not incident_ids:
            return {}
        query = (
            select(_notification_logs)
            .where(_notification_logs.c.incident_id.in_(incident_ids))
            .order_by(_notification_logs.c.created_at.asc())
        )
        with self._engine.connect() as connection:
            rows = connection.execute(query).mappings().all()
        grouped: dict[str, list[dict[str, Any]]] = {incident_id: [] for incident_id in incident_ids}
        for row in rows:
            grouped[row["incident_id"]].append(dict(row))
        return grouped

    def save_report(
        self, incident_id: str, status: str, content: str | None = None, error: str | None = None
    ) -> None:
        with self._engine.begin() as connection:
            existing = connection.execute(
                select(_reports.c.incident_id).where(_reports.c.incident_id == incident_id)
            ).first()
            values = {
                "status": status,
                "content": content,
                "error": error,
                "updated_at": _now(),
            }
            if existing:
                connection.execute(
                    update(_reports).where(_reports.c.incident_id == incident_id).values(**values)
                )
            else:
                connection.execute(insert(_reports).values(incident_id=incident_id, **values))

    def get_report(self, incident_id: str) -> dict[str, Any] | None:
        with self._engine.connect() as connection:
            row = (
                connection.execute(select(_reports).where(_reports.c.incident_id == incident_id))
                .mappings()
                .first()
            )
        return dict(row) if row else None

    def fail_stale_generating_reports(self) -> int:
        now = _now()
        reason = "Report generation was interrupted by a server restart; retry to regenerate."
        with self._engine.begin() as connection:
            inc_res = connection.execute(
                update(_reports)
                .where(_reports.c.status.in_(["generating", "queued"]))
                .values(status="failed", error=reason, updated_at=now)
            )
            per_res = connection.execute(
                update(_periodic_reports)
                .where(_periodic_reports.c.status.in_(["generating", "queued"]))
                .values(status="failed", error=reason, updated_at=now)
            )
        return int((inc_res.rowcount or 0) + (per_res.rowcount or 0))

    def create_periodic_report(self, period_start: datetime, period_end: datetime) -> str:
        report_id = str(uuid4())
        now = _now()
        with self._engine.begin() as connection:
            connection.execute(
                insert(_periodic_reports).values(
                    id=report_id,
                    period_start=period_start.astimezone(timezone.utc).isoformat(),
                    period_end=period_end.astimezone(timezone.utc).isoformat(),
                    status="queued",
                    created_at=now,
                    updated_at=now,
                )
            )
        return report_id

    def save_periodic_report(
        self,
        report_id: str,
        status: str,
        content: str | None = None,
        error: str | None = None,
    ) -> None:
        with self._engine.begin() as connection:
            connection.execute(
                update(_periodic_reports)
                .where(_periodic_reports.c.id == report_id)
                .values(status=status, content=content, error=error, updated_at=_now())
            )

    def get_periodic_report(self, report_id: str) -> dict[str, Any] | None:
        with self._engine.connect() as connection:
            row = (
                connection.execute(
                    select(_periodic_reports).where(_periodic_reports.c.id == report_id)
                )
                .mappings()
                .first()
            )
        return dict(row) if row else None

    def list_periodic_reports(self, limit: int = 10) -> list[dict[str, Any]]:
        query = (
            select(_periodic_reports).order_by(_periodic_reports.c.created_at.desc()).limit(limit)
        )
        with self._engine.connect() as connection:
            rows = connection.execute(query).mappings().all()
        result = []
        for row in rows:
            item = dict(row)
            if item.get("content"):
                item["report"] = json.loads(item["content"])
            result.append(item)
        return result

    def update_incident_review(
        self,
        incident_id: str,
        review_status: str,
        review_note: str | None = None,
    ) -> dict[str, Any] | None:
        cleaned_note = review_note.strip() if review_note else None
        reviewed_at = _now() if review_status != "open" or cleaned_note else None
        with self._engine.begin() as connection:
            updated = connection.execute(
                update(_incidents)
                .where(_incidents.c.id == incident_id)
                .values(
                    review_status=review_status,
                    review_note=cleaned_note,
                    reviewed_at=reviewed_at,
                )
            )
            if updated.rowcount == 0:
                return None
        return self.get_incident(incident_id)

    def delete_incident(self, incident_id: str) -> dict[str, Any] | None:
        existing = self.get_incident(incident_id)
        if existing is None:
            return None
        with self._engine.begin() as connection:
            connection.execute(
                delete(_notification_logs).where(_notification_logs.c.incident_id == incident_id)
            )
            connection.execute(delete(_reports).where(_reports.c.incident_id == incident_id))
            connection.execute(
                delete(_event_receipts).where(_event_receipts.c.incident_id == incident_id)
            )
            connection.execute(delete(_incidents).where(_incidents.c.id == incident_id))
        return existing

    def get_analytics_summary(self, days: int = 14) -> dict[str, Any]:
        with self._engine.connect() as connection:
            incident_rows = (
                connection.execute(
                    select(_incidents, _analyses.c.video_name).outerjoin(
                        _analyses, _analyses.c.id == _incidents.c.analysis_id
                    )
                )
                .mappings()
                .all()
            )
            total_analyses = int(
                connection.execute(select(func.count()).select_from(_analyses)).scalar_one()
            )

        incidents = [_decode_incident(dict(row)) for row in incident_rows]
        fire_count = 0
        smoke_count = 0
        review_counts = {"open": 0, "confirmed": 0, "false_alarm": 0}
        buckets = [
            {"range": "0.35-0.50", "min": 0.0, "max": 0.50, "count": 0},
            {"range": "0.50-0.70", "min": 0.50, "max": 0.70, "count": 0},
            {"range": "0.70-0.85", "min": 0.70, "max": 0.85, "count": 0},
            {"range": "0.85-1.00", "min": 0.85, "max": 1.01, "count": 0},
        ]

        today = datetime.now(timezone.utc).date()
        daily_map: dict[str, dict[str, Any]] = {}
        for offset in range(days - 1, -1, -1):
            day_str = (today - timedelta(days=offset)).isoformat()
            daily_map[day_str] = {"date": day_str, "fire": 0, "smoke": 0, "total": 0}

        source_counts: dict[str, int] = {}
        for inc in incidents:
            labels = {str(d.get("label", "")).lower() for d in (inc.get("detections") or [])} | {
                str(inc.get("label", "")).lower()
            }
            has_fire = any("fire" in lbl or "flame" in lbl for lbl in labels)
            has_smoke = any("smoke" in lbl for lbl in labels)
            if has_fire:
                fire_count += 1
            if has_smoke:
                smoke_count += 1

            status_key = inc.get("review_status") or "open"
            review_counts[status_key] = review_counts.get(status_key, 0) + 1

            conf = float(inc.get("confidence") or 0.0)
            for bucket in buckets:
                if bucket["min"] <= conf < bucket["max"]:
                    bucket["count"] += 1
                    break

            day_key = str(inc.get("occurred_at") or "")[:10]
            if day_key in daily_map:
                daily_map[day_key]["total"] += 1
                if has_fire:
                    daily_map[day_key]["fire"] += 1
                if has_smoke:
                    daily_map[day_key]["smoke"] += 1

            source_name = inc.get("video_name") or inc.get("camera_id") or "unknown"
            source_counts[source_name] = source_counts.get(source_name, 0) + 1

        reviewed_total = review_counts["confirmed"] + review_counts["false_alarm"]
        false_alarm_rate = (
            round(review_counts["false_alarm"] / reviewed_total, 4) if reviewed_total > 0 else None
        )
        top_sources = [
            {"source": name, "count": count}
            for name, count in sorted(source_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:6]
        ]
        return {
            "total_incidents": len(incidents),
            "fire_incidents": fire_count,
            "smoke_incidents": smoke_count,
            "total_analyses": total_analyses,
            "review_counts": review_counts,
            "reviewed_total": reviewed_total,
            "false_alarm_rate": false_alarm_rate,
            "confidence_buckets": [{"range": b["range"], "count": b["count"]} for b in buckets],
            "daily_counts": list(daily_map.values()),
            "top_sources": top_sources,
        }

    def get_analysis(self, analysis_id: str) -> dict[str, Any] | None:
        with self._engine.connect() as connection:
            row = (
                connection.execute(select(_analyses).where(_analyses.c.id == analysis_id))
                .mappings()
                .first()
            )
        return _decode_analysis(dict(row)) if row else None

    def list_analyses(self, limit: int = 20) -> list[dict[str, Any]]:
        query = select(_analyses).order_by(_analyses.c.created_at.desc()).limit(limit)
        with self._engine.connect() as connection:
            rows = connection.execute(query).mappings().all()
            analysis_ids = [row["id"] for row in rows]
            counts: dict[str, int] = {}
            if analysis_ids:
                count_rows = connection.execute(
                    select(_incidents.c.analysis_id, func.count(_incidents.c.id))
                    .where(_incidents.c.analysis_id.in_(analysis_ids))
                    .group_by(_incidents.c.analysis_id)
                ).all()
                counts = {str(aid): int(cnt) for aid, cnt in count_rows if aid is not None}
        result = []
        for row in rows:
            decoded = _decode_analysis(dict(row))
            decoded["incident_count"] = counts.get(decoded["id"], 0)
            result.append(decoded)
        return result

    def get_incident(self, incident_id: str) -> dict[str, Any] | None:
        with self._engine.connect() as connection:
            row = (
                connection.execute(select(_incidents).where(_incidents.c.id == incident_id))
                .mappings()
                .first()
            )
        return _decode_incident(dict(row)) if row else None

    def get_incidents(
        self,
        analysis_id: str | None = None,
        limit: int = 100,
        *,
        label: str | None = None,
        review_status: str | None = None,
        search: str | None = None,
    ) -> list[dict[str, Any]]:
        query = select(_incidents, _analyses.c.video_name).outerjoin(
            _analyses, _analyses.c.id == _incidents.c.analysis_id
        )
        if analysis_id is not None:
            query = query.where(_incidents.c.analysis_id == analysis_id)
        if label:
            norm_label = label.strip().lower()
            query = query.where(
                or_(
                    _incidents.c.label == norm_label,
                    _incidents.c.detections_json.contains(f'"label": "{norm_label}"'),
                )
            )
        if review_status:
            query = query.where(_incidents.c.review_status == review_status.strip().lower())
        if search and search.strip():
            needle = f"%{search.strip()}%"
            query = query.where(
                or_(
                    _incidents.c.camera_id.ilike(needle),
                    _analyses.c.video_name.ilike(needle),
                    _incidents.c.review_note.ilike(needle),
                    _incidents.c.id.ilike(needle),
                )
            )
        query = query.order_by(_incidents.c.created_at.desc()).limit(limit)
        with self._engine.connect() as connection:
            rows = connection.execute(query).mappings().all()
        return [_decode_incident(dict(row)) for row in rows]

    def search_incidents(self, question: str, limit: int = 100) -> list[dict[str, Any]]:
        query = (
            select(_incidents)
            .where(*_incident_filters(question))
            .order_by(_incidents.c.occurred_at.desc())
            .limit(limit)
        )
        with self._engine.connect() as connection:
            rows = connection.execute(query).mappings().all()
        return [_decode_incident(dict(row)) for row in rows]

    def count_incidents(self, question: str) -> int:
        query = select(func.count()).select_from(_incidents).where(*_incident_filters(question))
        with self._engine.connect() as connection:
            return int(connection.execute(query).scalar_one())

    def get_incidents_between(
        self, period_start: datetime, period_end: datetime
    ) -> list[dict[str, Any]]:
        query = (
            select(_incidents)
            .where(
                _incidents.c.occurred_at >= period_start.astimezone(timezone.utc).isoformat(),
                _incidents.c.occurred_at < period_end.astimezone(timezone.utc).isoformat(),
            )
            .order_by(_incidents.c.occurred_at.asc())
        )
        with self._engine.connect() as connection:
            rows = connection.execute(query).mappings().all()
        return [_decode_incident(dict(row)) for row in rows]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _decode_analysis(row: dict[str, Any]) -> dict[str, Any]:
    timeline = row.get("timeline_json")
    row["timeline"] = json.loads(timeline) if timeline else []
    return row


def _decode_incident(row: dict[str, Any]) -> dict[str, Any]:
    detections = row.get("detections_json")
    row["detections"] = json.loads(detections) if detections else []
    return row


def _incident_filters(question: str) -> list[Any]:
    normalized = question.lower()
    filters: list[Any] = []
    labels: list[str] = []
    if "smoke" in normalized or "fumée" in normalized or "fumee" in normalized:
        labels.append("smoke")
    if "fire" in normalized or "feu" in normalized or "flame" in normalized:
        labels.append("fire")
    if labels:
        label_filters = [
            condition
            for label in labels
            for condition in (
                _incidents.c.label == label,
                _incidents.c.detections_json.contains(f'"label": "{label}"'),
            )
        ]
        filters.append(or_(*label_filters))

    now = datetime.now(timezone.utc)
    if "today" in normalized or "aujourd" in normalized:
        filters.append(
            _incidents.c.occurred_at
            >= now.replace(hour=0, minute=0, second=0, microsecond=0).isoformat()
        )
    elif "yesterday" in normalized or "hier" in normalized:
        start = (now - timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
        filters.extend(
            (
                _incidents.c.occurred_at >= start.isoformat(),
                _incidents.c.occurred_at < (start + timedelta(days=1)).isoformat(),
            )
        )
    elif any(term in normalized for term in ("last week", "last 7 days", "semaine dernière")):
        filters.append(_incidents.c.occurred_at >= (now - timedelta(days=7)).isoformat())
    return filters
