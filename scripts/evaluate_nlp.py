"""Evaluate the NLP/GenAI layer (BM25 RAG retrieval, structured reports, assistant Q&A).

Implements the four evaluation dimensions from Section 7.2 of the project specification:
1. Structured Pydantic JSON compliance on first generation
2. Faithfulness / anti-hallucination checks (sources, incident IDs, no invented measurements)
3. RAG retrieval relevance (Recall@1, Recall@3, MRR across English and French queries)
4. Inference latency (mean / min / max seconds)
"""

import argparse
import json
import re
import tempfile
import time
from pathlib import Path
from typing import Any

from app.config import Settings, get_settings
from app.nlp import IncidentNlpService, SafetyRetriever
from app.repository import IncidentRepository

RETRIEVAL_BENCHMARK: list[dict[str, str]] = [
    {
        "query": "What should operators do immediately when visible flames are confirmed?",
        "expected_source": "fire-escalation-sop.md",
    },
    {
        "query": "Quelle est la procédure d'évacuation d'urgence en cas d'incendie confirmé ?",
        "expected_source": "fire-escalation-sop.md",
    },
    {
        "query": "How to distinguish early smoke from steam, fog, or HVAC condensation?",
        "expected_source": "smoke-verification-guide.md",
    },
    {
        "query": "Comment différencier la fumée de la vapeur ou du brouillard ?",
        "expected_source": "smoke-verification-guide.md",
    },
    {
        "query": "How can I reduce false alarms from sunlight reflections using Watch Zone ROI?",
        "expected_source": "false-alarm-triage.md",
    },
    {
        "query": "Comment gérer les faux positifs et régler le seuil de confiance ?",
        "expected_source": "false-alarm-triage.md",
    },
    {
        "query": "How do I purge old video evidence and protect camera privacy?",
        "expected_source": "privacy-retention-policy.md",
    },
    {
        "query": "Quelle politique de confidentialité et durée de rétention pour les vidéos ?",
        "expected_source": "privacy-retention-policy.md",
    },
]

FORBIDDEN_HALLUCINATION_PATTERNS = [
    re.compile(r"\b\d+\s*(?:°\s*[cf]|degrees\s*(?:celsius|fahrenheit))\b", re.IGNORECASE),
    re.compile(
        r"\b\d+\s*(?:people|persons|occupants|victims)\s+(?:present|trapped|injured)\b",
        re.IGNORECASE,
    ),
]

SAMPLE_INCIDENTS: list[dict[str, Any]] = [
    {
        "schema_version": "1.0",
        "event_id": "nlp_eval_fire_1",
        "analysis_id": None,
        "camera_id": "eval-warehouse-cam",
        "occurred_at": "2026-12-29T10:00:00+00:00",
        "timestamp_seconds": 8.5,
        "frame_index": 204,
        "model": {"name": "fire_smoke_best", "version": "1.0"},
        "decision": {"status": "confirmed", "positive_frames": 3, "window_frames": 5},
        "detections": [{"label": "fire", "confidence": 0.91, "bbox": [40, 120, 150, 240]}],
        "evidence_group_id": "nlp_eval_fire_1",
    },
    {
        "schema_version": "1.0",
        "event_id": "nlp_eval_smoke_2",
        "analysis_id": None,
        "camera_id": "eval-corridor-cam",
        "occurred_at": "2026-12-29T10:15:00+00:00",
        "timestamp_seconds": 14.0,
        "frame_index": 336,
        "model": {"name": "fire_smoke_best", "version": "1.0"},
        "decision": {"status": "confirmed", "positive_frames": 4, "window_frames": 5},
        "detections": [{"label": "smoke", "confidence": 0.84, "bbox": [85, 60, 260, 210]}],
        "evidence_group_id": "nlp_eval_smoke_2",
    },
    {
        "schema_version": "1.0",
        "event_id": "nlp_eval_both_3",
        "analysis_id": None,
        "camera_id": "eval-lab-cam",
        "occurred_at": "2026-12-29T10:30:00+00:00",
        "timestamp_seconds": 3.0,
        "frame_index": 72,
        "model": {"name": "fire_smoke_best", "version": "1.0"},
        "decision": {"status": "confirmed", "positive_frames": 3, "window_frames": 5},
        "detections": [
            {"label": "fire", "confidence": 0.89, "bbox": [30, 180, 110, 270]},
            {"label": "smoke", "confidence": 0.77, "bbox": [20, 80, 180, 210]},
        ],
        "evidence_group_id": "nlp_eval_both_3",
    },
]

ASSISTANT_BENCHMARK: list[dict[str, Any]] = [
    {
        "question": "How many fire incidents?",
        "expected_kind": "count",
        "expected_insufficient": False,
        "expected_substring": "2 incident",
    },
    {
        "question": "What should operators do immediately when visible flames are confirmed?",
        "expected_kind": "rag",
        "expected_insufficient": False,
        "expected_source": "fire-escalation-sop.md",
    },
    {
        "question": "Comment différencier la fumée de la vapeur ou du brouillard ?",
        "expected_kind": "rag",
        "expected_insufficient": False,
        "expected_source": "smoke-verification-guide.md",
    },
    {
        "question": "What was the exact room temperature in degrees Celsius during the incident?",
        "expected_kind": "unanswerable",
        "expected_insufficient": True,
    },
]


def evaluate_retrieval(documents_dir: Path) -> dict[str, Any]:
    retriever = SafetyRetriever(documents_dir)
    hits_at_1 = 0
    hits_at_3 = 0
    reciprocal_ranks: list[float] = []
    details: list[dict[str, Any]] = []

    for case in RETRIEVAL_BENCHMARK:
        results = retriever.retrieve(case["query"], limit=4)
        ranked_sources: list[str] = []
        for item in results:
            if item["source"] not in ranked_sources:
                ranked_sources.append(item["source"])
        expected = case["expected_source"]
        rank = ranked_sources.index(expected) + 1 if expected in ranked_sources else None
        if rank == 1:
            hits_at_1 += 1
        if rank is not None and rank <= 3:
            hits_at_3 += 1
        reciprocal_ranks.append(1.0 / rank if rank is not None else 0.0)
        details.append(
            {
                "query": case["query"],
                "expected_source": expected,
                "retrieved_sources": ranked_sources,
                "rank": rank,
            }
        )

    total = len(RETRIEVAL_BENCHMARK)
    return {
        "query_count": total,
        "recall_at_1": round(hits_at_1 / total, 4) if total else 0.0,
        "recall_at_3": round(hits_at_3 / total, 4) if total else 0.0,
        "mrr": round(sum(reciprocal_ranks) / total, 4) if total else 0.0,
        "cases": details,
    }


def _has_forbidden_hallucination(text: str) -> bool:
    return any(pattern.search(text) for pattern in FORBIDDEN_HALLUCINATION_PATTERNS)


def evaluate_live_llm(settings: Settings) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp:
        repo = IncidentRepository(Path(tmp) / "nlp_eval.db")
        try:
            for payload in SAMPLE_INCIDENTS:
                repo.ingest_event(payload, None)
            service = IncidentNlpService(settings, repo)

            report_results: list[dict[str, Any]] = []
            report_latencies: list[float] = []
            report_valid = 0
            report_faithful = 0

            for payload in SAMPLE_INCIDENTS:
                event_id = payload["event_id"]
                t0 = time.perf_counter()
                error: str | None = None
                content: dict[str, Any] | None = None
                faithful = False
                try:
                    service.generate(event_id)
                    row = repo.get_report(event_id)
                    if row and row["status"] == "ready" and row["content"]:
                        content = json.loads(row["content"])
                        report_valid += 1
                        blob = json.dumps(content)
                        faithful = not _has_forbidden_hallucination(blob)
                        if faithful:
                            report_faithful += 1
                    else:
                        error = (row or {}).get("error") or "report not ready"
                except Exception as exc:  # noqa: BLE001
                    error = str(exc)
                elapsed = round(time.perf_counter() - t0, 2)
                report_latencies.append(elapsed)
                report_results.append(
                    {
                        "event_id": event_id,
                        "valid_json": content is not None,
                        "faithful": faithful,
                        "sources": (content or {}).get("sources", []),
                        "latency_seconds": elapsed,
                        "error": error,
                    }
                )

            qa_results: list[dict[str, Any]] = []
            qa_latencies: list[float] = []
            qa_valid = 0
            qa_grounded = 0
            for case in ASSISTANT_BENCHMARK:
                t0 = time.perf_counter()
                error = None
                answer_obj = None
                grounded = False
                try:
                    answer_obj = service.answer(case["question"])
                    qa_valid += 1
                    if case["expected_kind"] == "count":
                        grounded = case["expected_substring"] in answer_obj.answer
                    elif case["expected_kind"] == "unanswerable":
                        grounded = answer_obj.insufficient_data or not _has_forbidden_hallucination(
                            answer_obj.answer
                        )
                    else:
                        grounded = case[
                            "expected_source"
                        ] in answer_obj.sources and not _has_forbidden_hallucination(
                            answer_obj.answer
                        )
                    if grounded:
                        qa_grounded += 1
                except Exception as exc:  # noqa: BLE001
                    error = str(exc)
                elapsed = round(time.perf_counter() - t0, 2)
                qa_latencies.append(elapsed)
                qa_results.append(
                    {
                        "question": case["question"],
                        "valid_json": answer_obj is not None,
                        "grounded": grounded,
                        "sources": answer_obj.sources if answer_obj else [],
                        "insufficient_data": answer_obj.insufficient_data if answer_obj else None,
                        "latency_seconds": elapsed,
                        "error": error,
                    }
                )
        finally:
            repo.engine.dispose()

    def _stats(values: list[float]) -> dict[str, float]:
        if not values:
            return {"mean": 0.0, "min": 0.0, "max": 0.0}
        return {
            "mean": round(sum(values) / len(values), 2),
            "min": round(min(values), 2),
            "max": round(max(values), 2),
        }

    return {
        "ollama_model": settings.ollama_model,
        "incident_reports": {
            "total": len(SAMPLE_INCIDENTS),
            "structured_compliance_rate": round(report_valid / len(SAMPLE_INCIDENTS), 4),
            "faithfulness_rate": round(report_faithful / len(SAMPLE_INCIDENTS), 4),
            "latency_seconds": _stats(report_latencies),
            "cases": report_results,
        },
        "assistant_qa": {
            "total": len(ASSISTANT_BENCHMARK),
            "structured_compliance_rate": round(qa_valid / len(ASSISTANT_BENCHMARK), 4),
            "grounded_rate": round(qa_grounded / len(ASSISTANT_BENCHMARK), 4),
            "latency_seconds": _stats(qa_latencies),
            "cases": qa_results,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate RAG retrieval and Ollama/LangChain structured NLP outputs."
    )
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Run deterministic BM25 RAG retrieval evaluation only (no Ollama call).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to write the JSON evaluation report.",
    )
    args = parser.parse_args()
    settings = get_settings()

    report: dict[str, Any] = {
        "safety_documents_dir": str(settings.safety_documents_dir),
        "rag_retrieval": evaluate_retrieval(settings.safety_documents_dir),
    }
    if not args.retrieval_only:
        report["live_llm"] = evaluate_live_llm(settings)

    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)
    if args.output is not None:
        args.output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
