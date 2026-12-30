from datetime import datetime, timedelta, timezone
from uuid import uuid4

from app.config import Settings
from app.nlp import (
    IncidentNlpService,
    PeriodicReportNarrative,
    SafetyRetriever,
    _json_object,
    _periodic_prompt,
)
from app.repository import IncidentRepository


def test_safety_retriever_returns_matching_passages(tmp_path) -> None:
    documents = tmp_path / "safety"
    documents.mkdir()
    (documents / "fire.md").write_text(
        "Use approved emergency procedures for a possible fire.\n\n"
        "Video records do not establish the cause of an incident.",
        encoding="utf-8",
    )
    (documents / "privacy.md").write_text(
        "Restrict access to sensitive video evidence.", encoding="utf-8"
    )

    results = SafetyRetriever(documents).retrieve("possible fire emergency procedures")

    assert results
    assert results[0]["source"] == "fire.md"


def test_json_object_parser_accepts_fenced_json() -> None:
    assert _json_object('```json\n{"answer":"ok"}\n```') == '{"answer":"ok"}'


def test_periodic_prompt_limits_sources_to_retrieved_filenames() -> None:
    prompt = _periodic_prompt(
        datetime(2026, 12, 1, tzinfo=timezone.utc),
        datetime(2026, 12, 2, tzinfo=timezone.utc),
        0,
        0,
        0,
        0,
        [],
        [{"source": "prototype-safety.md", "text": "Prototype safety limitations."}],
    )

    assert 'Allowed safety source filenames: ["prototype-safety.md"]' in prompt
    assert "only exact filenames" in prompt


def test_count_question_uses_exact_database_count_without_llm(tmp_path) -> None:
    repository = IncidentRepository(tmp_path / "assistant.db")
    event_id = str(uuid4())
    repository.ingest_event(
        {
            "schema_version": "1.0",
            "event_id": event_id,
            "analysis_id": None,
            "camera_id": "cam-1",
            "occurred_at": "2026-12-21T00:00:00+00:00",
            "timestamp_seconds": 0.0,
            "frame_index": 0,
            "model": {"name": "detector", "version": "1.0"},
            "decision": {"status": "confirmed", "positive_frames": 3, "window_frames": 5},
            "detections": [{"label": "smoke", "confidence": 0.8, "bbox": [1, 2, 5, 6]}],
            "evidence_group_id": event_id,
        },
        None,
    )
    service = IncidentNlpService(
        Settings(safety_documents_dir=tmp_path / "empty-docs"),
        repository,
    )

    answer = service.answer("How many smoke incidents?")

    assert answer.answer.startswith("1 incident")
    assert answer.incident_ids == [event_id]
    assert answer.insufficient_data is False


def test_periodic_report_keeps_counts_database_derived(tmp_path, monkeypatch) -> None:
    now = datetime.now(timezone.utc)
    period_start = now - timedelta(hours=1)
    period_end = now + timedelta(hours=1)
    repository = IncidentRepository(tmp_path / "periodic.db")
    event_id = str(uuid4())
    repository.ingest_event(
        {
            "schema_version": "1.0",
            "event_id": event_id,
            "analysis_id": None,
            "camera_id": "cam-1",
            "occurred_at": now.isoformat(),
            "timestamp_seconds": 0.0,
            "frame_index": 0,
            "model": {"name": "detector", "version": "1.0"},
            "decision": {"status": "confirmed", "positive_frames": 3, "window_frames": 5},
            "detections": [
                {"label": "fire", "confidence": 0.9, "bbox": [1, 2, 5, 6]},
                {"label": "smoke", "confidence": 0.8, "bbox": [2, 3, 6, 7]},
            ],
            "evidence_group_id": event_id,
        },
        None,
    )
    safety_dir = tmp_path / "safety"
    safety_dir.mkdir()
    (safety_dir / "safety.md").write_text("Fire and smoke safety procedures.", encoding="utf-8")
    service = IncidentNlpService(Settings(safety_documents_dir=safety_dir), repository)
    monkeypatch.setattr(
        service,
        "_invoke",
        lambda prompt, output_schema: PeriodicReportNarrative(
            summary="One incident was logged.",
            highlights=["Both classes were recorded."],
            limitations=["The detector output is experimental."],
            sources=["safety.md"],
        ),
    )
    report_id = repository.create_periodic_report(period_start, period_end)

    report = service.generate_periodic_report(
        report_id,
        period_start,
        period_end,
    )

    assert report.total_incidents == 1
    assert report.fire_incidents == 1
    assert report.smoke_incidents == 1
    assert repository.get_periodic_report(report_id)["status"] == "ready"


def test_invoke_passes_json_schema_format_to_chat_ollama(tmp_path, monkeypatch) -> None:
    import sys
    import types

    from app.nlp import AssistantAnswer

    captured: dict[str, object] = {}

    class FakeChatOllama:
        def __init__(self, **kwargs) -> None:
            captured.update(kwargs)

        def __ror__(self, other):
            return self

        def __or__(self, other):
            return self

        def invoke(self, _inputs):
            return '{"answer":"ok","incident_ids":[],"sources":[],"insufficient_data":false}'

    monkeypatch.setitem(
        sys.modules,
        "langchain_ollama",
        types.SimpleNamespace(ChatOllama=FakeChatOllama),
    )
    monkeypatch.setitem(
        sys.modules,
        "langchain_core.prompts",
        types.SimpleNamespace(PromptTemplate=types.SimpleNamespace(from_template=lambda t: t)),
    )
    monkeypatch.setitem(
        sys.modules,
        "langchain_core.output_parsers",
        types.SimpleNamespace(StrOutputParser=lambda: None),
    )

    repository = IncidentRepository(tmp_path / "schema.db")
    service = IncidentNlpService(Settings(), repository)

    result = service._invoke("hello", AssistantAnswer)

    assert result.answer == "ok"
    assert captured["format"] == AssistantAnswer.model_json_schema()


def test_constrained_schema_restricts_sources_and_incident_ids() -> None:
    from app.nlp import AssistantAnswer, IncidentReport, _constrained_schema

    report_schema = _constrained_schema(IncidentReport, allowed_sources={"prototype-safety.md"})
    assert report_schema["properties"]["sources"]["items"] == {
        "type": "string",
        "enum": ["prototype-safety.md"],
    }

    empty_schema = _constrained_schema(
        AssistantAnswer, allowed_sources=set(), allowed_incident_ids=set()
    )
    assert empty_schema["properties"]["sources"]["maxItems"] == 0
    assert empty_schema["properties"]["incident_ids"]["maxItems"] == 0


def test_generate_passes_allowed_source_enum_to_ollama(tmp_path, monkeypatch) -> None:
    import sys
    import types

    captured: dict[str, object] = {}

    class FakeChatOllama:
        def __init__(self, **kwargs) -> None:
            captured.update(kwargs)

        def __ror__(self, other):
            return self

        def __or__(self, other):
            return self

        def invoke(self, _inputs):
            return (
                '{"title":"Smoke","summary":"Smoke seen.","observed_facts":["smoke"],'
                '"limitations":["experimental"],"safety_note":"Verify.",'
                '"sources":["safety.md"]}'
            )

    monkeypatch.setitem(
        sys.modules,
        "langchain_ollama",
        types.SimpleNamespace(ChatOllama=FakeChatOllama),
    )
    monkeypatch.setitem(
        sys.modules,
        "langchain_core.prompts",
        types.SimpleNamespace(PromptTemplate=types.SimpleNamespace(from_template=lambda t: t)),
    )
    monkeypatch.setitem(
        sys.modules,
        "langchain_core.output_parsers",
        types.SimpleNamespace(StrOutputParser=lambda: None),
    )

    safety_dir = tmp_path / "safety"
    safety_dir.mkdir()
    (safety_dir / "safety.md").write_text("Smoke fire incident response safety.", encoding="utf-8")

    repository = IncidentRepository(tmp_path / "gen.db")
    event_id = str(uuid4())
    repository.ingest_event(
        {
            "schema_version": "1.0",
            "event_id": event_id,
            "analysis_id": None,
            "camera_id": "cam-1",
            "occurred_at": "2026-12-21T00:00:00+00:00",
            "timestamp_seconds": 0.0,
            "frame_index": 0,
            "model": {"name": "detector", "version": "1.0"},
            "decision": {"status": "confirmed", "positive_frames": 3, "window_frames": 5},
            "detections": [{"label": "smoke", "confidence": 0.88, "bbox": [1, 2, 10, 12]}],
            "evidence_group_id": event_id,
        },
        None,
    )
    service = IncidentNlpService(Settings(safety_documents_dir=safety_dir), repository)

    service.generate(event_id)

    assert captured["format"]["properties"]["sources"]["items"] == {
        "type": "string",
        "enum": ["safety.md"],
    }
    assert repository.get_report(event_id)["status"] == "ready"


def test_bm25_retriever_ranks_bilingual_safety_docs_accurately() -> None:
    from pathlib import Path

    from scripts.evaluate_nlp import evaluate_retrieval

    docs_dir = Path(__file__).resolve().parent.parent / "docs" / "safety"
    metrics = evaluate_retrieval(docs_dir)

    assert metrics["query_count"] == 8
    assert metrics["recall_at_1"] >= 0.875
    assert metrics["recall_at_3"] == 1.0


def test_resilience_verifier_passes_all_scenarios() -> None:
    from scripts.verify_resilience import run_resilience_checks

    result = run_resilience_checks()
    assert result["all_passed"] is True
    assert result["checks"]["ollama_offline_resilience"] is True
    assert result["checks"]["urgent_alert_under_2s"] is True


def test_multiturn_assistant_returns_verbatim_citations_and_french_prompts(
    tmp_path, monkeypatch
) -> None:
    from app.nlp import _AssistantLlmOutput, _report_prompt

    safety_dir = tmp_path / "safety"
    safety_dir.mkdir()
    (safety_dir / "fire-sop.md").write_text(
        "# Fire Escalation\n\nActivate the approved alarm and evacuate immediately.",
        encoding="utf-8",
    )
    repo = IncidentRepository(tmp_path / "chat.db")
    service = IncidentNlpService(Settings(safety_documents_dir=safety_dir), repo)

    captured_prompts: list[str] = []

    def fake_invoke(prompt, schema):
        captured_prompts.append(prompt)
        assert schema is _AssistantLlmOutput
        return _AssistantLlmOutput(
            answer="Follow the fire escalation SOP and evacuate.",
            incident_ids=[],
            sources=["fire-sop.md"],
            insufficient_data=False,
        )

    monkeypatch.setattr(service, "_invoke", fake_invoke)

    answer = service.answer(
        "What should we do?",
        history=[{"role": "user", "content": "Visible fire flames confirmed on camera 1"}],
    )

    assert "Visible fire flames confirmed" in captured_prompts[0]
    assert answer.sources == ["fire-sop.md"]
    assert len(answer.citations) >= 1
    assert answer.citations[0].source == "fire-sop.md"
    assert "evacuate" in answer.citations[0].excerpt.lower()

    fr_prompt = _report_prompt({"id": "1", "label": "fire"}, [], language="fr")
    assert "French" in fr_prompt
