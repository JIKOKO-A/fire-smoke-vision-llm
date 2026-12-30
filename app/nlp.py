import copy
import json
import math
import re
import threading
import unicodedata
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, Field, ValidationError

from app.config import Settings
from app.repository import IncidentRepository


class IncidentReport(BaseModel):
    title: str = Field(min_length=1)
    summary: str = Field(min_length=1)
    observed_facts: list[str]
    limitations: list[str]
    safety_note: str = Field(min_length=1)
    sources: list[str]


class CitationExcerpt(BaseModel):
    source: str
    excerpt: str


class _AssistantLlmOutput(BaseModel):
    answer: str = Field(min_length=1)
    incident_ids: list[str]
    sources: list[str]
    insufficient_data: bool


class AssistantAnswer(BaseModel):
    answer: str = Field(min_length=1)
    incident_ids: list[str]
    sources: list[str]
    insufficient_data: bool
    citations: list[CitationExcerpt] = Field(default_factory=list)


class PeriodicReportNarrative(BaseModel):
    summary: str
    highlights: list[str]
    limitations: list[str]
    sources: list[str]


class PeriodicReportResult(BaseModel):
    report_id: str
    period_start: str
    period_end: str
    total_incidents: int
    observed_events: int
    fire_incidents: int
    smoke_incidents: int
    summary: str
    highlights: list[str]
    limitations: list[str]
    incident_ids: list[str]
    sources: list[str]


class SafetyRetriever:
    """Okapi BM25 retriever over local Markdown safety documents."""

    def __init__(
        self,
        documents_dir: Path,
        chunk_chars: int = 900,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self._documents_dir = documents_dir
        self._chunk_chars = chunk_chars
        self._k1 = k1
        self._b = b

    def retrieve(self, query: str, limit: int = 4) -> list[dict[str, str]]:
        chunks: list[dict[str, str]] = []
        if not self._documents_dir.is_dir():
            return chunks
        for path in sorted(self._documents_dir.glob("*.md")):
            text = path.read_text(encoding="utf-8")
            title = ""
            for line in text.splitlines():
                stripped = line.strip()
                if stripped.startswith("# "):
                    title = stripped.lstrip("# ").strip()
                    break
            pending_headings: list[str] = []
            for paragraph in re.split(r"\n\s*\n", text):
                clean = paragraph.strip()
                if not clean:
                    continue
                if "\n" not in clean and clean.startswith("#"):
                    pending_headings.append(clean)
                    continue
                if pending_headings:
                    clean = "\n".join([*pending_headings, clean])
                    pending_headings = []
                while len(clean) > self._chunk_chars:
                    split_at = clean.rfind(" ", 0, self._chunk_chars)
                    split_at = split_at if split_at > 0 else self._chunk_chars
                    chunks.append(
                        {"source": path.name, "title": title, "text": clean[:split_at].strip()}
                    )
                    clean = clean[split_at:].strip()
                chunks.append({"source": path.name, "title": title, "text": clean})
            if pending_headings and not any(c["source"] == path.name for c in chunks):
                chunks.append(
                    {"source": path.name, "title": title, "text": "\n".join(pending_headings)}
                )

        if not chunks:
            return []

        query_terms = _terms(query)
        if not query_terms:
            return []

        tokenized_docs = [
            _terms(f"{chunk['title']} {chunk['text']} {chunk['source']}") for chunk in chunks
        ]
        doc_count = len(tokenized_docs)
        avg_dl = sum(len(doc) for doc in tokenized_docs) / max(1, doc_count)
        doc_freqs: Counter[str] = Counter()
        for doc in tokenized_docs:
            for token in set(doc):
                doc_freqs[token] += 1

        scored: list[tuple[float, int, dict[str, str]]] = []
        unique_query = list(dict.fromkeys(query_terms))
        for idx, (chunk, doc_tokens) in enumerate(zip(chunks, tokenized_docs, strict=True)):
            tf_counts = Counter(doc_tokens)
            dl = len(doc_tokens)
            score = 0.0
            for term in unique_query:
                tf = tf_counts.get(term, 0)
                if tf == 0:
                    continue
                df = doc_freqs[term]
                idf = math.log(1.0 + (doc_count - df + 0.5) / (df + 0.5))
                denom = tf + self._k1 * (1.0 - self._b + self._b * (dl / max(1.0, avg_dl)))
                score += idf * ((tf * (self._k1 + 1.0)) / max(1e-9, denom))
            if score > 0.0:
                scored.append((score, -idx, {"source": chunk["source"], "text": chunk["text"]}))

        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [item[2] for item in scored[:limit]]


class IncidentNlpService:
    def __init__(
        self,
        settings: Settings,
        repository: IncidentRepository,
        retriever: SafetyRetriever | None = None,
    ) -> None:
        self._settings = settings
        self._repository = repository
        self._retriever = retriever or SafetyRetriever(settings.safety_documents_dir)
        self._local = threading.local()

    @contextmanager
    def _schema_context(
        self,
        output_schema: type[BaseModel],
        *,
        allowed_sources: set[str] | None = None,
        allowed_incident_ids: set[str] | None = None,
    ) -> Iterator[None]:
        previous = getattr(self._local, "schema", None)
        self._local.schema = _constrained_schema(
            output_schema,
            allowed_sources=allowed_sources,
            allowed_incident_ids=allowed_incident_ids,
        )
        try:
            yield
        finally:
            self._local.schema = previous

    def generate(self, incident_id: str, *, language: str = "en") -> None:
        incident = self._repository.get_incident(incident_id)
        if incident is None:
            raise ValueError(f"Incident not found: {incident_id}")
        self._repository.save_report(incident_id, "generating")
        try:
            passages = self._retriever.retrieve(
                f"{incident['label']} fire smoke incident response safety"
            )
            allowed_sources = {passage["source"] for passage in passages}
            with self._schema_context(IncidentReport, allowed_sources=allowed_sources):
                result = self._invoke(
                    _report_prompt(incident, passages, language=language),
                    IncidentReport,
                )
            if not set(result.sources).issubset(allowed_sources):
                raise ValueError("Report referenced an unavailable safety document")
            self._repository.save_report(
                incident_id,
                "ready",
                content=result.model_dump_json(),
            )
        except (
            httpx.HTTPError,
            OSError,
            RuntimeError,
            ValueError,
            ValidationError,
        ) as exc:
            self._repository.save_report(incident_id, "failed", error=str(exc))
            raise

    def answer(
        self,
        question: str,
        *,
        history: list[dict[str, str]] | None = None,
    ) -> AssistantAnswer:
        clean_history = _sanitize_history(history)
        incidents = self._repository.search_incidents(question, limit=100)
        if re.search(r"\b(how many|count|number of|combien|nombre)\b", question, re.IGNORECASE):
            count = self._repository.count_incidents(question)
            is_french = bool(
                re.search(r"\b(combien|nombre|fum[eé]e|feu)\b", question, re.IGNORECASE)
            )
            text = (
                f"{count} incident(s) correspondent aux filtres demandés."
                if is_french
                else f"{count} incident(s) matched the requested filters."
            )
            return AssistantAnswer(
                answer=text,
                incident_ids=[row["id"] for row in incidents[:20]],
                sources=[],
                insufficient_data=count == 0,
                citations=[],
            )
        retrieval_query = question
        if clean_history and len(question.split()) <= 7:
            prior_user = [turn["content"] for turn in clean_history if turn["role"] == "user"]
            if prior_user:
                retrieval_query = f"{prior_user[-1]} {question}"
        passages = self._retriever.retrieve(retrieval_query)
        allowed_ids = {row["id"] for row in incidents}
        allowed_sources = {passage["source"] for passage in passages}
        with self._schema_context(
            _AssistantLlmOutput,
            allowed_sources=allowed_sources,
            allowed_incident_ids=allowed_ids,
        ):
            output = self._invoke(
                _assistant_prompt(question, incidents, passages, history=clean_history),
                _AssistantLlmOutput,
            )
        if not set(output.incident_ids).issubset(allowed_ids):
            raise ValueError(
                "Assistant response referenced an incident outside the retrieved results"
            )
        if not set(output.sources).issubset(allowed_sources):
            raise ValueError("Assistant response referenced an unavailable safety document")
        cited_set = set(output.sources)
        citations = [
            CitationExcerpt(source=p["source"], excerpt=p["text"][:320])
            for p in passages
            if p["source"] in cited_set
        ]
        return AssistantAnswer(
            answer=output.answer,
            incident_ids=output.incident_ids,
            sources=output.sources,
            insufficient_data=output.insufficient_data,
            citations=citations,
        )

    def generate_periodic_report(
        self,
        report_id: str,
        period_start: datetime,
        period_end: datetime,
        *,
        language: str = "en",
    ) -> PeriodicReportResult:
        report_record = self._repository.get_periodic_report(report_id)
        if report_record is None:
            raise ValueError(f"Periodic report not found: {report_id}")
        self._repository.save_periodic_report(report_id, "generating")
        try:
            incidents = self._repository.get_incidents_between(period_start, period_end)
            detection_labels = [
                {detection["label"] for detection in incident["detections"]}
                for incident in incidents
            ]
            fire_count = sum("fire" in labels for labels in detection_labels)
            smoke_count = sum("smoke" in labels for labels in detection_labels)
            observed_events = sum(incident["occurrence_count"] for incident in incidents)
            passages = self._retriever.retrieve("fire smoke incident safety emergency")
            allowed_sources = {passage["source"] for passage in passages}
            with self._schema_context(PeriodicReportNarrative, allowed_sources=allowed_sources):
                narrative = self._invoke(
                    _periodic_prompt(
                        period_start,
                        period_end,
                        len(incidents),
                        observed_events,
                        fire_count,
                        smoke_count,
                        incidents[:25],
                        passages,
                        language=language,
                    ),
                    PeriodicReportNarrative,
                )
            if not set(narrative.sources).issubset(allowed_sources):
                raise ValueError("Report referenced an unavailable safety document")
            result = PeriodicReportResult(
                report_id=report_id,
                period_start=period_start.isoformat(),
                period_end=period_end.isoformat(),
                total_incidents=len(incidents),
                observed_events=observed_events,
                fire_incidents=fire_count,
                smoke_incidents=smoke_count,
                summary=narrative.summary,
                highlights=narrative.highlights,
                limitations=narrative.limitations,
                incident_ids=[incident["id"] for incident in incidents],
                sources=narrative.sources,
            )
            self._repository.save_periodic_report(
                report_id,
                "ready",
                content=result.model_dump_json(),
            )
            return result
        except (
            httpx.HTTPError,
            OSError,
            RuntimeError,
            ValueError,
            ValidationError,
        ) as exc:
            self._repository.save_periodic_report(report_id, "failed", error=str(exc))
            raise

    def _invoke(self, prompt: str, output_schema: type[BaseModel]) -> Any:
        try:
            from langchain_core.output_parsers import StrOutputParser
            from langchain_core.prompts import PromptTemplate
            from langchain_ollama import ChatOllama
        except ImportError as exc:
            raise RuntimeError(
                "GenAI dependencies are missing; install the project with the [genai] extra"
            ) from exc

        schema = getattr(self._local, "schema", None) or output_schema.model_json_schema()
        chain = (
            PromptTemplate.from_template("{prompt}")
            | ChatOllama(
                model=self._settings.ollama_model,
                base_url=self._settings.ollama_base_url,
                temperature=0,
                format=schema,
            )
            | StrOutputParser()
        )
        raw = chain.invoke({"prompt": prompt})
        return output_schema.model_validate_json(_json_object(raw))


def _language_instruction(language: str) -> str:
    if language.strip().lower() == "fr":
        return (
            "Write all narrative text fields in French (français). "
            "Keep JSON field names and allowed safety source filenames exact. "
        )
    return "Write all narrative text fields in English. "


def _sanitize_history(history: list[dict[str, str]] | None) -> list[dict[str, str]]:
    if not history:
        return []
    cleaned: list[dict[str, str]] = []
    for turn in history[-6:]:
        role = str(turn.get("role", "")).strip().lower()
        content = str(turn.get("content", "")).strip()
        if role in {"user", "assistant"} and content:
            cleaned.append({"role": role, "content": content[:400]})
    return cleaned


def _report_prompt(
    incident: dict[str, Any],
    passages: list[dict[str, str]],
    *,
    language: str = "en",
) -> str:
    allowed_sources = sorted({passage["source"] for passage in passages})
    return (
        "Create a concise incident report as JSON with keys title, summary, observed_facts, "
        "limitations, safety_note, sources. Use only the incident record and retrieved passages. "
        f"{_language_instruction(language)}"
        "The sources field may contain only exact filenames from the allowed safety source list; "
        "use an empty list if no safety source is used. "
        "Do not infer a cause, temperature, people present, damage, or real-world emergency. "
        "If a fact is missing, state that it was not recorded. This is an experimental detector, "
        "not a certified alarm. Return valid JSON only.\n"
        f"Allowed safety source filenames: {json.dumps(allowed_sources)}\n"
        f"Incident record: {json.dumps(incident, default=str)}\n"
        f"Retrieved safety passages: {json.dumps(passages)}"
    )


def _assistant_prompt(
    question: str,
    incidents: list[dict[str, Any]],
    passages: list[dict[str, str]],
    *,
    history: list[dict[str, str]] | None = None,
) -> str:
    allowed_incident_ids = sorted({incident["id"] for incident in incidents})
    allowed_sources = sorted({passage["source"] for passage in passages})
    history_block = (
        f"Recent conversation turns: {json.dumps(history, ensure_ascii=False)}\n" if history else ""
    )
    return (
        "Answer the operator using only the supplied incident records and safety passages. "
        "Return JSON with keys answer, incident_ids, sources, insufficient_data. Do not invent "
        "incidents, procedures, or facts. incident_ids must contain only exact IDs from the "
        "allowed incident list; sources must contain only exact filenames from the allowed safety "
        "source list. Use an empty list if none apply. If the records cannot answer the question, "
        "say so and set insufficient_data to true. Respond in the same language as the operator's "
        "question (English or French). This prototype is not an emergency service.\n"
        f"{history_block}"
        f"Question: {question}\n"
        f"Allowed incident IDs: {json.dumps(allowed_incident_ids)}\n"
        f"Allowed safety source filenames: {json.dumps(allowed_sources)}\n"
        f"Incident records: {json.dumps(incidents, default=str)}\n"
        f"Retrieved safety passages: {json.dumps(passages)}"
    )


def _periodic_prompt(
    period_start: datetime,
    period_end: datetime,
    total_incidents: int,
    observed_events: int,
    fire_incidents: int,
    smoke_incidents: int,
    incidents: list[dict[str, Any]],
    passages: list[dict[str, str]],
    *,
    language: str = "en",
) -> str:
    facts = {
        "period_start": period_start.isoformat(),
        "period_end": period_end.isoformat(),
        "total_incidents": total_incidents,
        "observed_events": observed_events,
        "fire_incidents": fire_incidents,
        "smoke_incidents": smoke_incidents,
        "sample_incidents": [
            {
                "id": incident["id"],
                "camera_id": incident["camera_id"],
                "occurred_at": incident["occurred_at"],
                "detections": incident["detections"],
            }
            for incident in incidents
        ],
    }
    allowed_sources = sorted({passage["source"] for passage in passages})
    return (
        "Write a concise periodic surveillance summary as JSON with keys summary, highlights, "
        "limitations, sources. Use only these aggregate facts, sample incident records, and "
        f"retrieved safety passages. {_language_instruction(language)}"
        "The sources field may contain only exact filenames from the "
        "allowed safety source list; use an empty list if no safety source is used. Never "
        "infer cause, damage, occupancy, temperature, or danger, and never claim that a scene "
        "is safe or that no emergency exists; only summarize recorded detections and note that "
        "human verification is required. "
        "Do not change any counts. State that this is an experimental prototype, not a certified "
        "alarm. Return valid JSON only.\n"
        f"Recorded facts: {json.dumps(facts)}\n"
        f"Allowed safety source filenames: {json.dumps(allowed_sources)}\n"
        f"Retrieved safety passages: {json.dumps(passages)}"
    )


def _json_object(text: str) -> str:
    candidate = text.strip()
    if candidate.startswith("```"):
        candidate = re.sub(r"^```(?:json)?\s*|\s*```$", "", candidate, flags=re.IGNORECASE)
    start, end = candidate.find("{"), candidate.rfind("}")
    if start < 0 or end < start:
        raise ValueError("LLM response did not contain a JSON object")
    return candidate[start : end + 1]


def _constrained_schema(
    output_schema: type[BaseModel],
    *,
    allowed_sources: set[str] | None = None,
    allowed_incident_ids: set[str] | None = None,
) -> dict[str, Any]:
    schema = copy.deepcopy(output_schema.model_json_schema())
    properties = schema.get("properties", {})
    if allowed_sources is not None and "sources" in properties:
        if allowed_sources:
            properties["sources"]["items"] = {
                "type": "string",
                "enum": sorted(allowed_sources),
            }
        else:
            properties["sources"]["maxItems"] = 0
    if allowed_incident_ids is not None and "incident_ids" in properties:
        if allowed_incident_ids:
            properties["incident_ids"]["items"] = {
                "type": "string",
                "enum": sorted(allowed_incident_ids),
            }
        else:
            properties["incident_ids"]["maxItems"] = 0
    return schema


_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "are",
        "was",
        "were",
        "what",
        "when",
        "where",
        "how",
        "should",
        "can",
        "does",
        "not",
        "you",
        "your",
        "les",
        "des",
        "une",
        "pour",
        "dans",
        "avec",
        "que",
        "qui",
        "quoi",
        "comment",
        "quand",
        "est",
        "sont",
        "pas",
        "sur",
        "par",
    }
)


def _terms(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFKD", text.lower())
    ascii_text = "".join(ch for ch in normalized if not unicodedata.combining(ch))
    tokens = [term for term in re.findall(r"[a-z0-9]+", ascii_text) if len(term) > 2]
    filtered = [term for term in tokens if term not in _STOPWORDS]
    return filtered or tokens
