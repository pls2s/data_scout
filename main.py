from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass, field
from typing import Any

SUPPORTED_MODES = {"quick", "standard", "deep"}
SUPPORTED_TOOLS = {"crossref", "datacite"}
MAX_ITERATIONS = 3


@dataclass
class ResearchRecord:
    title: str = ""
    url: str = ""
    year: str = ""
    source: str = ""
    raw: dict[str, Any] = field(default_factory=dict)
    rejected_reason: str | None = None


@dataclass
class ResearchState:
    question: str = ""
    tool: str | None = None
    query: str = ""
    mode: str = "standard"
    iteration: int = 0
    records: list[ResearchRecord] = field(default_factory=list)
    rejected: list[ResearchRecord] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def _read_stdin() -> str:
    return sys.stdin.read()


def _safe_json_loads(text: str) -> Any:
    try:
        return json.loads(text)
    except Exception:
        return None


def _is_mapping(value: Any) -> bool:
    return isinstance(value, dict)


def _normalize_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    return str(value).strip()


def _normalize_year(value: Any) -> str:
    if value is None or isinstance(value, bool):
        return ""
    if isinstance(value, int):
        return str(value)
    text = _normalize_text(value)
    m = re.search(r"(19|20)\d{2}", text)
    return m.group(0) if m else text


def _choose_tool(question: str, mode: str) -> str:
    q = question.lower()
    if mode == "deep":
        return "crossref"
    if any(token in q for token in ("สถิติ", "statistic", "statistics", "dataset", "ข้อมูล")):
        return "datacite"
    if re.search(r"[\u0E00-\u0E7F]", question):
        return "datacite"
    return "crossref"


def _build_tool_request(question: str, mode: str) -> dict[str, str]:
    return {"tool": _choose_tool(question, mode), "query": question}


def _coerce_state(payload: dict[str, Any]) -> ResearchState:
    question = _normalize_text(payload.get("question") or payload.get("query") or payload.get("research_question"))
    tool = _normalize_text(payload.get("tool")) or None
    query = _normalize_text(payload.get("query") or question)
    mode = _normalize_text(payload.get("mode") or "standard").lower()
    if mode not in SUPPORTED_MODES:
        mode = "standard"
    try:
        iteration = int(payload.get("iteration", 0))
    except Exception:
        iteration = 0
    return ResearchState(question=question, tool=tool, query=query, mode=mode, iteration=max(0, min(iteration, MAX_ITERATIONS)))


def _record_from_item(item: Any) -> ResearchRecord:
    if not _is_mapping(item):
        return ResearchRecord(rejected_reason="non_mapping", raw={"value": item})
    return ResearchRecord(
        title=_normalize_text(item.get("title")),
        url=_normalize_text(item.get("url")),
        year=_normalize_year(item.get("year")),
        source=_normalize_text(item.get("source")),
        raw=dict(item),
    )


def _deduplicate(records: list[ResearchRecord]) -> tuple[list[ResearchRecord], list[ResearchRecord]]:
    seen: set[str] = set()
    unique: list[ResearchRecord] = []
    rejected: list[ResearchRecord] = []
    for record in records:
        if record.rejected_reason:
            rejected.append(record)
            continue
        if not record.url:
            record.rejected_reason = "missing_url"
            rejected.append(record)
            continue
        key = record.url.strip().lower()
        if key in seen:
            record.rejected_reason = "duplicate_url"
            rejected.append(record)
            continue
        seen.add(key)
        unique.append(record)
    return unique, rejected


def _report_title(_: ResearchState) -> str:
    return "Research Title"


def _source_comparison(records: list[ResearchRecord]) -> list[str]:
    if len(records) < 2:
        return ["No sources available for comparison."]
    ordered = sorted(records, key=lambda r: (r.title.lower(), r.year, r.url))
    return [f"{ordered[0].title or 'Untitled'} ({ordered[0].year or 'year unavailable'}) vs {ordered[1].title or 'Untitled'} ({ordered[1].year or 'year unavailable'})"]


def _render_report(state: ResearchState) -> str:
    unique = state.records
    rejected = state.rejected
    if not unique:
        return "\n".join([
            "# Research Title",
            "",
            "## Executive Summary",
            "Missing data: no search results were supplied.",
            "",
            "## Research Objectives",
            "- Determine whether the supplied evidence supports the research question.",
            "",
            "## Methodology",
            "- Deterministic offline processing of provided JSON results.",
            "- Duplicate removal, provenance preservation, and evidence-gap checks.",
            "",
            "## Key Findings",
            "- No findings can be verified from empty results.",
            "",
            "## Data Analysis",
            "- Records processed: 0",
            "- Rejected records: 0",
            "",
            "## Source Comparison",
            "- No sources available for comparison.",
            "",
            "## Evidence Quality",
            "- Evidence insufficient.",
            "",
            "## Limitations",
            "- Missing search results.",
            "- No live search is performed in this environment.",
            "",
            "## Recommendations",
            "- Supply source results or resubmit with offline fixtures.",
            "",
            "## References",
            "- None.",
        ])
    dupes = sum(1 for r in rejected if r.rejected_reason == "duplicate_url")
    findings = [f"- {len(unique)} unique results were available for review."]
    if dupes:
        findings.append(f"- {dupes} duplicate record was rejected." if dupes == 1 else f"- {dupes} duplicate records were rejected.")
    references = [f"- {rec.title or 'Untitled'} — {rec.url}" for rec in unique]
    if not references:
        references = ["- None."]
    return "\n".join([
        "# Research Title",
        "",
        "## Executive Summary",
        f"Verified observations only: {len(unique)} unique sources retained after duplicate URL removal.",
        "",
        "## Research Objectives",
        "- Summarize supplied evidence.",
        "- Remove duplicate records while preserving provenance.",
        "",
        "## Methodology",
        "- Deterministic offline processing of provided JSON results.",
        "- Duplicate removal, provenance preservation, and evidence-gap checks.",
        "- No invented scores or citations.",
        "",
        "## Key Findings",
        *findings,
        "",
        "## Data Analysis",
        f"- Records processed: {len(unique) + len(rejected)}",
        f"- Unique records: {len(unique)}",
        f"- Rejected records: {len(rejected)}",
        "",
        "## Source Comparison",
        *[f"- {item}" for item in _source_comparison(unique)],
        "",
        "## Evidence Quality",
        "- Moderate: source metadata only; full-text evidence unavailable.",
        "",
        "## Limitations",
        "- No abstract or full-text content supplied.",
        "- Metadata alone is not treated as full evidence.",
        "",
        "## Recommendations",
        "- Provide full-text or richer metadata for deeper analysis.",
        "",
        "## References",
        *references,
    ])


def _process_payload(payload: dict[str, Any]) -> str:
    state = _coerce_state(payload)
    items = payload.get("results")
    if items is None and _is_mapping(payload.get("state")):
        nested = payload["state"]
        state = _coerce_state(nested)
        items = nested.get("results")
    if not isinstance(items, list):
        items = []
    records = [_record_from_item(item) for item in items]
    unique, rejected = _deduplicate(records)
    state.records = unique
    state.rejected = rejected
    return _render_report(state)


def main() -> int:
    raw = _read_stdin().strip()
    if not raw:
        sys.stdout.write(json.dumps({"error": "empty_input"}, ensure_ascii=False, separators=(",", ":")))
        return 0
    payload = _safe_json_loads(raw)
    if not _is_mapping(payload):
        sys.stdout.write(json.dumps({"error": "invalid_json"}, ensure_ascii=False, separators=(",", ":")))
        return 0
    if "results" not in payload and any(k in payload for k in ("question", "research_question", "query")):
        question = _normalize_text(payload.get("question") or payload.get("research_question") or payload.get("query"))
        mode = _normalize_text(payload.get("mode") or "standard").lower()
        if mode not in SUPPORTED_MODES:
            mode = "standard"
        sys.stdout.write(json.dumps(_build_tool_request(question, mode), ensure_ascii=False, separators=(",", ":")))
        return 0
    sys.stdout.write(_process_payload(payload))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
