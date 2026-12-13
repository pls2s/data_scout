from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass, field
from typing import Any

SUPPORTED_MODES = {"quick", "standard", "deep"}
SUPPORTED_TOOLS = {"crossref", "datacite"}
MAX_ITERATIONS = 3
THAI_RE = re.compile(r"[\u0E00-\u0E7F]")
YEAR_RE = re.compile(r"(19|20)\d{2}")


try:
    from .schemas import load as load_payload, request as build_request, summarize as schema_summarize
except Exception:
    def load_payload(raw: Any) -> dict[str, Any] | None:
        if raw is None:
            return None
        if isinstance(raw, str):
            raw = raw.strip()
            if not raw:
                return None
            try:
                data = json.loads(raw)
            except Exception:
                return None
            return data if isinstance(data, dict) else None
        return raw if isinstance(raw, dict) else None

    def build_request(payload: dict[str, Any]) -> dict[str, str]:
        question = _text(payload.get("question") or payload.get("query") or payload.get("research_question"))
        tool = _choose_tool(question, _mode(payload.get("mode")))
        return {"tool": tool, "query": question}

    def schema_summarize(items: Any) -> dict[str, int]:
        keep, rejected = _collect(items)
        return {"records": len(keep), "rejected": len(rejected), "duplicates": sum(1 for r in rejected if r.rejected_reason == "duplicate_url")}


@dataclass
class Record:
    title: str = ""
    url: str = ""
    year: str = ""
    source: str = ""
    raw: dict[str, Any] = field(default_factory=dict)
    rejected_reason: str | None = None


@dataclass
class State:
    question: str = ""
    tool: str = ""
    query: str = ""
    mode: str = "standard"
    iteration: int = 0
    records: list[Record] = field(default_factory=list)
    rejected: list[Record] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def _text(value: Any) -> str:
    if value is None:
        return ""
    return value.strip() if isinstance(value, str) else str(value).strip()


def _mode(value: Any) -> str:
    current = _text(value).lower() or "standard"
    return current if current in SUPPORTED_MODES else "standard"


def _tool(value: Any) -> str:
    current = _text(value).lower()
    return current if current in SUPPORTED_TOOLS else ""


def _choose_tool(question: str, mode: str) -> str:
    if mode == "deep":
        return "crossref"
    q = question.lower()
    if THAI_RE.search(question) or any(token in q for token in ("สถิติ", "statistics", "statistic", "dataset", "data")):
        return "datacite"
    return "crossref"


def _year(value: Any) -> str:
    if value is None or isinstance(value, bool):
        return ""
    if isinstance(value, int):
        return str(value)
    text = _text(value)
    m = YEAR_RE.search(text)
    return m.group(0) if m else text


def _parse_json(raw: str) -> dict[str, Any] | None:
    try:
        data = json.loads(raw)
    except Exception:
        return None
    return data if isinstance(data, dict) else None


def _record(item: Any) -> Record:
    if not isinstance(item, dict):
        return Record(raw={"value": item}, rejected_reason="non_mapping")
    return Record(
        title=_text(item.get("title")),
        url=_text(item.get("url")),
        year=_year(item.get("year")),
        source=_text(item.get("source")),
        raw=dict(item),
    )


def _collect(items: Any) -> tuple[list[Record], list[Record]]:
    rows = items if isinstance(items, list) else []
    keep: list[Record] = []
    rejected: list[Record] = []
    seen: set[str] = set()
    for item in rows:
        rec = _record(item)
        if rec.rejected_reason:
            rejected.append(rec)
            continue
        if not rec.url:
            rec.rejected_reason = "missing_url"
            rejected.append(rec)
            continue
        key = rec.url.lower()
        if key in seen:
            rec.rejected_reason = "duplicate_url"
            rejected.append(rec)
            continue
        seen.add(key)
        keep.append(rec)
    return keep, rejected


def _state_from(payload: dict[str, Any]) -> State:
    state_payload = payload.get("state") if isinstance(payload.get("state"), dict) else payload
    mode = _mode(state_payload.get("mode"))
    tool = _tool(state_payload.get("tool"))
    try:
        iteration = int(state_payload.get("iteration", 0))
    except Exception:
        iteration = 0
    notes = state_payload.get("notes") if isinstance(state_payload.get("notes"), list) else []
    return State(
        question=_text(state_payload.get("question") or state_payload.get("research_question") or state_payload.get("query")),
        tool=tool,
        query=_text(state_payload.get("query") or state_payload.get("question") or state_payload.get("research_question")),
        mode=mode,
        iteration=max(0, min(iteration, MAX_ITERATIONS)),
        notes=[_text(x) for x in notes if _text(x)],
    )


def _references(records: list[Record]) -> list[str]:
    return [f"- {r.title or 'Untitled'} — {r.url}" for r in records] or ["- None."]


def _comparison(records: list[Record]) -> list[str]:
    if len(records) < 2:
        return ["- No sources available for comparison."]
    ordered = sorted(records, key=lambda r: (r.title.lower(), r.year, r.url))
    a, b = ordered[:2]
    return [f"- {a.title or 'Untitled'} ({a.year or 'year unavailable'}) vs {b.title or 'Untitled'} ({b.year or 'year unavailable'})"]


def _report(state: State) -> str:
    total = len(state.records) + len(state.rejected)
    dupes = sum(1 for r in state.rejected if r.rejected_reason == "duplicate_url")
    if not state.records:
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
    findings = [f"- {len(state.records)} unique results were available for review."]
    if dupes:
        findings.append(f"- {dupes} duplicate record was rejected." if dupes == 1 else f"- {dupes} duplicate records were rejected.")
    return "\n".join([
        "# Research Title",
        "",
        "## Executive Summary",
        f"Verified observations only: {len(state.records)} unique sources retained after duplicate URL removal.",
        "",
        "## Research Objectives",
        "- Summarize supplied evidence.",
        "- Remove duplicate records while preserving provenance.",
        "",
        "## Methodology",
        "- Deterministic normalization of result records.",
        "- Duplicate URLs treated as rejected records.",
        "- No invented scores or citations.",
        "",
        "## Key Findings",
        *findings,
        "",
        "## Data Analysis",
        f"- Records processed: {total}",
        f"- Unique records: {len(state.records)}",
        f"- Rejected records: {len(state.rejected)}",
        "",
        "## Source Comparison",
        *_comparison(state.records),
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
        *_references(state.records),
    ])


def _process(payload: dict[str, Any]) -> str:
    state = _state_from(payload)
    items = payload.get("results")
    if items is None and isinstance(payload.get("state"), dict):
        items = payload["state"].get("results")
    state.records, state.rejected = _collect(items)
    return _report(state)


def main() -> int:
    raw = sys.stdin.read().strip()
    if not raw:
        sys.stdout.write(json.dumps({"error": "empty_input"}, ensure_ascii=False, separators=(",", ":")))
        return 0
    payload = load_payload(raw)
    if not isinstance(payload, dict):
        sys.stdout.write(json.dumps({"error": "invalid_json"}, ensure_ascii=False, separators=(",", ":")))
        return 0
    if "results" not in payload and any(k in payload for k in ("question", "research_question", "query")):
        sys.stdout.write(json.dumps(build_request(payload), ensure_ascii=False, separators=(",", ":")))
        return 0
    sys.stdout.write(_process(payload))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
