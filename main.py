from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass, field
from typing import Any, Iterable

try:
    import numpy as np  # type: ignore
except Exception:  # pragma: no cover - dependency availability is environment-specific
    np = None  # type: ignore

try:
    import pandas as pd  # type: ignore
except Exception:  # pragma: no cover - dependency availability is environment-specific
    pd = None  # type: ignore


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
    if value is None:
        return ""
    if isinstance(value, bool):
        return ""
    if isinstance(value, (int, np.integer if np is not None else int)):
        return str(int(value))
    text = _normalize_text(value)
    match = re.search(r"(19|20)\d{2}", text)
    return match.group(0) if match else text



def _choose_tool(question: str, mode: str) -> str:
    q = question.lower()
    if mode == "deep":
        return "crossref"
    if any(token in q for token in ["สถิติ", "statistic", "statistics", "dataset", "ข้อมูล"]):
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
    iteration = payload.get("iteration", 0)
    try:
        iteration = int(iteration)
    except Exception:
        iteration = 0
    iteration = max(0, min(iteration, MAX_ITERATIONS))
    state = ResearchState(question=question, tool=tool, query=query, mode=mode, iteration=iteration)
    return state



def _record_from_item(item: Any) -> ResearchRecord:
    if not _is_mapping(item):
        return ResearchRecord(rejected_reason="non_mapping", raw={"value": item})
    title = _normalize_text(item.get("title"))
    url = _normalize_text(item.get("url"))
    year = _normalize_year(item.get("year"))
    source = _normalize_text(item.get("source"))
    return ResearchRecord(title=title, url=url, year=year, source=source, raw=dict(item))



def _deduplicate(records: Iterable[ResearchRecord]) -> tuple[list[ResearchRecord], list[ResearchRecord]]:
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



def _describe_statistics(records: list[ResearchRecord]) -> dict[str, Any]:
    years: list[int] = []
    for rec in records:
        try:
            if rec.year:
                years.append(int(re.search(r"\d{4}", rec.year).group(0)))
        except Exception:
            continue
    stats: dict[str, Any] = {"count": len(records)}
    if years:
        if pd is not None:
            series = pd.Series(years, dtype="int64")
            stats.update(
                {
                    "year_min": int(series.min()),
                    "year_max": int(series.max()),
                    "year_mean": float(series.mean()),
                    "year_median": float(series.median()),
                }
            )
        else:
            stats.update(
                {
                    "year_min": min(years),
                    "year_max": max(years),
                    "year_mean": float(sum(years) / len(years)),
                    "year_median": float(sorted(years)[len(years) // 2]),
                }
            )
    return stats



def _evidence_quality(records: list[ResearchRecord]) -> str:
    if not records:
        return "Evidence insufficient."
    if all(not rec.title for rec in records):
        return "Low: metadata is incomplete; titles missing."
    if any(not rec.year for rec in records):
        return "Moderate: source metadata only; full-text evidence unavailable."
    return "Moderate: source metadata only; full-text evidence unavailable."



def _source_comparison(records: list[ResearchRecord]) -> list[str]:
    if len(records) < 2:
        return ["Not enough unique sources for comparison."]
    ordered = sorted(records, key=lambda r: (r.title.lower(), r.year, r.url))
    return [f"{ordered[i].title or 'Untitled'} ({ordered[i].year or 'year unavailable'}) vs {ordered[i + 1].title or 'Untitled'} ({ordered[i + 1].year or 'year unavailable'})" for i in range(min(len(ordered) - 1, 3))]



def _report_title(question: str) -> str:
    return question.strip() if question.strip() else "Research Title"



def _render_report(state: ResearchState) -> str:
    unique = state.records
    rejected = state.rejected
    stats = _describe_statistics(unique)
    if not unique:
        executive = "Missing data: no search results were supplied."
        findings = ["No findings can be verified from empty results."]
        refs = ["None."]
        quality = "Evidence insufficient."
    else:
        executive = f"Verified observations only: {len(unique)} unique sources retained after duplicate URL removal."
        findings = [f"{len(unique)} unique results were available for review."]
        if rejected:
            dupes = sum(1 for r in rejected if r.rejected_reason == "duplicate_url")
            if dupes:
                findings.append(f"{dupes} duplicate record was rejected." if dupes == 1 else f"{dupes} duplicate records were rejected.")
        refs = [f"{rec.title or 'Untitled'} — {rec.url}" for rec in unique]
        quality = _evidence_quality(unique)

    source_comparison = _source_comparison(unique)
    methodology = [
        "Deterministic offline processing of provided JSON results.",
        "Duplicate removal, provenance preservation, and evidence-gap checks.",
        "No invented scores or citations.",
    ]
    if state.question:
        objectives = ["Summarize supplied evidence.", "Remove duplicate records while preserving provenance."]
    else:
        objectives = ["Determine whether the supplied evidence supports the research question."]
    limit_note = "No live search is performed in this environment."
    if state.iteration >= MAX_ITERATIONS:
        state.notes.append("Maximum research iterations reached.")

    lines = [
        f"# { _report_title(state.question) }".replace("  ", " "),
        "",
        "## Executive Summary",
        executive,
        "",
        "## Research Objectives",
        *[f"- {item}" for item in objectives],
        "",
        "## Methodology",
        *[f"- {item}" for item in methodology],
        "",
        "## Key Findings",
        *[f"- {item}" for item in findings],
        "",
        "## Data Analysis",
        f"- Records processed: {len(unique) + len(rejected)}",
        f"- Unique records: {len(unique)}",
        f"- Rejected records: {len(rejected)}",
    ]
    if stats.get("year_min") is not None:
        lines.extend([
            f"- Year range: {stats['year_min']}–{stats['year_max']}",
            f"- Mean year: {stats['year_mean']:.2f}",
        ])
    lines.extend([
        "",
        "## Source Comparison",
        *[f"- {item}" for item in source_comparison],
        "",
        "## Evidence Quality",
        f"- {quality}",
        "",
        "## Limitations",
        "- No abstract or full-text content supplied.",
        "- Metadata alone is not treated as full evidence.",
        f"- {limit_note}",
    ])
    if not unique:
        lines[lines.index("## Limitations") + 1] = "- Missing search results."
        lines.append("- Supply source results or resubmit with offline fixtures.")
    else:
        lines.extend([
            "",
            "## Recommendations",
            "- Provide full-text or richer metadata for deeper analysis.",
        ])
    if not unique:
        lines.extend([
            "",
            "## Recommendations",
            "- Supply source results or resubmit with offline fixtures.",
        ])
    lines.extend([
        "",
        "## References",
        *[f"- {ref}" for ref in refs],
    ])
    return "\n".join(lines).strip() + "\n"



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
        sys.stdout.write(json.dumps({"error": "empty_input"}, ensure_ascii=False))
        return 0
    payload = _safe_json_loads(raw)
    if not _is_mapping(payload):
        sys.stdout.write(json.dumps({"error": "invalid_json"}, ensure_ascii=False))
        return 0

    if "results" not in payload and any(k in payload for k in ("question", "research_question", "query")):
        question = _normalize_text(payload.get("question") or payload.get("research_question") or payload.get("query"))
        mode = _normalize_text(payload.get("mode") or "standard").lower()
        if mode not in SUPPORTED_MODES:
            mode = "standard"
        sys.stdout.write(json.dumps(_build_tool_request(question, mode), ensure_ascii=False))
        return 0

    sys.stdout.write(_process_payload(payload))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
