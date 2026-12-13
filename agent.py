from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass, field
from typing import Any

try:
    import pandas as pd  # type: ignore
except Exception:  # pragma: no cover
    pd = None  # type: ignore

try:
    import numpy as np  # type: ignore
except Exception:  # pragma: no cover
    np = None  # type: ignore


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


@dataclass
class ResearchResult:
    kind: str
    payload: Any


class Agent:
    """Deterministic offline research agent.

    Usage:
        Input JSON with a question only -> emits a single tool request JSON.
        Input JSON with tool/query/results -> returns a Markdown research report.
        Input JSON with state -> resumes deterministic processing offline.
    """

    def __init__(self) -> None:
        self.max_iterations = MAX_ITERATIONS

    def run(self, raw_input: str) -> str:
        payload = self._parse_input(raw_input)
        if payload is None:
            return self._render_invalid_input()
        if not isinstance(payload, dict):
            return self._render_invalid_input()

        if self._needs_tool_request(payload):
            question = self._extract_question(payload)
            mode = self._normalize_mode(payload.get("mode"))
            request = self._build_tool_request(question, mode)
            return json.dumps(request, ensure_ascii=False, separators=(",", ":"))

        state = self._load_state(payload)
        if not state.question and not state.query:
            return self._render_invalid_input()

        records, rejected = self._collect_records(payload)
        state.records = records
        state.rejected = rejected
        state.question = state.question or state.query
        state.query = state.query or state.question
        if not state.tool:
            state.tool = self._infer_tool(state.question, state.mode)

        analysis = self._analyze(state)
        report = self._write_report(state, analysis)
        return report

    def _parse_input(self, raw_input: str) -> Any:
        text = (raw_input or "").strip()
        if not text:
            return None
        try:
            return json.loads(text)
        except Exception:
            return None

    def _needs_tool_request(self, payload: dict[str, Any]) -> bool:
        has_question = bool(self._extract_question(payload))
        has_results = isinstance(payload.get("results"), list)
        has_tool = bool(_normalize_text(payload.get("tool")))
        return has_question and not has_results and not has_tool

    def _extract_question(self, payload: dict[str, Any]) -> str:
        for key in ("question", "query", "research_question"):
            value = _normalize_text(payload.get(key))
            if value:
                return value
        return ""

    def _normalize_mode(self, value: Any) -> str:
        mode = _normalize_text(value).lower() or "standard"
        return mode if mode in SUPPORTED_MODES else "standard"

    def _build_tool_request(self, question: str, mode: str) -> dict[str, str]:
        tool = self._infer_tool(question, mode)
        return {"tool": tool, "query": question}

    def _infer_tool(self, question: str, mode: str) -> str:
        text = question.lower()
        if mode == "deep":
            return "crossref"
        if re.search(r"[\u0E00-\u0E7F]", question):
            return "datacite"
        if any(token in text for token in ("dataset", "data", "statistics", "statistic", "survey", "statistics", "statistics", "statis", "สถิติ", "ข้อมูล")):
            return "datacite"
        return "crossref"

    def _load_state(self, payload: dict[str, Any]) -> ResearchState:
        question = _normalize_text(payload.get("question") or payload.get("research_question") or payload.get("query"))
        query = _normalize_text(payload.get("query") or question)
        mode = self._normalize_mode(payload.get("mode"))
        tool = _normalize_text(payload.get("tool")) or None
        iteration = _coerce_int(payload.get("iteration"), default=0)
        iteration = max(0, min(iteration, self.max_iterations))
        state = ResearchState(question=question, tool=tool, query=query, mode=mode, iteration=iteration)
        return state

    def _collect_records(self, payload: dict[str, Any]) -> tuple[list[ResearchRecord], list[ResearchRecord]]:
        results = payload.get("results")
        if not isinstance(results, list):
            return [], []
        normalized: list[ResearchRecord] = []
        rejected: list[ResearchRecord] = []
        seen_urls: set[str] = set()
        for item in results:
            record = self._record_from_item(item)
            if record.rejected_reason is not None:
                rejected.append(record)
                continue
            if not record.url:
                record.rejected_reason = "missing_url"
                rejected.append(record)
                continue
            if record.url in seen_urls:
                record.rejected_reason = "duplicate_url"
                rejected.append(record)
                continue
            seen_urls.add(record.url)
            normalized.append(record)
        return normalized, rejected

    def _record_from_item(self, item: Any) -> ResearchRecord:
        if not isinstance(item, dict):
            return ResearchRecord(rejected_reason="non_mapping", raw={"value": item})
        title = _normalize_text(item.get("title"))
        url = _normalize_text(item.get("url"))
        year = _normalize_year(item.get("year"))
        source = _normalize_text(item.get("source"))
        raw = dict(item)
        if not title and not url and not year and not source:
            return ResearchRecord(rejected_reason="empty_record", raw=raw)
        return ResearchRecord(title=title, url=url, year=year, source=source, raw=raw)

    def _analyze(self, state: ResearchState) -> dict[str, Any]:
        records = state.records
        rejected = state.rejected
        unique_count = len(records)
        rejected_count = len(rejected)
        total_count = unique_count + rejected_count
        has_evidence = unique_count > 0
        quality = "insufficient"
        if unique_count >= 2:
            quality = "moderate"
        elif unique_count == 1:
            quality = "limited"
        findings = []
        if unique_count == 0:
            findings.append("No findings can be verified from empty results.")
        else:
            findings.append(f"{unique_count} unique results were available for review.")
            if rejected_count:
                findings.append(f"{rejected_count} duplicate or invalid record(s) were rejected.")
        comparisons = self._compare_sources(records)
        numeric_stats = self._numeric_summary(records)
        return {
            "has_evidence": has_evidence,
            "quality": quality,
            "findings": findings,
            "comparisons": comparisons,
            "numeric_stats": numeric_stats,
            "records": records,
            "rejected_count": rejected_count,
            "total_count": total_count,
        }

    def _compare_sources(self, records: list[ResearchRecord]) -> list[str]:
        if len(records) < 2:
            return ["No sources available for comparison."] if not records else ["Only one unique source available; cross-source comparison is limited."]
        ordered = sorted(records, key=lambda r: ((r.year or "9999"), r.title.lower(), r.url))
        lines = []
        for left, right in zip(ordered, ordered[1:]):
            left_label = f"{left.title or 'Untitled'} ({left.year or 'unknown year'})"
            right_label = f"{right.title or 'Untitled'} ({right.year or 'unknown year'})"
            lines.append(f"{left_label} vs {right_label}")
        return lines or ["No comparable sources identified."]

    def _numeric_summary(self, records: list[ResearchRecord]) -> dict[str, Any]:
        years = []
        for record in records:
            if record.year.isdigit():
                years.append(int(record.year))
        if not years:
            return {"available": False}
        if pd is not None:
            series = pd.Series(years)
            return {
                "available": True,
                "count": int(series.count()),
                "mean": float(series.mean()),
                "min": int(series.min()),
                "max": int(series.max()),
            }
        arr = np.array(years) if np is not None else years
        return {
            "available": True,
            "count": len(years),
            "mean": float(sum(years) / len(years)),
            "min": int(min(arr)),
            "max": int(max(arr)),
        }

    def _write_report(self, state: ResearchState, analysis: dict[str, Any]) -> str:
        records: list[ResearchRecord] = analysis["records"]
        rejected_count = analysis["rejected_count"]
        unique_count = len(records)
        total_count = analysis["total_count"]
        quality = analysis["quality"]
        findings = analysis["findings"]
        comparisons = analysis["comparisons"]
        lines: list[str] = []
        lines.append("# Research Title")
        lines.append("")
        lines.append("## Executive Summary")
        if unique_count == 0:
            lines.append("Missing data: no search results were supplied.")
        else:
            lines.append(f"Verified observations only: {unique_count} unique sources retained after duplicate URL removal.")
        lines.append("")
        lines.append("## Research Objectives")
        lines.append("- Determine whether the supplied evidence supports the research question.")
        lines.append("- Summarize supplied evidence.")
        lines.append("- Remove duplicate records while preserving provenance.")
        lines.append("")
        lines.append("## Methodology")
        lines.append("- Deterministic offline processing of provided JSON results.")
        lines.append("- Duplicate removal, provenance preservation, and evidence-gap checks.")
        lines.append("- No invented scores or citations.")
        lines.append("")
        lines.append("## Key Findings")
        for finding in findings:
            lines.append(f"- {finding}")
        lines.append("")
        lines.append("## Data Analysis")
        lines.append(f"- Records processed: {total_count}")
        lines.append(f"- Unique records: {unique_count}")
        lines.append(f"- Rejected records: {rejected_count}")
        if analysis["numeric_stats"].get("available"):
            stats = analysis["numeric_stats"]
            lines.append(f"- Year count: {stats['count']}")
            lines.append(f"- Year mean: {stats['mean']:.2f}")
            lines.append(f"- Year min: {stats['min']}")
            lines.append(f"- Year max: {stats['max']}")
        lines.append("")
        lines.append("## Source Comparison")
        for item in comparisons:
            lines.append(f"- {item}")
        lines.append("")
        lines.append("## Evidence Quality")
        if quality == "insufficient":
            lines.append("- Evidence insufficient.")
        elif quality == "limited":
            lines.append("- Limited: one source only; metadata-only evidence.")
        else:
            lines.append("- Moderate: source metadata only; full-text evidence unavailable.")
        lines.append("")
        lines.append("## Limitations")
        if unique_count == 0:
            lines.append("- Missing search results.")
        lines.append("- No live search is performed in this environment.")
        lines.append("- Metadata alone is not treated as full evidence.")
        lines.append("")
        lines.append("## Recommendations")
        if unique_count == 0:
            lines.append("- Supply source results or resubmit with offline fixtures.")
        else:
            lines.append("- Provide full-text or richer metadata for deeper analysis.")
        lines.append("")
        lines.append("## References")
        if not records:
            lines.append("- None.")
        else:
            for record in records:
                label = record.title or "Untitled"
                lines.append(f"- {label} — {record.url}")
        return "\n".join(lines)

    def _render_invalid_input(self) -> str:
        return "{\"error\":\"invalid input\"}"


def _normalize_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    return str(value).strip()


def _coerce_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except Exception:
        return default


def _normalize_year(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return ""
    if isinstance(value, int):
        return str(value)
    text = _normalize_text(value)
    match = re.search(r"(19|20)\d{2}", text)
    return match.group(0) if match else text


def run_agent(raw_input: str) -> str:
    return Agent().run(raw_input)


if __name__ == "__main__":
    sys.stdout.write(run_agent(sys.stdin.read()))
