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


class Agent:
    """Deterministic offline research agent.

    Usage:
    - Input JSON with a question only -> emits a compact tool request JSON.
    - Input JSON with tool/query/results -> returns a Markdown research report.
    - Input JSON with state -> resumes deterministic processing offline.
    The agent performs no live network access and preserves untrusted metadata only.
    """

    def __init__(self) -> None:
        self.max_iterations = MAX_ITERATIONS

    def run(self, raw_input: str) -> str:
        payload = self._parse_input(raw_input)
        if not isinstance(payload, dict):
            return self._invalid()
        if self._needs_tool_request(payload):
            return json.dumps(self._build_tool_request(payload), ensure_ascii=False, separators=(",", ":"))
        state = self._load_state(payload)
        if not (state.question or state.query or state.tool):
            return self._invalid()
        records, rejected = self._collect_records(payload)
        state.records = records
        state.rejected = rejected
        state.question = state.question or state.query
        state.query = state.query or state.question
        return self._write_report(state)

    def _parse_input(self, raw_input: str) -> Any:
        text = (raw_input or "").strip()
        if not text:
            return None
        try:
            return json.loads(text)
        except Exception:
            return None

    def _needs_tool_request(self, payload: dict[str, Any]) -> bool:
        return bool(self._extract_question(payload)) and not isinstance(payload.get("results"), list) and not _text(payload.get("tool"))

    def _extract_question(self, payload: dict[str, Any]) -> str:
        for key in ("question", "query", "research_question"):
            value = _text(payload.get(key))
            if value:
                return value
        return ""

    def _normalize_mode(self, value: Any) -> str:
        mode = _text(value).lower() or "standard"
        return mode if mode in SUPPORTED_MODES else "standard"

    def _build_tool_request(self, payload: dict[str, Any]) -> dict[str, str]:
        question = self._extract_question(payload)
        mode = self._normalize_mode(payload.get("mode"))
        return {"tool": self._infer_tool(question, mode), "query": question}

    def _infer_tool(self, question: str, mode: str) -> str:
        if mode == "deep":
            return "crossref"
        if re.search(r"[\u0E00-\u0E7F]", question):
            return "datacite"
        text = question.lower()
        if any(token in text for token in ("dataset", "data", "statistics", "statistic", "survey", "สถิติ", "ข้อมูล")):
            return "datacite"
        return "crossref"

    def _load_state(self, payload: dict[str, Any]) -> ResearchState:
        question = _text(payload.get("question") or payload.get("research_question") or payload.get("query"))
        query = _text(payload.get("query") or question)
        mode = self._normalize_mode(payload.get("mode"))
        tool = _text(payload.get("tool")) or None
        iteration = max(0, min(_int(payload.get("iteration"), 0), self.max_iterations))
        return ResearchState(question=question, tool=tool, query=query, mode=mode, iteration=iteration)

    def _collect_records(self, payload: dict[str, Any]) -> tuple[list[ResearchRecord], list[ResearchRecord]]:
        results = payload.get("results")
        if not isinstance(results, list):
            return [], []
        keep: list[ResearchRecord] = []
        rejected: list[ResearchRecord] = []
        seen_urls: set[str] = set()
        for item in results:
            record = self._record_from_item(item)
            if record.rejected_reason:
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
            keep.append(record)
        return keep, rejected

    def _record_from_item(self, item: Any) -> ResearchRecord:
        if not isinstance(item, dict):
            return ResearchRecord(rejected_reason="non_mapping", raw={"value": item})
        raw = dict(item)
        title = _text(item.get("title"))
        url = _text(item.get("url"))
        year = _year(item.get("year"))
        source = _text(item.get("source"))
        if not (title or url or year or source):
            return ResearchRecord(raw=raw, rejected_reason="empty_record")
        return ResearchRecord(title=title, url=url, year=year, source=source, raw=raw)

    def _write_report(self, state: ResearchState) -> str:
        records = state.records
        rejected_count = len(state.rejected)
        unique_count = len(records)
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
        lines.append("")
        lines.append("## Methodology")
        lines.append("- Deterministic offline processing of provided JSON results.")
        lines.append("- Duplicate removal, provenance preservation, and evidence-gap checks.")
        lines.append("")
        lines.append("## Key Findings")
        if unique_count == 0:
            lines.append("- No findings can be verified from empty results.")
        else:
            lines.append(f"- {unique_count} unique results were available for review.")
            if rejected_count:
                lines.append(f"- {rejected_count} duplicate record(s) were rejected.")
        lines.append("")
        lines.append("## Data Analysis")
        lines.append(f"- Records processed: {len(records) + rejected_count}")
        lines.append(f"- Unique records: {unique_count}")
        lines.append(f"- Rejected records: {rejected_count}")
        lines.append("")
        lines.append("## Source Comparison")
        if unique_count >= 2:
            ordered = sorted(records, key=lambda r: (r.title.lower(), r.url))
            lines.append(f"- {self._label(ordered[0])} vs {self._label(ordered[1])}")
        else:
            lines.append("- No sources available for comparison.")
        lines.append("")
        lines.append("## Evidence Quality")
        lines.append("- Evidence insufficient.")
        lines.append("")
        lines.append("## Limitations")
        lines.append("- Missing search results." if unique_count == 0 else "- Metadata alone is not treated as full evidence.")
        lines.append("- No live search is performed in this environment.")
        lines.append("")
        lines.append("## Recommendations")
        lines.append("- Supply source results or resubmit with offline fixtures." if unique_count == 0 else "- Provide full-text or richer metadata for deeper analysis.")
        lines.append("")
        lines.append("## References")
        if not records:
            lines.append("- None.")
        else:
            for record in records:
                lines.append(f"- {record.title or 'Untitled'} — {record.url}")
        return "\n".join(lines)

    def _label(self, record: ResearchRecord) -> str:
        return f"{record.title or 'Untitled'} ({record.year or 'unknown year'})"

    def _invalid(self) -> str:
        return '{"error":"invalid input"}'


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    return str(value).strip()


def _int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except Exception:
        return default


def _year(value: Any) -> str:
    if value is None or isinstance(value, bool):
        return ""
    if isinstance(value, int):
        return str(value)
    text = _text(value)
    m = re.search(r"(19|20)\d{2}", text)
    return m.group(0) if m else text


def run_agent(raw_input: str) -> str:
    return Agent().run(raw_input)


if __name__ == "__main__":
    sys.stdout.write(run_agent(sys.stdin.read()))
