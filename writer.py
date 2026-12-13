from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

try:
    import pandas as pd  # type: ignore
except Exception:  # pragma: no cover
    pd = None  # type: ignore

SUPPORTED_TOOLS = {"crossref", "datacite"}
SUPPORTED_MODES = {"quick", "standard", "deep"}


@dataclass
class WriterRecord:
    title: str = ""
    url: str = ""
    year: str = ""
    source: str = ""
    raw: dict[str, Any] = field(default_factory=dict)
    rejected_reason: str | None = None


@dataclass
class WriterState:
    question: str = ""
    tool: str = ""
    query: str = ""
    mode: str = "standard"
    iteration: int = 0
    records: list[WriterRecord] = field(default_factory=list)
    rejected: list[WriterRecord] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


class Writer:
    """Deterministic report writer for offline research results.

    Input forms:
    - {"question": "...", "mode": "quick|standard|deep"} -> emit a tool request JSON.
    - {"tool": "crossref|datacite", "query": "...", "results": [...]} -> render Markdown.
    - {"state": {...}} -> resume from serializable state.

    The writer does not perform live search. It only formats supplied evidence,
    preserves provenance, removes duplicate URLs, marks malformed rows as
    rejected, and reports evidence gaps explicitly.
    """

    def __init__(self, max_iterations: int = 3) -> None:
        self.max_iterations = max_iterations

    def run(self, raw_input: str) -> str:
        payload = self._parse(raw_input)
        if not isinstance(payload, dict):
            return self._invalid()
        if self._needs_tool_request(payload):
            return json.dumps(self._tool_request(payload), ensure_ascii=False, separators=(",", ":"))
        state = self._state(payload)
        if not (state.question or state.query or state.tool):
            return self._invalid()
        state.records, state.rejected = self.collect(self._extract_results(payload))
        return self.report(state)

    def collect(self, results: Any) -> tuple[list[WriterRecord], list[WriterRecord]]:
        items = results if isinstance(results, list) else []
        if pd is not None:
            frame = pd.DataFrame(items) if items else pd.DataFrame(columns=["title", "url", "year", "source"])
            rows = frame.to_dict(orient="records") if not frame.empty else []
        else:
            rows = list(items)
        records: list[WriterRecord] = []
        rejected: list[WriterRecord] = []
        seen: set[str] = set()
        for row in rows:
            rec = self._normalize_row(row)
            if rec.rejected_reason:
                rejected.append(rec)
                continue
            if rec.url in seen:
                rec.rejected_reason = "duplicate url"
                rejected.append(rec)
                continue
            seen.add(rec.url)
            records.append(rec)
        return records, rejected

    def report(self, state: WriterState) -> str:
        records = state.records
        rejected = state.rejected
        lines = ["# Research Title", "", "## Executive Summary"]
        if not records:
            lines.append("Missing data: no search results were supplied.")
        else:
            lines.append(f"Verified observations only: {len(records)} unique sources retained after duplicate URL removal.")
        lines += [
            "",
            "## Research Objectives",
            "- Determine whether the supplied evidence supports the research question.",
            "- Summarize supplied evidence.",
            "- Remove duplicate records while preserving provenance.",
            "",
            "## Methodology",
            "- Deterministic offline processing of provided JSON results.",
            "- Duplicate removal, provenance preservation, and evidence-gap checks.",
            "- No invented scores or citations.",
            "",
            "## Key Findings",
        ]
        if records:
            lines.append(f"- {len(records)} unique results were available for review.")
            if rejected:
                dupes = sum(1 for r in rejected if r.rejected_reason == "duplicate url")
                if dupes:
                    lines.append(f"- {dupes} duplicate record{'s' if dupes != 1 else ''} were rejected.")
        else:
            lines.append("- No findings can be verified from empty results.")
        lines += [
            "",
            "## Data Analysis",
            f"- Records processed: {len(records) + len(rejected)}",
            f"- Unique records: {len(records)}",
            f"- Rejected records: {len(rejected)}",
            "",
            "## Source Comparison",
        ]
        if len(records) >= 2:
            lines.append(f"- {self._label(records[0])} vs {self._label(records[1])}")
        elif records:
            lines.append(f"- Only one source available: {self._label(records[0])}")
        else:
            lines.append("- No sources available for comparison.")
        lines += [
            "",
            "## Evidence Quality",
            "- Evidence insufficient." if not records else "- Moderate: source metadata only; full-text evidence unavailable.",
            "",
            "## Limitations",
        ]
        if not records:
            lines.append("- Missing search results.")
        lines.append("- No live search is performed in this environment.")
        if records:
            lines.append("- Metadata alone is not treated as full evidence.")
        lines += [
            "",
            "## Recommendations",
            "- Supply source results or resubmit with offline fixtures." if not records else "- Provide full-text or richer metadata for deeper analysis.",
            "",
            "## References",
        ]
        if records:
            for rec in records:
                if rec.url:
                    lines.append(f"- {self._label(rec)} — {rec.url}")
        else:
            lines.append("- None.")
        return "\n".join(lines)

    def _parse(self, raw_input: str) -> Any:
        text = (raw_input or "").strip()
        if not text:
            return None
        try:
            return json.loads(text)
        except Exception:
            return None

    def _invalid(self) -> str:
        return json.dumps({"error": "invalid input"}, ensure_ascii=False, separators=(",", ":"))

    def _clean(self, value: Any) -> str:
        return "" if value is None else str(value).strip()

    def _mode(self, value: Any) -> str:
        mode = self._clean(value).lower() or "standard"
        return mode if mode in SUPPORTED_MODES else "standard"

    def _question(self, payload: dict[str, Any]) -> str:
        for key in ("question", "query", "research_question"):
            text = self._clean(payload.get(key))
            if text:
                return text
        return ""

    def _tool(self, payload: dict[str, Any]) -> str:
        tool = self._clean(payload.get("tool")).lower()
        return tool if tool in SUPPORTED_TOOLS else ""

    def _needs_tool_request(self, payload: dict[str, Any]) -> bool:
        return bool(self._question(payload) and not self._tool(payload) and "results" not in payload and "state" not in payload)

    def _tool_request(self, payload: dict[str, Any]) -> dict[str, str]:
        return {"tool": self._choose_tool(self._question(payload)), "query": self._question(payload)}

    def _choose_tool(self, question: str) -> str:
        q = question.lower()
        thai = any("\u0e00" <= ch <= "\u0e7f" for ch in question)
        return "datacite" if thai or any(k in q for k in ("dataset", "dataset", "statistics", "สถิติ", "ข้อมูล")) else "crossref"

    def _state(self, payload: dict[str, Any]) -> WriterState:
        raw = payload.get("state") if isinstance(payload.get("state"), dict) else payload
        state = WriterState(question=self._clean(raw.get("question")), tool=self._tool(raw), query=self._clean(raw.get("query")), mode=self._mode(raw.get("mode")), iteration=int(raw.get("iteration") or 0))
        return state

    def _extract_results(self, payload: dict[str, Any]) -> Any:
        return payload.get("results", [])

    def _normalize_row(self, row: Any) -> WriterRecord:
        data = row if isinstance(row, dict) else {}
        title = self._clean(data.get("title"))
        url = self._clean(data.get("url"))
        year = self._clean(data.get("year"))
        source = self._clean(data.get("source"))
        rec = WriterRecord(title=title, url=url, year=year, source=source, raw=dict(data) if isinstance(data, dict) else {})
        if not (title and url):
            rec.rejected_reason = "missing title or url"
        return rec

    def _label(self, rec: WriterRecord) -> str:
        if rec.title and rec.year:
            return f"{rec.title} ({rec.year})"
        return rec.title or rec.url or "Untitled source"

    def __call__(self, raw_input: str) -> str:
        return self.run(raw_input)
