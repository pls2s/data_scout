from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

try:
    import numpy as np  # type: ignore
except Exception:  # pragma: no cover
    np = None  # type: ignore

try:
    import pandas as pd  # type: ignore
except Exception:  # pragma: no cover
    pd = None  # type: ignore

SUPPORTED_MODES = {"quick", "standard", "deep"}
SUPPORTED_TOOLS = {"crossref", "datacite"}
MAX_ITERATIONS = 3
URL_RE = re.compile(r"https?://\S+", re.I)
THAI_RE = re.compile(r"[\u0E00-\u0E7F]")
YEAR_RE = re.compile(r"(?:19|20)\d{2}")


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


class Researcher:
    """Deterministic research module.

    Input conventions:
    - {"question": "...", "mode": "quick|standard|deep"} -> emit tool request JSON.
    - {"tool": "...", "query": "...", "results": [...]} -> process offline results.
    - {"state": {...}} -> resume from serializable state.

    The module never performs live network access and never invents citations.
    It only transforms supplied untrusted data into a structured report or tool request.
    """

    def __init__(self, max_iterations: int = MAX_ITERATIONS) -> None:
        self.max_iterations = max_iterations

    def run(self, raw_input: str) -> str:
        payload = self._parse(raw_input)
        if not isinstance(payload, dict):
            return self._invalid()

        if self._needs_tool_request(payload):
            question = self._question(payload)
            mode = self._mode(payload.get("mode"))
            return json.dumps(self._tool_request(question, mode), ensure_ascii=False, separators=(",", ":"))

        state = self._state(payload)
        if not state.question and not state.query:
            return self._invalid()

        self._augment_state(state, payload)
        return self._report(state)

    def plan(self, question: str, mode: str = "standard") -> ResearchState:
        state = ResearchState(question=self._clean(question), query=self._clean(question), mode=self._mode(mode))
        self._choose_tool(state)
        return state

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
        if value is None:
            return ""
        if isinstance(value, str):
            return value.strip()
        return str(value).strip()

    def _mode(self, value: Any) -> str:
        mode = self._clean(value).lower() or "standard"
        return mode if mode in SUPPORTED_MODES else "standard"

    def _question(self, payload: dict[str, Any]) -> str:
        for key in ("question", "query", "research_question"):
            text = self._clean(payload.get(key))
            if text:
                return text
        return ""

    def _needs_tool_request(self, payload: dict[str, Any]) -> bool:
        return bool(self._question(payload)) and not isinstance(payload.get("results"), list) and not self._clean(payload.get("tool"))

    def _tool_request(self, question: str, mode: str) -> dict[str, str]:
        return {"tool": self._choose_tool(question, mode), "query": question}

    def _choose_tool(self, question: str, mode: str) -> str:
        q = question.lower()
        if mode == "deep":
            return "crossref"
        if THAI_RE.search(question):
            return "datacite"
        if any(token in q for token in ("dataset", "statistics", "statistic", "data")):
            return "datacite"
        return "crossref"

    def _state(self, payload: dict[str, Any]) -> ResearchState:
        base = payload.get("state") if isinstance(payload.get("state"), dict) else payload
        question = self._question(base)
        query = self._clean(base.get("query") or question)
        tool = self._clean(base.get("tool")) or None
        mode = self._mode(base.get("mode"))
        iteration = self._int(base.get("iteration"), 0)
        iteration = max(0, min(iteration, self.max_iterations))
        return ResearchState(question=question, query=query, tool=tool, mode=mode, iteration=iteration)

    def _augment_state(self, state: ResearchState, payload: dict[str, Any]) -> None:
        if not state.query:
            state.query = state.question
        if not state.tool:
            state.tool = self._choose_tool(state.question or state.query, state.mode)
        results = payload.get("results")
        if isinstance(results, list):
            records, rejected = self._collect(results)
            state.records = records
            state.rejected = rejected
        state.notes = self._notes(state)

    def _collect(self, items: list[Any]) -> tuple[list[ResearchRecord], list[ResearchRecord]]:
        records: list[ResearchRecord] = []
        rejected: list[ResearchRecord] = []
        seen: set[str] = set()
        for item in items:
            rec = self._record(item)
            if rec.rejected_reason:
                rejected.append(rec)
                continue
            if rec.url and rec.url in seen:
                rec.rejected_reason = "duplicate_url"
                rejected.append(rec)
                continue
            if rec.url:
                seen.add(rec.url)
            records.append(rec)
        return records, rejected

    def _record(self, item: Any) -> ResearchRecord:
        if not isinstance(item, dict):
            return ResearchRecord(rejected_reason="non_mapping", raw={"value": item})
        title = self._clean(item.get("title"))
        url = self._clean(item.get("url"))
        year = self._year(item.get("year"))
        source = self._clean(item.get("source"))
        raw = {k: item.get(k) for k in item.keys()}
        if not title and not url:
            return ResearchRecord(raw=raw, rejected_reason="missing_title_and_url")
        if not url:
            return ResearchRecord(title=title, year=year, source=source, raw=raw, rejected_reason="missing_url")
        return ResearchRecord(title=title, url=url, year=year, source=source, raw=raw)

    def _year(self, value: Any) -> str:
        if value is None or isinstance(value, bool):
            return ""
        if isinstance(value, int):
            return str(value)
        text = self._clean(value)
        match = YEAR_RE.search(text)
        return match.group(0) if match else text

    def _int(self, value: Any, default: int) -> int:
        try:
            return int(value)
        except Exception:
            return default

    def _notes(self, state: ResearchState) -> list[str]:
        notes: list[str] = []
        if state.iteration >= self.max_iterations:
            notes.append("Iteration limit reached.")
        if not state.records:
            notes.append("Evidence is insufficient for verified findings.")
        return notes

    def _report(self, state: ResearchState) -> str:
        processed = len(state.records) + len(state.rejected)
        unique = len(state.records)
        rejected = len(state.rejected)
        lines = [
            "# Research Title",
            "",
            "## Executive Summary",
        ]
        if unique == 0:
            lines.append("Missing data: no search results were supplied.")
        elif rejected:
            lines.append(f"Verified observations only: {unique} unique sources retained after duplicate URL removal.")
        else:
            lines.append(f"Verified observations only: {unique} unique sources retained.")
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
        if unique == 0:
            lines.append("- No findings can be verified from empty results.")
        else:
            lines.append(f"- {unique} unique results were available for review.")
            if rejected:
                lines.append(f"- {rejected} duplicate or invalid record(s) were rejected.")
        lines += [
            "",
            "## Data Analysis",
            f"- Records processed: {processed}",
            f"- Unique records: {unique}",
            f"- Rejected records: {rejected}",
            "",
            "## Source Comparison",
        ]
        if unique >= 2:
            a, b = state.records[0], state.records[1]
            left = a.title or a.url or "Source 1"
            right = b.title or b.url or "Source 2"
            year_a = f" ({a.year})" if a.year else ""
            year_b = f" ({b.year})" if b.year else ""
            lines.append(f"- {left}{year_a} vs {right}{year_b}")
        else:
            lines.append("- No sources available for comparison.")
        lines += [
            "",
            "## Evidence Quality",
        ]
        lines.append("- Evidence insufficient." if unique == 0 else "- Moderate: source metadata only; full-text evidence unavailable.")
        lines += [
            "",
            "## Limitations",
        ]
        if unique == 0:
            lines.append("- Missing search results.")
        else:
            lines.append("- No abstract or full-text content supplied.")
        lines.append("- No live search is performed in this environment.")
        lines += [
            "",
            "## Recommendations",
        ]
        lines.append("- Supply source results or resubmit with offline fixtures." if unique == 0 else "- Provide full-text or richer metadata for deeper analysis.")
        lines += [
            "",
            "## References",
        ]
        if unique == 0:
            lines.append("- None.")
        else:
            for rec in state.records:
                title = rec.title or "Untitled source"
                lines.append(f"- {title} — {rec.url}")
        return "\n".join(lines)


def main() -> None:
    import sys
    sys.stdout.write(Researcher().run(sys.stdin.read()))


if __name__ == "__main__":
    main()
