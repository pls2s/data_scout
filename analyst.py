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

SUPPORTED_TOOLS = {"crossref", "datacite"}
MAX_ITERATIONS = 3
URL_RE = re.compile(r"https?://\S+", re.I)
YEAR_RE = re.compile(r"(?:19|20)\d{2}")


@dataclass
class AnalystRecord:
    title: str = ""
    url: str = ""
    year: str = ""
    source: str = ""
    raw: dict[str, Any] = field(default_factory=dict)
    rejected_reason: str | None = None


@dataclass
class AnalystState:
    question: str = ""
    tool: str = ""
    query: str = ""
    mode: str = "standard"
    iteration: int = 0
    records: list[AnalystRecord] = field(default_factory=list)
    rejected: list[AnalystRecord] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


class Analyst:
    """Deterministic offline analysis for supplied research results.

    Input forms:
    - {"tool": "crossref|datacite", "query": "...", "results": [...]} -> Markdown report.
    - {"state": {...}} -> resume from serializable state.
    - {"question": "..."} -> tool request passthrough for the orchestrator.

    The module never performs live network access and never invents citations.
    It preserves provenance, removes duplicate URLs, marks malformed records as
    rejected, and reports evidence gaps explicitly.
    """

    def __init__(self, max_iterations: int = MAX_ITERATIONS) -> None:
        self.max_iterations = max_iterations

    def run(self, raw_input: str) -> str:
        payload = self._parse(raw_input)
        if not isinstance(payload, dict):
            return self._invalid()

        if self._needs_tool_request(payload):
            question = self._question(payload)
            tool = self._choose_tool(question)
            return json.dumps({"tool": tool, "query": question}, ensure_ascii=False, separators=(",", ":"))

        state = self._state(payload)
        if not state.question and not state.query and not state.tool:
            return self._invalid()

        results = self._extract_results(payload)
        state.records, state.rejected = self.collect(results)
        return self.report(state)

    def collect(self, results: Any) -> tuple[list[AnalystRecord], list[AnalystRecord]]:
        items = results if isinstance(results, list) else []
        if pd is not None:
            frame = pd.DataFrame(items) if items else pd.DataFrame(columns=["title", "url", "year", "source"])
            rows = frame.to_dict(orient="records") if not frame.empty else []
        else:
            rows = list(items)

        records: list[AnalystRecord] = []
        rejected: list[AnalystRecord] = []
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

    def report(self, state: AnalystState) -> str:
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
        ]
        if state.question:
            lines.append(f"- Research question: {state.question}")
        if state.tool:
            lines.append(f"- Tool context: {state.tool}")

        lines += [
            "",
            "## Methodology",
            "- Deterministic offline processing of provided JSON results.",
            "- Duplicate removal, provenance preservation, and evidence-gap checks.",
            "- No invented scores or citations.",
        ]

        lines.append("")
        lines.append("## Key Findings")
        if not records:
            lines.append("- No findings can be verified from empty results.")
        else:
            lines.append(f"- {len(records)} unique results were available for review.")
            if rejected:
                lines.append(f"- {len(rejected)} duplicate or malformed records were rejected.")
            if self._source_drift(records):
                lines.append("- Source metadata varies across records; treat comparison cautiously.")

        lines += [
            "",
            "## Data Analysis",
            f"- Records processed: {len(records) + len(rejected)}",
            f"- Unique records: {len(records)}",
            f"- Rejected records: {len(rejected)}",
        ]
        years = self._year_summary(records)
        if years:
            lines.extend(years)

        lines += ["", "## Source Comparison"]
        comparison = self._source_comparison(records)
        lines.extend(comparison if comparison else ["- No sources available for comparison."])

        lines += ["", "## Evidence Quality"]
        lines.append(self._evidence_quality(records))

        lines += [
            "",
            "## Limitations",
            "- No abstract or full-text content supplied.",
            "- Metadata alone is not treated as full evidence.",
        ]
        if not records:
            lines.append("- Missing search results.")
        if not self._supports_live_search(state):
            lines.append("- No live search is performed in this environment.")

        lines += [
            "",
            "## Recommendations",
            self._recommendation(records),
            "",
            "## References",
        ]
        refs = self._references(records)
        lines.extend(refs if refs else ["- None."])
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
        if value is None:
            return ""
        if isinstance(value, str):
            return value.strip()
        return str(value).strip()

    def _question(self, payload: dict[str, Any]) -> str:
        for key in ("question", "query", "research_question"):
            text = self._clean(payload.get(key))
            if text:
                return text
        return ""

    def _choose_tool(self, question: str) -> str:
        return "datacite" if self._contains_thai(question) else "crossref"

    def _needs_tool_request(self, payload: dict[str, Any]) -> bool:
        return bool(self._question(payload)) and not isinstance(payload.get("results"), list) and not self._clean(payload.get("tool"))

    def _state(self, payload: dict[str, Any]) -> AnalystState:
        data = payload.get("state") if isinstance(payload.get("state"), dict) else payload
        state = AnalystState(
            question=self._clean(data.get("question")),
            tool=self._clean(data.get("tool")),
            query=self._clean(data.get("query")),
            mode=self._clean(data.get("mode")) or "standard",
            iteration=self._int(data.get("iteration")),
        )
        for item in data.get("records", []) if isinstance(data.get("records"), list) else []:
            state.records.append(self._normalize_row(item))
        for item in data.get("rejected", []) if isinstance(data.get("rejected"), list) else []:
            rec = self._normalize_row(item)
            rec.rejected_reason = rec.rejected_reason or "restored rejected record"
            state.rejected.append(rec)
        return state

    def _extract_results(self, payload: dict[str, Any]) -> list[Any]:
        results = payload.get("results")
        return results if isinstance(results, list) else []

    def _normalize_row(self, row: Any) -> AnalystRecord:
        data = row if isinstance(row, dict) else {}
        title = self._clean(data.get("title"))
        url = self._clean(data.get("url"))
        year = self._normalize_year(data.get("year"))
        source = self._clean(data.get("source"))
        raw = dict(data) if isinstance(data, dict) else {}
        reason = None
        if not title and not url:
            reason = "missing title and url"
        elif not url or not URL_RE.search(url):
            reason = "invalid url"
        return AnalystRecord(title=title, url=url, year=year, source=source, raw=raw, rejected_reason=reason)

    def _normalize_year(self, value: Any) -> str:
        text = self._clean(value)
        if not text:
            return ""
        match = YEAR_RE.search(text)
        return match.group(0) if match else text

    def _contains_thai(self, text: str) -> bool:
        return bool(re.search(r"[\u0E00-\u0E7F]", text))

    def _int(self, value: Any) -> int:
        try:
            return int(value)
        except Exception:
            return 0

    def _source_drift(self, records: list[AnalystRecord]) -> bool:
        sources = {r.source.lower() for r in records if r.source}
        return len(sources) > 1

    def _year_summary(self, records: list[AnalystRecord]) -> list[str]:
        years = [int(r.year) for r in records if self._clean(r.year).isdigit()]
        if not years:
            return []
        if np is not None:
            arr = np.array(years)
            return [f"- Publication year range: {int(arr.min())} to {int(arr.max())}"]
        return [f"- Publication year range: {min(years)} to {max(years)}"]

    def _source_comparison(self, records: list[AnalystRecord]) -> list[str]:
        if len(records) < 2:
            return []
        ordered = sorted(records, key=lambda r: ((r.year or "9999"), r.title.lower()))
        first, last = ordered[0], ordered[-1]
        if first.title == last.title and first.url == last.url:
            return ["- Insufficient variation for source comparison."]
        return [f"- {first.title or 'Untitled'} ({first.year or 'unknown'}) vs {last.title or 'Untitled'} ({last.year or 'unknown'})"]

    def _evidence_quality(self, records: list[AnalystRecord]) -> str:
        if not records:
            return "- Evidence insufficient."
        if len(records) == 1:
            return "- Low: single source metadata only; full-text evidence unavailable."
        if self._source_drift(records):
            return "- Moderate: source metadata only; full-text evidence unavailable."
        return "- Moderate: multiple metadata records available, but full-text evidence unavailable."

    def _recommendation(self, records: list[AnalystRecord]) -> str:
        if not records:
            return "- Supply source results or resubmit with offline fixtures."
        return "- Provide full-text or richer metadata for deeper analysis."

    def _references(self, records: list[AnalystRecord]) -> list[str]:
        refs: list[str] = []
        seen: set[str] = set()
        for rec in records:
            if rec.url and rec.url not in seen:
                seen.add(rec.url)
                label = rec.title or rec.source or "Untitled"
                refs.append(f"- {label} — {rec.url}")
        return refs

    def _supports_live_search(self, state: AnalystState) -> bool:
        return False


def analyze(raw_input: str) -> str:
    return Analyst().run(raw_input)
