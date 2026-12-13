from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

try:
    import pandas as pd  # type: ignore
except Exception:  # pragma: no cover
    pd = None  # type: ignore

SUPPORTED_TOOLS = {"crossref", "datacite"}
MAX_ITERATIONS = 3
URL_RE = re.compile(r"https?://\S+", re.I)
YEAR_RE = re.compile(r"(?:19|20)\d{2}")


@dataclass
class CollectedRecord:
    title: str = ""
    url: str = ""
    year: str = ""
    source: str = ""
    raw: dict[str, Any] = field(default_factory=dict)
    rejected_reason: str | None = None


@dataclass
class CollectorState:
    question: str = ""
    tool: str = ""
    query: str = ""
    mode: str = "standard"
    iteration: int = 0
    records: list[CollectedRecord] = field(default_factory=list)
    rejected: list[CollectedRecord] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


class Collector:
    """Deterministic offline collector.

    Inputs:
    - {"question": "...", "mode": "quick|standard|deep"} -> emit tool request JSON.
    - {"tool": "crossref|datacite", "query": "...", "results": [...]} -> Markdown report.
    - {"state": {...}} -> resume from serializable state.

    The collector never performs live network access and never invents citations.
    It preserves source metadata, removes duplicate URLs, and marks malformed or
    incomplete records as rejected.
    """

    def __init__(self, max_iterations: int = MAX_ITERATIONS) -> None:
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
        results = self._extract_results(payload)
        state.records, state.rejected = self.collect(results)
        return self.report(state)

    def collect(self, results: Any) -> tuple[list[CollectedRecord], list[CollectedRecord]]:
        rows = results if isinstance(results, list) else []
        if pd is not None and rows:
            rows = pd.DataFrame(rows).to_dict(orient="records")
        records: list[CollectedRecord] = []
        rejected: list[CollectedRecord] = []
        seen: set[str] = set()
        for row in rows:
            rec = self._normalize_row(row if isinstance(row, dict) else {})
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

    def report(self, state: CollectorState) -> str:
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
            "",
            "## Methodology",
            "- Deterministic offline processing of provided JSON results.",
            "- Duplicate removal, provenance preservation, and evidence-gap checks.",
            "",
            "## Key Findings",
        ]
        if records:
            lines.append(f"- {len(records)} unique results were available for review.")
            if rejected:
                lines.append(f"- {len(rejected)} duplicate or malformed record{'s' if len(rejected) != 1 else ''} were rejected.")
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
            a, b = records[0], records[1]
            lines.append(f"- {a.title or 'Source 1'} ({a.year or 'n.d.'}) vs {b.title or 'Source 2'} ({b.year or 'n.d.'})")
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
        lines += [
            "",
            "## Recommendations",
            "- Supply source results or resubmit with offline fixtures.",
            "",
            "## References",
        ]
        if records:
            for rec in records:
                lines.append(f"- {rec.title or 'Untitled'} — {rec.url or 'n/a'}")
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

    def _tool_request(self, payload: dict[str, Any]) -> dict[str, str]:
        query = self._clean(payload.get("question") or payload.get("query") or payload.get("research_question"))
        return {"tool": self._choose_tool(query, self._clean(payload.get("mode"))), "query": query}

    def _choose_tool(self, query: str, mode: str = "standard") -> str:
        text = query.lower()
        if any(token in text for token in ("dataset", "data", "statistics", "สถิติ", "ข้อมูล")):
            return "datacite"
        if mode == "quick":
            return "crossref"
        return "datacite" if any(ord(ch) > 127 for ch in text) and not any(tok in text for tok in ("research", "paper")) else "crossref"

    def _needs_tool_request(self, payload: dict[str, Any]) -> bool:
        return bool(self._clean(payload.get("question") or payload.get("query"))) and not isinstance(payload.get("results"), list) and not self._clean(payload.get("tool"))

    def _state(self, payload: dict[str, Any]) -> CollectorState:
        state = payload.get("state") if isinstance(payload.get("state"), dict) else payload
        notes = state.get("notes") if isinstance(state, dict) and isinstance(state.get("notes"), list) else []
        return CollectorState(
            question=self._clean(state.get("question")) if isinstance(state, dict) else "",
            tool=self._clean(state.get("tool")) if isinstance(state, dict) else "",
            query=self._clean(state.get("query")) if isinstance(state, dict) else "",
            mode=self._clean(state.get("mode")) or "standard" if isinstance(state, dict) else "standard",
            iteration=self._int(state.get("iteration")) if isinstance(state, dict) else 0,
            notes=[self._clean(x) for x in notes if self._clean(x)],
        )

    def _extract_results(self, payload: dict[str, Any]) -> list[dict[str, Any]]:
        return payload.get("results") if isinstance(payload.get("results"), list) else []

    def _normalize_row(self, row: dict[str, Any]) -> CollectedRecord:
        raw = dict(row)
        title = self._clean(row.get("title"))
        url = self._clean(row.get("url"))
        year = self._year(row.get("year"))
        source = self._clean(row.get("source"))
        if not title or not url:
            return CollectedRecord(title=title, url=url, year=year, source=source, raw=raw, rejected_reason="missing title or url")
        if not URL_RE.search(url):
            return CollectedRecord(title=title, url=url, year=year, source=source, raw=raw, rejected_reason="invalid url")
        if source and source.lower() not in SUPPORTED_TOOLS:
            source = source or "untrusted"
        return CollectedRecord(title=title, url=url, year=year, source=source, raw=raw)

    def _year(self, value: Any) -> str:
        text = self._clean(value)
        m = YEAR_RE.search(text)
        return m.group(0) if m else text

    def _int(self, value: Any) -> int:
        try:
            return int(value)
        except Exception:
            return 0

    def _render_state(self, state: CollectorState) -> dict[str, Any]:
        return {
            "question": state.question,
            "tool": state.tool,
            "query": state.query,
            "mode": state.mode,
            "iteration": min(max(state.iteration, 0), self.max_iterations),
            "records": [self._as_dict(r) for r in state.records],
            "rejected": [self._as_dict(r) for r in state.rejected],
            "notes": state.notes,
        }

    def _as_dict(self, rec: CollectedRecord) -> dict[str, Any]:
        return {"title": rec.title, "url": rec.url, "year": rec.year, "source": rec.source, "raw": rec.raw, "rejected_reason": rec.rejected_reason}
