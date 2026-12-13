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
SUPPORTED_MODES = {"quick", "standard", "deep"}
URL_RE = re.compile(r"https?://\S+", re.I)
YEAR_RE = re.compile(r"(?:19|20)\d{2}$")


@dataclass
class VerifiedRecord:
    title: str = ""
    url: str = ""
    year: str = ""
    source: str = ""
    raw: dict[str, Any] = field(default_factory=dict)
    rejected_reason: str | None = None


@dataclass
class VerifierState:
    question: str = ""
    query: str = ""
    tool: str = ""
    mode: str = "standard"
    iteration: int = 0
    records: list[VerifiedRecord] = field(default_factory=list)
    rejected: list[VerifiedRecord] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


class Verifier:
    """Deterministic evidence verifier for offline research results.

    Supported inputs:
    - {"question": "...", "mode": "quick|standard|deep"} -> emit tool request JSON.
    - {"tool": "crossref|datacite", "query": "...", "results": [...]} -> Markdown report.
    - {"state": {...}} -> resume from serializable state.

    The verifier never performs live network access and never invents citations,
    scores, or claims beyond supplied evidence.
    """

    def __init__(self, max_iterations: int = 3) -> None:
        self.max_iterations = max_iterations

    def run(self, raw_input: str) -> str:
        payload = self._parse(raw_input)
        if not isinstance(payload, dict):
            return self._invalid()
        if self._needs_tool_request(payload):
            question = self._question(payload)
            return json.dumps({"tool": self._choose_tool(question), "query": question}, ensure_ascii=False, separators=(",", ":"))
        state = self._state(payload)
        if not (state.question or state.query or state.tool):
            return self._invalid()
        state.records, state.rejected = self._collect(self._extract_results(payload))
        state.notes.extend(self._drift_checks(state.records))
        return self._report(state)

    def verify(self, records: Any, question: str = "", query: str = "", tool: str = "", mode: str = "standard") -> str:
        state = VerifierState(question=self._clean(question), query=self._clean(query), tool=self._clean(tool), mode=self._mode(mode))
        state.records, state.rejected = self._collect(records)
        state.notes.extend(self._drift_checks(state.records))
        return self._report(state)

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

    def _choose_tool(self, question: str) -> str:
        q = question.lower()
        return "datacite" if any(token in q for token in ("dataset", "data", "statistics", "สถิติ", "ข้อมูล")) else "crossref"

    def _needs_tool_request(self, payload: dict[str, Any]) -> bool:
        return bool(self._question(payload)) and not isinstance(payload.get("results"), list)

    def _state(self, payload: dict[str, Any]) -> VerifierState:
        state_data = payload.get("state") if isinstance(payload.get("state"), dict) else payload
        return VerifierState(
            question=self._clean(state_data.get("question")),
            query=self._clean(state_data.get("query")),
            tool=self._clean(state_data.get("tool")),
            mode=self._mode(state_data.get("mode")),
            iteration=self._int(state_data.get("iteration")),
            notes=self._list_text(state_data.get("notes")),
        )

    def _extract_results(self, payload: dict[str, Any]) -> Any:
        return payload.get("results") if isinstance(payload.get("results"), list) else []

    def _collect(self, results: Any) -> tuple[list[VerifiedRecord], list[VerifiedRecord]]:
        items = results if isinstance(results, list) else []
        rows = pd.DataFrame(items).to_dict(orient="records") if pd is not None and items else list(items)
        records: list[VerifiedRecord] = []
        rejected: list[VerifiedRecord] = []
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

    def _normalize_row(self, row: Any) -> VerifiedRecord:
        raw = row if isinstance(row, dict) else {}
        title = self._clean(raw.get("title"))
        url = self._clean(raw.get("url"))
        year = self._clean(raw.get("year"))
        source = self._clean(raw.get("source"))
        reason = self._reject_reason(title, url, year, source)
        return VerifiedRecord(title=title, url=url, year=year, source=source, raw=raw, rejected_reason=reason)

    def _reject_reason(self, title: str, url: str, year: str, source: str) -> str | None:
        if not url or not URL_RE.match(url):
            return "missing or invalid url"
        if not title:
            return "missing title"
        if year and not YEAR_RE.match(year):
            return "invalid year"
        if source and source.lower() not in SUPPORTED_TOOLS:
            return "unsupported source"
        return None

    def _drift_checks(self, records: list[VerifiedRecord]) -> list[str]:
        notes: list[str] = []
        years = [int(r.year) for r in records if r.year.isdigit()]
        if years and (max(years) - min(years) > 10):
            notes.append("Potential temporal drift: record years span more than 10 years.")
        sources = {r.source.lower() for r in records if r.source}
        if len(sources) > 1:
            notes.append("Source mix detected across multiple providers; compare metadata carefully.")
        return notes

    def _report(self, state: VerifierState) -> str:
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
            "- Metadata-only records are not treated as full-text evidence.",
            "",
            "## Key Findings",
        ]
        if records:
            lines.append(f"- {len(records)} unique results were available for review.")
            if rejected:
                dups = sum(1 for r in rejected if r.rejected_reason == "duplicate url")
                if dups:
                    lines.append(f"- {dups} duplicate record{'s' if dups != 1 else ''} were rejected.")
            if state.notes:
                lines.extend(f"- {note}" for note in state.notes)
        else:
            lines.append("- No findings can be verified from empty results.")
        lines += ["", "## Data Analysis"]
        lines.append(f"- Records processed: {len(records) + len(rejected)}")
        lines.append(f"- Unique records: {len(records)}")
        lines.append(f"- Rejected records: {len(rejected)}")
        lines += ["", "## Source Comparison"]
        if len(records) >= 2:
            lines.append(f"- {records[0].title or 'Source 1'} ({records[0].year or 'n.d.'}) vs {records[1].title or 'Source 2'} ({records[1].year or 'n.d.'})")
        else:
            lines.append("- No sources available for comparison.")
        lines += ["", "## Evidence Quality"]
        lines.append("- Evidence insufficient." if not records else "- Moderate: source metadata only; full-text evidence unavailable.")
        lines += ["", "## Limitations"]
        if not records:
            lines.append("- Missing search results.")
        lines.append("- No live search is performed in this environment.")
        if rejected:
            lines.append("- Some supplied records were rejected due to validation or duplicate checks.")
        lines += ["", "## Recommendations"]
        lines.append("- Supply source results or resubmit with offline fixtures." if not records else "- Provide full-text or richer metadata for deeper analysis.")
        lines += ["", "## References"]
        if records:
            for rec in records:
                lines.append(f"- {rec.title or 'Untitled'} — {rec.url}")
        else:
            lines.append("- None.")
        return "\n".join(lines)

    def _int(self, value: Any) -> int:
        try:
            return int(value)
        except Exception:
            return 0

    def _list_text(self, value: Any) -> list[str]:
        if isinstance(value, list):
            return [self._clean(v) for v in value if self._clean(v)]
        return []
