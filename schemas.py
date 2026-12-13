from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

SUPPORTED_TOOLS = {"crossref", "datacite"}
SUPPORTED_MODES = {"quick", "standard", "deep"}
REQUIRED_FIELDS = ("title", "url", "year", "source")


@dataclass(frozen=True)
class NormalizedRecord:
    title: str = ""
    url: str = ""
    year: str = ""
    source: str = ""
    raw: dict[str, Any] | None = None


@dataclass(frozen=True)
class RejectedRecord:
    raw: Any
    rejected_reason: str


def load(raw: Any) -> dict[str, Any] | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None
        try:
            data = json.loads(text)
        except Exception:
            return None
        return data if isinstance(data, dict) else None
    return raw if isinstance(raw, dict) else None


def text(value: Any) -> str:
    return "" if value is None else str(value).strip()


def mode(value: Any) -> str:
    current = text(value).lower() or "standard"
    return current if current in SUPPORTED_MODES else "standard"


def tool(value: Any) -> str:
    current = text(value).lower()
    return current if current in SUPPORTED_TOOLS else ""


def _has_thai(text_value: str) -> bool:
    return any(ord(char) > 127 for char in text_value)


def request(payload: dict[str, Any]) -> dict[str, str]:
    question = text(
        payload.get("question")
        or payload.get("query")
        or payload.get("research_question")
    )
    chosen = tool(payload.get("tool"))
    if chosen:
        selected = chosen
    else:
        selected = "datacite" if _has_thai(question) else "crossref"
    return {"tool": selected, "query": question}


def record(row: Any) -> tuple[dict[str, Any] | None, str | None]:
    if not isinstance(row, dict):
        return None, "malformed record"
    title = text(row.get("title"))
    url = text(row.get("url"))
    if not title or not url:
        return None, "missing title or url"
    rec = {key: text(row.get(key)) for key in REQUIRED_FIELDS}
    rec["raw"] = row if isinstance(row, dict) else {}
    return rec, None


def collect(items: Any) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows = items if isinstance(items, list) else []
    keep: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in rows:
        rec, why = record(row)
        if why is not None:
            rejected.append({"raw": row, "rejected_reason": why})
            continue
        url = rec["url"]
        if url in seen:
            rejected.append({"raw": row, "rejected_reason": "duplicate url"})
            continue
        seen.add(url)
        keep.append(rec)
    return keep, rejected


def summarize(items: Any) -> dict[str, int]:
    keep, rejected = collect(items)
    duplicates = sum(1 for item in rejected if item["rejected_reason"] == "duplicate url")
    return {"records": len(keep), "rejected": len(rejected), "duplicates": duplicates}


def missing(records: list[dict[str, Any]]) -> list[str]:
    if not records:
        return ["no search results were supplied"]
    gaps: list[str] = []
    if any(not text(rec.get("year")) for rec in records):
        gaps.append("missing year values")
    if any(not text(rec.get("source")) for rec in records):
        gaps.append("missing source values")
    return gaps


def drift_checks(records: list[dict[str, Any]], expected_years: list[str] | None = None) -> list[str]:
    checks: list[str] = []
    years = [text(rec.get("year")) for rec in records if text(rec.get("year"))]
    if years and len(set(years)) == 1:
        checks.append("year distribution has no drift signal")
    if expected_years:
        current = {year for year in years}
        baseline = {text(year) for year in expected_years if text(year)}
        if baseline and current and current != baseline:
            checks.append("year distribution differs from supplied baseline")
    return checks


def provenance(records: list[dict[str, Any]]) -> list[dict[str, str]]:
    return [{"title": text(rec.get("title")), "url": text(rec.get("url"))} for rec in records]


"""Usage:
- load(raw) parses untrusted JSON text or dict payloads.
- request(payload) builds a deterministic {tool, query} object.
- collect(results) normalizes rows, preserves provenance, and removes duplicate URLs.
- summarize/results helpers support the offline report pipeline.
- No network, subprocess, or filesystem operations are performed here."""