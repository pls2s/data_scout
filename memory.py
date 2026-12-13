from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

MAX_ITERATIONS = 3
SUPPORTED_TOOLS = {"crossref", "datacite"}
SUPPORTED_MODES = {"quick", "standard", "deep"}


@dataclass
class MemoryRecord:
    title: str = ""
    url: str = ""
    year: str = ""
    source: str = ""
    raw: dict[str, Any] = field(default_factory=dict)
    rejected_reason: str | None = None


@dataclass
class MemoryState:
    question: str = ""
    tool: str = ""
    query: str = ""
    mode: str = "standard"
    iteration: int = 0
    records: list[MemoryRecord] = field(default_factory=list)
    rejected: list[MemoryRecord] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


class Memory:
    """Serializable research memory for deterministic offline runs.

    Usage:
    - Memory().load(payload) to restore state from a dict or JSON string.
    - Memory().save(state) to emit a plain JSON-safe dict.
    - Memory().remember(...) to append records and notes without mutating inputs.
    The module performs no live search, no file writes, and no side effects.
    """

    def __init__(self, max_iterations: int = MAX_ITERATIONS) -> None:
        self.max_iterations = max_iterations

    def load(self, value: Any) -> MemoryState:
        payload = self._parse(value)
        if not isinstance(payload, dict):
            return MemoryState()
        state = MemoryState(
            question=self._text(payload.get("question") or payload.get("research_question")),
            tool=self._tool(payload.get("tool")),
            query=self._text(payload.get("query")),
            mode=self._mode(payload.get("mode")),
            iteration=self._int(payload.get("iteration")),
            notes=self._list_text(payload.get("notes")),
        )
        state.records = [self._record(x) for x in self._list(payload.get("records"))]
        state.rejected = [self._record(x) for x in self._list(payload.get("rejected"))]
        return state

    def save(self, state: MemoryState | dict[str, Any]) -> dict[str, Any]:
        obj = state if isinstance(state, MemoryState) else self.load(state)
        return {
            "question": obj.question,
            "tool": obj.tool,
            "query": obj.query,
            "mode": obj.mode,
            "iteration": obj.iteration,
            "records": [self._dump(r) for r in obj.records],
            "rejected": [self._dump(r) for r in obj.rejected],
            "notes": list(obj.notes),
        }

    def remember(self, state: MemoryState | dict[str, Any], *, record: Any = None, rejected: Any = None, note: str = "") -> MemoryState:
        obj = state if isinstance(state, MemoryState) else self.load(state)
        if record is not None:
            obj.records.append(self._record(record))
        if rejected is not None:
            obj.rejected.append(self._record(rejected))
        text = self._text(note)
        if text:
            obj.notes.append(text)
        obj.iteration = min(max(obj.iteration, 0), self.max_iterations)
        return obj

    def dumps(self, state: MemoryState | dict[str, Any]) -> str:
        return json.dumps(self.save(state), ensure_ascii=False, separators=(",", ":"))

    def loads(self, raw: str) -> MemoryState:
        return self.load(raw)

    def _parse(self, value: Any) -> Any:
        if isinstance(value, str):
            text = value.strip()
            if not text:
                return None
            try:
                return json.loads(text)
            except Exception:
                return None
        return value

    def _text(self, value: Any) -> str:
        return "" if value is None else str(value).strip()

    def _tool(self, value: Any) -> str:
        tool = self._text(value).lower()
        return tool if tool in SUPPORTED_TOOLS else ""

    def _mode(self, value: Any) -> str:
        mode = self._text(value).lower() or "standard"
        return mode if mode in SUPPORTED_MODES else "standard"

    def _int(self, value: Any) -> int:
        try:
            return max(0, min(self.max_iterations, int(value)))
        except Exception:
            return 0

    def _list(self, value: Any) -> list[Any]:
        return list(value) if isinstance(value, list) else []

    def _list_text(self, value: Any) -> list[str]:
        return [self._text(x) for x in self._list(value) if self._text(x)]

    def _record(self, value: Any) -> MemoryRecord:
        data = value if isinstance(value, dict) else {}
        return MemoryRecord(
            title=self._text(data.get("title")),
            url=self._text(data.get("url")),
            year=self._text(data.get("year")),
            source=self._text(data.get("source")),
            raw=data if isinstance(data, dict) else {},
            rejected_reason=self._text(data.get("rejected_reason")) or None,
        )

    def _dump(self, rec: MemoryRecord) -> dict[str, Any]:
        return {"title": rec.title, "url": rec.url, "year": rec.year, "source": rec.source, "raw": rec.raw, "rejected_reason": rec.rejected_reason}
