from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

SUPPORTED_MODES = {"quick", "standard", "deep"}
SUPPORTED_TOOLS = {"crossref", "datacite"}
MAX_ITERATIONS = 3

THAI_RE = re.compile(r"[\u0E00-\u0E7F]")
YEAR_RE = re.compile(r"(?:19|20)\d{2}")


@dataclass
class PlanTask:
    name: str
    objective: str
    query: str = ""
    tool: str = ""
    status: str = "pending"


@dataclass
class PlanState:
    question: str = ""
    query: str = ""
    tool: str = ""
    mode: str = "standard"
    iteration: int = 0
    tasks: list[PlanTask] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    rejected: list[dict[str, Any]] = field(default_factory=list)


class Planner:
    """Deterministic planner for the research agent.

    Input forms:
    - {"question": "...", "mode": "quick|standard|deep"} -> tool request JSON
    - {"tool": "...", "query": "...", "results": [...]} -> planning state/reporting aid
    - {"state": {...}} -> resume planning offline

    The planner never performs network access. It only decomposes questions,
    selects a tool, and prepares deterministic task metadata for downstream modules.
    """

    def __init__(self, max_iterations: int = MAX_ITERATIONS) -> None:
        self.max_iterations = max_iterations

    def run(self, raw_input: str) -> str:
        payload = self._parse(raw_input)
        if not isinstance(payload, dict):
            return self._invalid()

        if self._is_tool_request_needed(payload):
            question = self._question(payload)
            mode = self._mode(payload.get("mode"))
            return json.dumps(self._tool_request(question, mode), ensure_ascii=False, separators=(",", ":"))

        state = self._state(payload)
        if not state.question and not state.query:
            return self._invalid()
        self._build_plan(state)
        return json.dumps(self._render_state(state), ensure_ascii=False, separators=(",", ":"))

    def plan(self, question: str, mode: str = "standard") -> PlanState:
        state = PlanState(question=self._clean(question), query=self._clean(question), mode=self._mode(mode))
        self._build_plan(state)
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

    def _is_tool_request_needed(self, payload: dict[str, Any]) -> bool:
        has_question = bool(self._question(payload))
        has_results = isinstance(payload.get("results"), list)
        has_tool = bool(self._clean(payload.get("tool")))
        return has_question and not has_results and not has_tool

    def _infer_tool(self, question: str, mode: str) -> str:
        q = question.lower()
        if mode == "deep":
            return "crossref"
        if THAI_RE.search(question) or any(token in q for token in ("สถิติ", "dataset", "data", "statistics")):
            return "datacite"
        return "crossref"

    def _tool_request(self, question: str, mode: str) -> dict[str, str]:
        return {"tool": self._infer_tool(question, mode), "query": question}

    def _state(self, payload: dict[str, Any]) -> PlanState:
        state_obj = payload.get("state") if isinstance(payload.get("state"), dict) else payload
        state = PlanState(
            question=self._clean(state_obj.get("question") or state_obj.get("research_question") or state_obj.get("query")),
            query=self._clean(state_obj.get("query") or state_obj.get("question") or state_obj.get("research_question")),
            tool=self._clean(state_obj.get("tool")),
            mode=self._mode(state_obj.get("mode")),
        )
        try:
            state.iteration = max(0, min(int(state_obj.get("iteration", 0)), self.max_iterations))
        except Exception:
            state.iteration = 0
        return state

    def _build_plan(self, state: PlanState) -> None:
        question = state.question or state.query
        state.question = question
        state.query = state.query or question
        state.tool = state.tool or self._infer_tool(question, state.mode)
        keywords = self._keywords(question)
        tasks = [
            PlanTask("intent", "Identify the research objective and scope.", query=question, tool=state.tool),
            PlanTask("search", "Generate a deterministic search query.", query=self._search_query(question, keywords), tool=state.tool),
            PlanTask("collect", "Normalize and deduplicate supplied results.", query=state.query, tool=state.tool),
        ]
        if state.mode in {"standard", "deep"}:
            tasks.append(PlanTask("verify", "Check provenance, duplicates, and evidence gaps.", query=state.query, tool=state.tool))
        if state.mode == "deep":
            tasks.append(PlanTask("compare", "Compare sources and flag missing evidence.", query=state.query, tool=state.tool))
        state.tasks = tasks[: self.max_iterations + 2]
        if not keywords:
            state.notes.append("No stable keywords could be extracted from the question.")
        if not question:
            state.notes.append("Missing question text.")

    def _keywords(self, question: str) -> list[str]:
        parts = [p for p in re.split(r"[^\w\u0E00-\u0E7F]+", question) if len(p) > 2]
        seen: set[str] = set()
        out: list[str] = []
        for part in parts:
            key = part.lower()
            if key not in seen:
                seen.add(key)
                out.append(part)
        return out[:8]

    def _search_query(self, question: str, keywords: list[str]) -> str:
        if question:
            return question
        return " ".join(keywords)

    def _render_state(self, state: PlanState) -> dict[str, Any]:
        return {
            "question": state.question,
            "query": state.query,
            "tool": state.tool,
            "mode": state.mode,
            "iteration": state.iteration,
            "tasks": [task.__dict__ for task in state.tasks],
            "notes": state.notes,
            "limits": {"max_iterations": self.max_iterations, "supported_tools": sorted(SUPPORTED_TOOLS)},
        }
