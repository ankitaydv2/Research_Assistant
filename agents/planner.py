"""Planner Agent: converts a business question and report sections into research sub-tasks."""

from typing import Any
import re

from agents.llm_factory import get_llm
from config import DEFAULT_REPORT_SECTIONS
from schemas.models import ResearchSubTask
from utils.json_parser import extract_json_from_text
from utils.logger import get_logger

logger = get_logger(__name__)


class PlannerAgent:
    """Decomposes a research question into focused, searchable research sub-tasks."""

    def __init__(self, llm: Any | None = None):
        self.llm = llm or get_llm()

    def plan_research(
        self,
        research_question: str,
        sections: list[str] | None = None,
    ) -> dict[str, Any]:
        """Generate structured research objective and 4-5 actionable sub-tasks."""
        target_sections = sections or list(DEFAULT_REPORT_SECTIONS)
        sections_str = ", ".join(target_sections)

        prompt = f"""You are an expert Research Planning Agent.
Break the business research question into 4 to 5 focused research sub-tasks aligned with the requested report sections.

RESEARCH QUESTION:
{research_question}

REQUESTED REPORT SECTIONS:
{sections_str}

INSTRUCTIONS:
1. Identify the core research objective in one sentence.
2. Create 4 to 5 distinct, non-overlapping sub-tasks.
3. For each sub-task, provide a concise title and a short semantic search_query suitable for document retrieval.
4. Do NOT invent any research findings.

Respond ONLY with valid JSON matching this schema:
{{
  "objective": "One-sentence summary of the research goal",
  "subtasks": [
    {{"id": 1, "title": "Short task title", "search_query": "concise search keywords"}},
    {{"id": 2, "title": "Short task title", "search_query": "concise search keywords"}}
  ]
}}"""

        raw_response = ""
        try:
            response = self.llm.invoke(prompt)
            raw_response = getattr(response, "content", str(response))
        except Exception as exc:
            logger.error("PlannerAgent LLM invocation failed: %s", exc)
            raise RuntimeError(f"PlannerAgent failed to contact LLM: {exc}") from exc

        parsed = extract_json_from_text(raw_response)
        subtasks = self._normalize_subtasks(parsed, raw_response, research_question, target_sections)
        objective = (
            parsed.get("objective", "").strip()
            if isinstance(parsed, dict) and parsed.get("objective")
            else f"Investigate: {research_question}"
        )

        logger.info("PlannerAgent generated %d sub-tasks.", len(subtasks))
        return {
            "objective": objective,
            "subtasks": [task.model_dump() for task in subtasks],
            "raw_plan": raw_response,
        }

    def _normalize_subtasks(
        self,
        parsed: Any,
        raw_response: str,
        research_question: str,
        sections: list[str],
    ) -> list[ResearchSubTask]:
        tasks: list[ResearchSubTask] = []

        if isinstance(parsed, dict) and isinstance(parsed.get("subtasks"), list):
            for idx, item in enumerate(parsed["subtasks"], start=1):
                if isinstance(item, dict):
                    title = str(item.get("title") or f"Sub-task {idx}").strip()
                    query = str(item.get("search_query") or title).strip()
                    if len(title) >= 2 and len(query) >= 2:
                        tasks.append(ResearchSubTask(id=len(tasks) + 1, title=title, search_query=query))

        if not tasks and raw_response:
            # Fallback: parse numbered lines if model returned plain text list
            for line in raw_response.splitlines():
                match = re.match(r"^\s*\d+[.)]\s*(.+)$", line)
                if match:
                    text = match.group(1).strip().strip("*").strip()
                    if len(text) >= 4:
                        tasks.append(
                            ResearchSubTask(
                                id=len(tasks) + 1,
                                title=text[:80],
                                search_query=f"{research_question} {text[:80]}",
                            )
                        )

        if not tasks:
            # Deterministic fallback derived from question & configured sections with distinct queries
            aspect_keywords = [
                "overview compute infrastructure",
                "storage databases networking",
                "security identity shared responsibility",
                "pricing cost management licensing",
                "limitations missing details benchmarks",
            ]
            for idx, sec in enumerate(sections[:5]):
                kw = aspect_keywords[idx % len(aspect_keywords)]
                tasks.append(
                    ResearchSubTask(
                        id=len(tasks) + 1,
                        title=f"{sec}: {research_question[:45]}",
                        search_query=f"{research_question[:60]} {kw}",
                    )
                )

        # Deduplicate search_query across subtasks so Retriever never repeats identical searches
        deduped: list[ResearchSubTask] = []
        seen_q: set[str] = set()
        for t in tasks:
            q_norm = " ".join(t.search_query.lower().split())
            if q_norm in seen_q:
                q_norm = f"{q_norm} {t.title.lower()}"
                t = ResearchSubTask(id=len(deduped) + 1, title=t.title, search_query=f"{t.search_query} {t.title[:30]}")
            seen_q.add(q_norm)
            deduped.append(ResearchSubTask(id=len(deduped) + 1, title=t.title, search_query=t.search_query))

        return deduped[:6]

    def create_plan(self, research_question: str) -> str:
        """Backward-compatible helper returning a readable numbered plan string."""
        result = self.plan_research(research_question)
        lines = [f"Objective: {result['objective']}", ""]
        for task in result["subtasks"]:
            lines.append(f"{task['id']}. {task['title']} (Query: {task['search_query']})")
        return "\n".join(lines)


if __name__ == "__main__":
    planner = PlannerAgent()
    question = "Compare AWS and Microsoft Azure for enterprise cloud computing."
    print(planner.create_plan(question))
