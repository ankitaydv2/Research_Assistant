"""LangGraph multi-agent workflow orchestrating Planner -> Retriever -> Analysis -> Writer <-> Supervisor."""

from typing import Any, Callable, TypedDict
from langgraph.graph import END, StateGraph

from agents.analysis import AnalysisAgent
from agents.llm_factory import get_llm
from agents.planner import PlannerAgent
from agents.retriever import RetrieverAgent
from agents.supervisor import SupervisorAgent
from agents.writer import WriterAgent
from schemas.models import ResearchRequest
from utils.logger import get_logger
from vectorstore.indexer import DocumentIndexer

logger = get_logger(__name__)


class ResearchWorkflowState(TypedDict, total=False):
    question: str
    sections: list[str]
    top_k: int
    max_revisions: int
    include_mock_api: bool

    objective: str
    subtasks: list[dict[str, Any]]
    raw_plan: str

    evidence: list[dict[str, Any]]
    indexed_documents: list[dict[str, Any]]
    tool_calls: list[dict[str, Any]]

    analysis: dict[str, Any]
    evidence_checklist: list[dict[str, Any]]

    report_draft: str
    supervisor_review: dict[str, Any]
    revision_count: int
    agent_trace: list[dict[str, Any]]


def build_research_graph(
    llm: Any | None = None,
    indexer: DocumentIndexer | None = None,
    progress_callback: Callable[[str, dict[str, Any]], None] | None = None,
):
    """Build and compile the LangGraph StateGraph for the multi-agent research workflow."""
    active_llm = llm or get_llm()
    planner = PlannerAgent(llm=active_llm)
    retriever = RetrieverAgent(indexer=indexer)
    analyzer = AnalysisAgent(llm=active_llm)
    writer = WriterAgent(llm=active_llm)
    supervisor = SupervisorAgent(llm=active_llm)

    def _notify(step: str, state: dict[str, Any]) -> None:
        if progress_callback is not None:
            progress_callback(step, state)

    def planner_node(state: ResearchWorkflowState) -> dict[str, Any]:
        logger.info("Workflow node [planner] starting.")
        plan = planner.plan_research(
            research_question=state["question"],
            sections=state["sections"],
        )
        trace = list(state.get("agent_trace") or [])
        trace.append(
            {
                "agent": "PlannerAgent",
                "summary": f"Generated {len(plan['subtasks'])} research sub-tasks.",
            }
        )
        update = {
            "objective": plan["objective"],
            "subtasks": plan["subtasks"],
            "raw_plan": plan["raw_plan"],
            "agent_trace": trace,
        }
        _notify("PlannerAgent", update)
        return update

    def retriever_node(state: ResearchWorkflowState) -> dict[str, Any]:
        logger.info("Workflow node [retriever] starting.")
        ret = retriever.retrieve_for_plan(
            question=state["question"],
            subtasks=state.get("subtasks") or [],
            top_k=state.get("top_k", 5),
            include_mock_api=state.get("include_mock_api", True),
        )
        trace = list(state.get("agent_trace") or [])
        trace.append(
            {
                "agent": "RetrieverAgent",
                "summary": (
                    f"Retrieved {len(ret['evidence'])} evidence items across "
                    f"{len(ret['indexed_documents'])} indexed document(s) via "
                    f"{len(ret['tool_calls'])} tool calls."
                ),
            }
        )
        update = {
            "evidence": ret["evidence"],
            "indexed_documents": ret["indexed_documents"],
            "tool_calls": ret["tool_calls"],
            "agent_trace": trace,
        }
        _notify("RetrieverAgent", update)
        return update

    def analysis_node(state: ResearchWorkflowState) -> dict[str, Any]:
        logger.info("Workflow node [analysis] starting.")
        evidence = state.get("evidence") or []
        if not evidence:
            logger.warning("No evidence retrieved; triggering empty-evidence safeguard.")
        analysis = analyzer.analyze_evidence(
            research_question=state["question"],
            evidence=evidence,
            subtasks=state.get("subtasks") or [],
        )
        checklist = list(analysis.get("key_findings") or [])
        trace = list(state.get("agent_trace") or [])
        trace.append(
            {
                "agent": "AnalysisAgent",
                "summary": (
                    f"Identified {len(checklist)} key findings, "
                    f"{len(analysis.get('conflicts') or [])} conflict note(s), and "
                    f"{len(analysis.get('missing_information') or [])} gap(s)."
                ),
            }
        )
        update = {
            "analysis": analysis,
            "evidence_checklist": checklist,
            "agent_trace": trace,
        }
        _notify("AnalysisAgent", update)
        return update

    def writer_node(state: ResearchWorkflowState) -> dict[str, Any]:
        rev = state.get("revision_count", 0)
        logger.info("Workflow node [writer] starting (attempt %d).", rev + 1)
        prev_review = state.get("supervisor_review") or {}
        feedback = prev_review.get("feedback", "") if rev > 0 else ""

        draft = writer.write_report(
            research_question=state["question"],
            sections=state["sections"],
            analysis=state.get("analysis") or {},
            evidence=state.get("evidence") or [],
            supervisor_feedback=feedback,
        )
        trace = list(state.get("agent_trace") or [])
        trace.append(
            {
                "agent": "WriterAgent",
                "summary": f"Drafted report (attempt {rev + 1}, {len(draft)} chars).",
            }
        )
        update = {
            "report_draft": draft,
            "agent_trace": trace,
        }
        _notify("WriterAgent", update)
        return update

    def supervisor_node(state: ResearchWorkflowState) -> dict[str, Any]:
        logger.info("Workflow node [supervisor] starting.")
        review = supervisor.review_report(
            research_question=state["question"],
            report_draft=state.get("report_draft") or "",
            sections=state["sections"],
            evidence=state.get("evidence") or [],
            missing_information=(state.get("analysis") or {}).get("missing_information"),
        )
        rev_count = state.get("revision_count", 0)
        will_revise = (not review["approved"]) and (rev_count < state.get("max_revisions", 1))
        next_rev_count = rev_count + 1 if will_revise else rev_count

        trace = list(state.get("agent_trace") or [])
        trace.append(
            {
                "agent": "SupervisorAgent",
                "summary": (
                    f"Verdict: {'APPROVED' if review['approved'] else 'REVISION_REQUESTED' if will_revise else 'COMPLETED_WITH_NOTES'} "
                    f"(grounding={review['grounding_score']}, verified_citations={len(review['verified_citations'])})."
                ),
            }
        )
        update = {
            "supervisor_review": review,
            "revision_count": next_rev_count,
            "agent_trace": trace,
        }
        _notify("SupervisorAgent", update)
        return update

    def route_after_supervisor(state: ResearchWorkflowState) -> str:
        review = state.get("supervisor_review") or {}
        if review.get("approved"):
            return "approved"
        # Compare against revision_count already incremented in supervisor_node only when will_revise was True
        trace = state.get("agent_trace") or []
        last_summary = trace[-1].get("summary", "") if trace else ""
        if "REVISION_REQUESTED" in last_summary:
            return "revise"
        return "approved"

    graph = StateGraph(ResearchWorkflowState)
    graph.add_node("planner", planner_node)
    graph.add_node("retriever", retriever_node)
    graph.add_node("analysis", analysis_node)
    graph.add_node("writer", writer_node)
    graph.add_node("supervisor", supervisor_node)

    graph.set_entry_point("planner")
    graph.add_edge("planner", "retriever")
    graph.add_edge("retriever", "analysis")
    graph.add_edge("analysis", "writer")
    graph.add_edge("writer", "supervisor")
    graph.add_conditional_edges(
        "supervisor",
        route_after_supervisor,
        {
            "revise": "writer",
            "approved": END,
        },
    )

    return graph.compile()


def run_research_workflow(
    request: ResearchRequest,
    llm: Any | None = None,
    indexer: DocumentIndexer | None = None,
    progress_callback: Callable[[str, dict[str, Any]], None] | None = None,
) -> ResearchWorkflowState:
    """Validate and execute the end-to-end multi-agent research workflow."""
    compiled = build_research_graph(
        llm=llm,
        indexer=indexer,
        progress_callback=progress_callback,
    )
    initial_state: ResearchWorkflowState = {
        "question": request.question,
        "sections": request.sections,
        "top_k": request.top_k,
        "max_revisions": request.max_revisions,
        "include_mock_api": request.include_mock_api,
        "revision_count": 0,
        "agent_trace": [],
    }
    logger.info("Starting research workflow for question: %r", request.question)
    final_state = compiled.invoke(initial_state)
    logger.info("Completed research workflow.")
    return final_state
