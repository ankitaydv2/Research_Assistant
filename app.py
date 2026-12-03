"""Streamlit showcase UI for the Intelligent Multi-Agent Research & Report Generation Assistant."""

from pathlib import Path
import pandas as pd
from pydantic import ValidationError
import streamlit as st

from agents.llm_factory import check_ollama_health
from config import (
    DATA_DIR,
    DEFAULT_MAX_REVISIONS,
    DEFAULT_REPORT_SECTIONS,
    DEFAULT_TOP_K,
    OLLAMA_MODEL,
)
from evaluation.evaluator import evaluate_report_groundedness, evaluate_retrieval_quality
from exporter.report_exporter import (
    build_export_markdown,
    export_docx,
    export_json,
    export_markdown,
)
from schemas.models import ResearchRequest, validate_upload_payload
from utils.logger import get_logger
from vectorstore.indexer import DocumentIndexer
from workflow.graph import run_research_workflow

logger = get_logger(__name__)

st.set_page_config(
    page_title="Intelligent Research Assistant",
    page_icon="📑",
    layout="wide",
)

SAMPLE_QUESTIONS = [
    "Compare AWS and Microsoft Azure for enterprise cloud computing, security, and pricing.",
    "How do AWS and Microsoft Azure differ in compute, storage, and hybrid cloud integration?",
    "What governance, pricing discount, or SLA details are supported vs. missing in our cloud documents?",
]


@st.cache_resource
def get_indexer() -> DocumentIndexer:
    """Initialize and cache the ChromaDB DocumentIndexer across Streamlit reruns."""
    indexer = DocumentIndexer()
    if not indexer.list_documents():
        indexer.index_documents(DATA_DIR)
    return indexer


def init_session_state() -> None:
    defaults = {
        "question_input": SAMPLE_QUESTIONS[0],
        "workflow_result": None,
        "checklist_df": None,
        "edited_report": "",
        "custom_sections": list(DEFAULT_REPORT_SECTIONS),
        "human_approved_export": False,
        "eval_benchmark": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _build_reviewed_checklist() -> list[dict]:
    current_df = st.session_state.get("checklist_df")
    reviewed: list[dict] = []
    if current_df is not None and not current_df.empty:
        for row in current_df.to_dict(orient="records"):
            reviewed.append(
                {
                    "finding_id": row["ID"],
                    "finding": row["Finding"],
                    "supporting_sources": [
                        s.strip()
                        for s in str(row["Supporting Sources"]).split(",")
                        if s.strip()
                    ],
                    "support_status": row["Status"],
                    "notes": row["Notes"],
                    "approved_for_export": bool(row["Include"]),
                }
            )
    return reviewed


def render_sidebar(indexer: DocumentIndexer) -> tuple[list[str], int, int, bool]:
    """Render sidebar for system health, document uploads/indexing, and report settings."""
    st.sidebar.title("Research Workspace")

    health = check_ollama_health()
    if health["reachable"] and health["model_ready"]:
        st.sidebar.success(f"Ollama Ready: `{OLLAMA_MODEL}`")
    elif health["reachable"]:
        st.sidebar.warning(
            f"Ollama running, but `{OLLAMA_MODEL}` not found. Available: {health['available_models']}"
        )
    else:
        st.sidebar.error(
            f"Ollama unreachable. Start Ollama (`ollama serve`) with `{OLLAMA_MODEL}`."
        )

    st.sidebar.subheader("Reference Documents (RAG)")
    uploaded_files = st.sidebar.file_uploader(
        "Upload PDF, TXT, or MD reports",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
    )
    if uploaded_files and st.sidebar.button("Upload & Index Selected Files", use_container_width=True):
        for up in uploaded_files:
            try:
                raw_bytes = up.getvalue()
                safe_name = validate_upload_payload(up.name, len(raw_bytes))
                dest = Path(DATA_DIR) / safe_name
                dest.write_bytes(raw_bytes)
                stats = indexer.index_file(dest)
                st.sidebar.success(
                    f"Indexed `{stats['source']}` ({stats['pages']} pages, {stats['chunks']} chunks)."
                )
            except Exception as exc:
                st.sidebar.error(f"Failed `{up.name}`: {exc}")

    if st.sidebar.button("Re-index data/documents/", use_container_width=True):
        with st.sidebar.status("Re-indexing folder..."):
            summary = indexer.index_documents(DATA_DIR)
        st.sidebar.info(
            f"Indexed {summary['files_indexed']} file(s), {summary['total_chunks']} chunk(s)."
        )

    indexed_docs = indexer.list_documents()
    if indexed_docs:
        st.sidebar.caption(f"Indexed Documents ({len(indexed_docs)})")
        for doc in indexed_docs:
            col_a, col_b = st.sidebar.columns([4, 1])
            col_a.markdown(
                f"**{doc['source']}**  \n"
                f"<small>{doc['page_count']} pages · {doc['chunk_count']} chunks</small>",
                unsafe_allow_html=True,
            )
            if col_b.button("🗑️", key=f"del_{doc['source']}", help=f"Remove {doc['source']} from index"):
                indexer.delete_document(doc["source"])
                st.rerun()
    else:
        st.sidebar.warning("No documents indexed yet.")

    st.sidebar.divider()
    st.sidebar.subheader("Report Configuration")
    selected_sections = st.sidebar.multiselect(
        "Report Sections (ordered)",
        options=st.session_state["custom_sections"],
        default=st.session_state["custom_sections"],
    )

    new_section = st.sidebar.text_input("Add custom section", placeholder="e.g., Migration Risks")
    if new_section.strip() and st.sidebar.button("Add Section"):
        sec_clean = " ".join(new_section.split()).strip()
        if sec_clean and sec_clean not in st.session_state["custom_sections"]:
            st.session_state["custom_sections"].append(sec_clean)
            st.rerun()

    top_k = st.sidebar.slider("Passages per sub-task (top-k)", 2, 10, DEFAULT_TOP_K)
    max_revisions = st.sidebar.slider("Max Supervisor Revisions", 0, 3, DEFAULT_MAX_REVISIONS)
    include_mock_api = st.sidebar.checkbox(
        "Include Mock Business Benchmark API",
        value=True,
        help="Adds clearly tagged synthetic enterprise benchmark data alongside uploaded documents.",
    )

    return selected_sections, top_k, max_revisions, include_mock_api


def main() -> None:
    init_session_state()
    indexer = get_indexer()
    selected_sections, top_k, max_revisions, include_mock_api = render_sidebar(indexer)

    st.title("Intelligent Multi-Agent Research & Report Assistant")
    st.caption(
        "Local LangGraph workflow: **Planner → Retriever → Analysis → Writer ⇄ Supervisor** "
        "| Source-balanced ChromaDB RAG, Evidence Review Gate, and Multi-Format Export."
    )

    preset_cols = st.columns(len(SAMPLE_QUESTIONS))
    for idx, preset in enumerate(SAMPLE_QUESTIONS):
        if preset_cols[idx].button(f"Sample {idx + 1}", help=preset, use_container_width=True):
            st.session_state["question_input"] = preset

    with st.form("research_query_form", clear_on_submit=False):
        question = st.text_area(
            "Business Research Question or Topic",
            key="question_input",
            height=90,
            placeholder="Enter a topic or business question to investigate across your indexed reports...",
        )
        run_clicked = st.form_submit_button("Run Multi-Agent Research", type="primary")

    if run_clicked:
        try:
            req = ResearchRequest(
                question=question,
                sections=selected_sections,
                top_k=top_k,
                max_revisions=max_revisions,
                include_mock_api=include_mock_api,
            )
        except ValidationError as exc:
            st.error(f"Input validation error:\n{exc}")
            return

        health = check_ollama_health()
        if not health["reachable"]:
            st.error(
                f"Cannot run workflow because Ollama is unreachable ({health.get('error')}). "
                f"Please start Ollama and make sure `{OLLAMA_MODEL}` is pulled."
            )
            return

        with st.status("Running 5-agent workflow (Planner → Retriever → Analysis → Writer → Supervisor)...", expanded=True) as status_box:
            def on_progress(agent_name: str, update: dict) -> None:
                trace = update.get("agent_trace") or []
                latest = trace[-1]["summary"] if trace else "Done"
                status_box.write(f"**{agent_name}**: {latest}")

            try:
                result = run_research_workflow(
                    request=req,
                    indexer=indexer,
                    progress_callback=on_progress,
                )
                st.session_state["workflow_result"] = result
                st.session_state["edited_report"] = result.get("report_draft", "")
                st.session_state["human_approved_export"] = False
                checklist_items = result.get("evidence_checklist") or []
                st.session_state["checklist_df"] = pd.DataFrame(
                    [
                        {
                            "Include": item.get("approved_for_export", True),
                            "ID": item.get("finding_id", ""),
                            "Finding": item.get("finding", ""),
                            "Supporting Sources": ", ".join(item.get("supporting_sources") or []),
                            "Status": item.get("support_status", "Supported"),
                            "Notes": item.get("notes", ""),
                        }
                        for item in checklist_items
                    ]
                )
                status_box.update(
                    label="Workflow complete! Review the Evidence Checklist below before exporting.",
                    state="complete",
                    expanded=False,
                )
            except Exception as exc:
                logger.exception("Workflow execution error")
                status_box.update(label="Workflow failed", state="error")
                st.error(f"Workflow error: {exc}")
                return

    result = st.session_state.get("workflow_result")
    if not result:
        st.info(
            "Select or upload documents in the sidebar, enter a research question above, "
            "and click **Run Multi-Agent Research**."
        )
        return

    review = result.get("supervisor_review") or {}
    analysis = result.get("analysis") or {}
    evidence = result.get("evidence") or []

    # Top KPI strip
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Supervisor Verdict", "APPROVED" if review.get("approved") else "ESCALATED")
    k2.metric("Grounding Score", f"{int(round(review.get('grounding_score', 0) * 100))}%")
    k3.metric("Verified Citations", len(review.get("verified_citations") or []))
    k4.metric("Evidence Passages", len(evidence))
    k5.metric(
        "Export Gate",
        "UNLOCKED" if st.session_state["human_approved_export"] else "REVIEW REQUIRED",
    )

    if review.get("escalation_required"):
        st.warning(
            f"**Supervisor Escalation Notice:** {review.get('escalation_reason') or review.get('feedback')} "
            "Please carefully verify the Evidence Checklist and report draft before approving export."
        )

    tab_review, tab_report, tab_plan, tab_trace, tab_eval = st.tabs(
        [
            "1. Evidence Review & Approval",
            "2. Report Preview & Export",
            "3. Research Plan & Tool Calls",
            "4. Agent Trace & Audit",
            "5. Retrieval & Grounding Eval",
        ]
    )

    with tab_review:
        st.subheader("Step 1 of 2: Review Evidence Checklist Before Exporting")
        st.caption(
            "Inspect each key finding and its supporting source citations. "
            "Uncheck **Include** for any finding you want excluded, then click **Approve Evidence & Unlock Export**."
        )
        df = st.session_state.get("checklist_df")
        if df is not None and not df.empty:
            edited_df = st.data_editor(
                df,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Include": st.column_config.CheckboxColumn("Include", default=True),
                    "ID": st.column_config.TextColumn("ID", width="small", disabled=True),
                    "Finding": st.column_config.TextColumn("Key Finding", width="large"),
                    "Supporting Sources": st.column_config.TextColumn("Sources", width="medium"),
                    "Status": st.column_config.SelectboxColumn(
                        "Status", options=["Supported", "Partial", "Unsupported"]
                    ),
                },
                key="evidence_editor",
            )
            st.session_state["checklist_df"] = edited_df
        else:
            st.warning("No structured checklist items were generated.")

        reviewed_checklist = _build_reviewed_checklist()
        approved_count = sum(1 for item in reviewed_checklist if item["approved_for_export"])

        gate_c1, gate_c2 = st.columns([2, 3])
        with gate_c1:
            if st.button(
                f"Approve Evidence & Unlock Export ({approved_count}/{len(reviewed_checklist)} findings)",
                type="primary",
                use_container_width=True,
            ):
                st.session_state["human_approved_export"] = True
                st.success("Evidence approved! Open Tab **2. Report Preview & Export** to download or save.")
        with gate_c2:
            if st.session_state["human_approved_export"]:
                st.info("Human verification recorded. Export options are unlocked in Tab 2.")
            else:
                st.warning("Export is currently locked until you approve the Evidence Checklist.")

        st.divider()
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### Conflicting Information")
            conflicts = analysis.get("conflicts") or []
            if conflicts:
                for item in conflicts:
                    st.warning(item)
            else:
                st.success("No direct contradictions detected across retrieved passages.")
        with c2:
            st.markdown("#### Missing Information & Gaps")
            gaps = analysis.get("missing_information") or []
            if gaps:
                for item in gaps:
                    st.info(item)
            else:
                st.write("No critical gaps flagged.")

        st.markdown("#### Retrieved Source Passages")
        for ev in evidence:
            badge = "Mock API" if ev.get("origin") == "mock_api" else "Document"
            dist_txt = f" | distance={ev['distance']:.4f}" if ev.get("distance") is not None else ""
            with st.expander(
                f"[{ev.get('evidence_id', '?')}] {ev['source']} — Page {ev['page']} ({badge}{dist_txt})"
            ):
                st.write(ev["text"])

    with tab_report:
        st.subheader("Step 2 of 2: Report Preview & Export")

        if review.get("unverified_citations"):
            st.error(f"Unverified citations flagged: {', '.join(review['unverified_citations'])}")
        if review.get("unsupported_claims"):
            st.warning(f"Unsupported claims flagged: {'; '.join(review['unsupported_claims'])}")

        edit_mode = st.toggle("Edit report draft before export", value=False)
        if edit_mode:
            st.session_state["edited_report"] = st.text_area(
                "Markdown Report Editor",
                value=st.session_state["edited_report"],
                height=500,
            )
        else:
            st.markdown(st.session_state["edited_report"])

        reviewed_checklist = _build_reviewed_checklist()

        st.divider()
        st.markdown("#### Export Approved Report")
        if not st.session_state["human_approved_export"]:
            st.warning(
                "Export locked (Human-in-the-Loop Safeguard): Review the Evidence Checklist in "
                "**Tab 1** and click **Approve Evidence & Unlock Export** first."
            )
        else:
            compiled_md = build_export_markdown(
                report_text=st.session_state["edited_report"],
                evidence_checklist=reviewed_checklist,
                supervisor_review=review,
                include_only_approved=True,
            )

            col_e1, col_e2, col_e3 = st.columns(3)
            with col_e1:
                st.download_button(
                    "Download Markdown (.md)",
                    data=compiled_md,
                    file_name="research_report.md",
                    mime="text/markdown",
                    use_container_width=True,
                )
                if st.button("Save .md to outputs/", use_container_width=True):
                    saved = export_markdown(
                        st.session_state["edited_report"], reviewed_checklist, review
                    )
                    st.success(f"Saved: `{saved}`")

            with col_e2:
                docx_path = export_docx(
                    st.session_state["edited_report"],
                    reviewed_checklist,
                    review,
                    output_path=Path("outputs") / "_latest_preview.docx",
                )
                st.download_button(
                    "Download Word (.docx)",
                    data=docx_path.read_bytes(),
                    file_name="research_report.docx",
                    mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    use_container_width=True,
                )
                if st.button("Save .docx to outputs/", use_container_width=True):
                    saved = export_docx(
                        st.session_state["edited_report"], reviewed_checklist, review
                    )
                    st.success(f"Saved: `{saved}`")

            with col_e3:
                json_path = export_json(
                    {
                        "question": result.get("question"),
                        "objective": result.get("objective"),
                        "subtasks": result.get("subtasks"),
                        "evidence_checklist": reviewed_checklist,
                        "supervisor_review": review,
                        "report_markdown": st.session_state["edited_report"],
                    },
                    output_path=Path("outputs") / "_latest_preview.json",
                )
                st.download_button(
                    "Download Structured JSON (.json)",
                    data=json_path.read_bytes(),
                    file_name="research_report.json",
                    mime="application/json",
                    use_container_width=True,
                )

    with tab_plan:
        st.subheader("Research Objective & Planned Sub-Tasks")
        st.write(f"**Objective:** {result.get('objective', '')}")
        for task in result.get("subtasks") or []:
            st.markdown(f"- **{task['id']}. {task['title']}** — Search query: `{task['search_query']}`")

        st.subheader("Tool Executions")
        tool_calls = result.get("tool_calls") or []
        if tool_calls:
            st.dataframe(pd.DataFrame(tool_calls), use_container_width=True, hide_index=True)

    with tab_trace:
        st.subheader("Multi-Agent Execution Trace")
        for step in result.get("agent_trace") or []:
            st.markdown(f"- **{step['agent']}**: {step['summary']}")
        st.subheader("Supervisor Audit Details")
        st.json(review)

    with tab_eval:
        st.subheader("Current Report Groundedness Metrics")
        grounding_metrics = evaluate_report_groundedness(result)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Citation Precision", f"{int(grounding_metrics['citation_precision'] * 100)}%")
        m2.metric("Verified / Total Citations", f"{grounding_metrics['verified_inline_citations']}/{grounding_metrics['total_inline_citations']}")
        m3.metric("Checklist Support Ratio", f"{int(grounding_metrics['checklist_support_ratio'] * 100)}%")
        m4.metric("Indexed Doc Coverage", f"{int(grounding_metrics['indexed_doc_coverage'] * 100)}%")

        st.divider()
        st.subheader("RAG Retrieval Benchmark (Phase 5)")
        if st.button("Run Retrieval Quality Benchmark"):
            st.session_state["eval_benchmark"] = evaluate_retrieval_quality(indexer)

        bench = st.session_state.get("eval_benchmark")
        if bench:
            b1, b2, b3 = st.columns(3)
            b1.metric("Benchmark Cases", bench["cases_evaluated"])
            b2.metric("Avg Source Recall", f"{int(bench['avg_source_recall'] * 100)}%")
            b3.metric("Avg Key-Term Recall", f"{int(bench['avg_term_recall'] * 100)}%")
            st.dataframe(pd.DataFrame(bench["details"]), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
