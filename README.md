# Intelligent Research & Report Generation Assistant

A local-first, multi-agent RAG research assistant built with **LangGraph**, **LangChain**, **Ollama (`qwen2.5:3b`)**, **ChromaDB**, **SentenceTransformers**, **PyMuPDF**, **python-docx**, and **Streamlit**.

Given a business question or research topic, the assistant decomposes the task, searches uploaded reference reports (`PDF`, `TXT`, `MD`), compares findings across sources, flags conflicting or missing information, drafts a structured report with configurable sections and source-level citations, audits every claim via a Supervisor Agent, and lets the user review an interactive **Evidence Checklist** before exporting to **Markdown (`.md`)**, **Word (`.docx`)**, or **JSON (`.json`)**.

---

## Architecture

```mermaid
flowchart LR
    U[User Query + Configurable Sections] --> P[Planner Agent]
    P --> R[Retriever Agent]
    R -->|search_documents / list_indexed_documents| V[(ChromaDB Vector Store)]
    R -->|fetch_business_benchmarks| M[Mock Business Benchmark API]
    R --> A[Analysis Agent]
    A --> W[Writer Agent]
    W --> S[Supervisor Agent]
    S -->|verify_citation + grounding audit| S
    S -->|Revision needed & revisions left| W
    S -->|Approved| UI[Evidence Review Checklist & Report Export]
```

### Multi-Agent Roles
1. **Planner Agent (`agents/planner.py`)**: Converts the business question and requested report sections into 4–5 focused, searchable sub-tasks.
2. **Retriever Agent (`agents/retriever.py`)**: Executes multi-query semantic search across ChromaDB via LangChain tools (`search_documents`, `list_indexed_documents`) and optionally enriches context with the clearly tagged Mock Business Benchmark API (`fetch_business_benchmarks`), deduplicating passages and preserving `(source, page)` citations.
3. **Analysis Agent (`agents/analysis.py`)**: Synthesizes retrieved evidence into key findings, cross-source comparisons/themes, conflicting information, missing information gaps, and a structured Evidence Checklist.
4. **Writer Agent (`agents/writer.py`)**: Generates a structured Markdown report honoring the user's configured sections with inline `[filename, p. X]` citations and explicit "Insufficient evidence" statements when data is absent.
5. **Supervisor Agent (`agents/supervisor.py`)**: Audits the draft report using deterministic citation verification (`verify_citation`) plus an LLM semantic grounding check. If unverified citations, missing sections, or unsupported claims are detected, it routes the draft back to the Writer Agent for revision (up to `max_revisions`).
6. **Workflow Controller (`workflow/graph.py`)**: Compiled LangGraph `StateGraph` managing state transitions, revision routing, and live progress callbacks.

### Tools & Mock APIs (`tools/`)
- `search_documents` (`tools/document_tools.py`): Semantic vector search over ChromaDB with optional source filtering.
- `list_indexed_documents` (`tools/document_tools.py`): Lists indexed documents, page counts, and chunk counts.
- `verify_citation` (`tools/document_tools.py`): Validates cited filenames and page numbers against indexed vector store metadata.
- `fetch_business_benchmarks` (`tools/mock_business_api.py`): Mock Business Benchmark API returning synthetic enterprise adoption/SLA/FinOps context tagged explicitly as `Mock_Business_Benchmarks_API`.

---

## Project Structure

```text
ReSearchAssistant/
├── app.py                        # Streamlit UI (upload, config, evidence review, preview & export)
├── main.py                       # CLI entry point
├── config.py                     # Centralized paths, model names, defaults
├── requirements.txt              # Python dependencies
├── agents/
│   ├── llm_factory.py            # ChatOllama factory + Ollama health check
│   ├── planner.py                # PlannerAgent
│   ├── retriever.py              # RetrieverAgent
│   ├── analysis.py               # AnalysisAgent
│   ├── writer.py                 # WriterAgent
│   └── supervisor.py             # SupervisorAgent
├── document_processor/
│   ├── loader.py                 # PDF (PyMuPDF), TXT, and MD loader
│   └── chunker.py                # Overlapping text chunker
├── vectorstore/
│   └── indexer.py                # ChromaDB persistent indexer & search
├── tools/
│   ├── document_tools.py         # LangChain RAG & citation tools
│   └── mock_business_api.py      # Mock Business Benchmark API tool
├── workflow/
│   └── graph.py                  # LangGraph 5-agent workflow controller
├── evaluation/
│   └── evaluator.py              # Retrieval recall & report groundedness evaluator (Phase 5)
├── exporter/
│   └── report_exporter.py        # Markdown, DOCX, and JSON exporters
├── schemas/
│   └── models.py                 # Pydantic v2 validation & data contracts
├── utils/
│   ├── logger.py                 # Console + rotating file logger
│   └── json_parser.py            # Resilient JSON extractor for local LLMs
├── data/documents/               # Sample & uploaded reference documents
├── outputs/                      # Saved exported reports
├── logs/                         # Runtime logs (research_assistant.log)
└── tests/                        # Pytest suite
```

---

## Setup Instructions

### 1. Prerequisites
- Python 3.12+
- [Ollama](https://ollama.com/) installed locally with `qwen2.5:3b` pulled:
  ```bash
  ollama pull qwen2.5:3b
  ollama serve
  ```

### 2. Virtual Environment & Dependencies
```powershell
cd D:\ReSearchAssistant
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 3. Index the Sample Documents
Sample documents are included in `data/documents/`:
- `AWS_Cloud_Overview_Sample.pdf`
- `Azure_Cloud_Overview_Sample.pdf`

To index or re-index them manually (also runs automatically in the UI/CLI if empty):
```powershell
.\venv\Scripts\python.exe -m vectorstore.indexer
```

---

## How to Run

### Option A: Interactive Streamlit Web UI (Recommended for Showcase)
```powershell
.\venv\Scripts\streamlit.exe run app.py
```
In the UI you can:
1. Upload additional `.pdf`, `.txt`, or `.md` documents in the sidebar and inspect indexed chunk counts.
2. Choose or customize report sections (e.g., *Executive Summary*, *Key Findings*, *Comparative Analysis*, *Conflicting Information & Gaps*, *Recommendations*).
3. Run the 5-agent LangGraph workflow with live step updates.
4. Review and edit the **Evidence Checklist** (`Include`, `Status`, `Supporting Sources`), inspect conflicts and missing gaps, and click **Approve Evidence & Unlock Export** (Human-in-the-Loop Safeguard).
5. Export the approved report as `.md`, `.docx`, or `.json` in Tab 2, and inspect retrieval & citation groundedness metrics in Tab 5.

### Option B: Command-Line Interface (CLI)
```powershell
.\venv\Scripts\python.exe main.py --question "Compare AWS and Microsoft Azure for enterprise cloud computing, security, and pricing." --export all --eval
```

### Option C: Run the Test Suite
```powershell
.\venv\Scripts\pytest.exe -v
```

---

## Sample Inputs

1. **Multi-source comparison**:
   > *"Compare AWS and Microsoft Azure for enterprise cloud computing, security, and pricing."*
2. **Architecture & hybrid cloud focus**:
   > *"How do AWS and Microsoft Azure differ in compute, storage, and hybrid cloud integration?"*
3. **Gap-detection query**:
   > *"What governance, pricing discount, or SLA details are supported vs. missing in our cloud documents?"*

---

## Limitations

- **Small local model (`qwen2.5:3b`)**: Optimized for fast local execution on consumer hardware; complex multi-document synthesis or strict JSON formatting may occasionally trigger fallback parsing.
- **Document scope**: Claims are strictly bounded to uploaded/indexed `.pdf`, `.txt`, and `.md` files (plus optional synthetic Mock Business API metrics when enabled). Scanned image-only PDFs without embedded text require OCR preprocessing.
- **Mock Business API**: `Mock_Business_Benchmarks_API` returns static synthetic reference benchmarks for demonstration purposes and is clearly tagged so it is never confused with primary uploaded documents.
- **Prototype scale**: Designed for small-to-medium local document collections in ChromaDB rather than high-concurrency multi-tenant production traffic.

### Live  Demo 
https://researchassistant12.streamlit.app/
