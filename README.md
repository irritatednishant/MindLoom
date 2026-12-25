# Mindloom

**Mindloom** is an Agentic Retrieval-Augmented Generation (RAG) platform built with **FastAPI**, **LangGraph**, **Qdrant**, **FlashRank**, **Groq**, **NeMo Guardrails**, and **Streamlit**.

Unlike naive RAG pipelines that trigger vector search on every message, Mindloom uses a stateful **Planner → Retriever → Responder** graph with conversation memory, a two-layer safety and topic guardrail gate, local cross-encoder reranking, and Server-Sent Events (SSE) token streaming. It is currently tailored for **Odoo documentation** (`data/odoo documentation/`) and can be adapted to any enterprise knowledge base.

---

## Architecture

Every incoming request passes through two sequential gates before reaching the user:

```mermaid
flowchart LR
    U([User / Streamlit UI]) --> API[FastAPI Backend]
    API --> G1{Layer 1: LLM Topic Classifier}
    G1 -- Off-topic --> B1([Canned Redirect])
    G1 -- On-topic / Greeting --> G2{Layer 2: NeMo Guardrails\noptional}
    G2 -- Jailbreak / PII / Harmful --> B2([Hard Block])
    G2 -- Clean --> P[Planner Node]
    P -- Conversational / Memory --> Rsp[Responder Node]
    P -- Technical Query --> Ret[Retriever Node\nQdrant Top 15 -> FlashRank Top 5]
    Ret --> Rsp
    Rsp --> Out([Response + Plan + Sources])
```

### How It Works

1. **Gate 1 — Guardrails (`src/guardrails/rails.py`)**:
   - **Layer 1 (Topic Classifier)**: A fast Groq LLM check ensures the query is related to Odoo documentation or is a greeting/small-talk, blocking off-topic queries before retrieval runs.
   - **Layer 2 (NeMo LLMRails, optional)**: Controlled by `ENABLE_NEMO_GUARDRAILS=true`, runs Colang 1.0 rules (`src/guardrails/colang_rules.py`) to block jailbreaks, prompt injections, harmful content, PII sharing, and system-prompt leak attempts.
2. **Gate 2 — LangGraph Agent (`src/agents/graph.py`)**:
   - **Planner (`src/agents/nodes/planner.py`)**: Evaluates conversation history (`thread_id` via `MemorySaver`) and the latest message to either mark it `CONVERSATIONAL` (skipping retrieval) or rewrite it into a focused search query.
   - **Retriever (`src/agents/nodes/retriever.py`)**: Runs cosine similarity search in Qdrant (`limit=15`) and refines results locally using FlashRank (`top_n=5`).
   - **Responder (`src/agents/nodes/responder.py`)**: Synthesizes the final answer with Groq (`ChatGroq`), grounding technical responses in retrieved context (capped at 2,500 characters to fit Groq TPM limits) and conversational responses in thread memory.

---

## Key Features

- **Agentic Intent Routing**: Skips unnecessary vector lookups for greetings and memory-based follow-ups while refining technical queries before search.
- **Hybrid Embedding Pipeline (`src/retrieval/embeddings.py`)**: Uses Google `gemini-embedding-2-preview` (3072-dim) with exponential-backoff retries, and automatically probes and falls back to local `sentence-transformers` (`all-mpnet-base-v2`, 768-dim) if `GEMINI_API_KEY` is unavailable or unreachable.
- **Local Semantic Reranking (`src/retrieval/ranking_service.py`)**: Re-scores Qdrant candidates locally with FlashRank (`ms-marco-MiniLM-L-6-v2` ONNX) for higher precision without external reranker API latency.
- **Multi-Format Ingestion (`src/ingestion/processor.py`)**: Recursively ingests `.pdf` (`pypdf` with `pdfplumber` fallback for blank/complex pages), `.html`/`.htm` (`BeautifulSoup`), `.txt`, and `.docx`/`.pptx` (`unstructured`), chunks by paragraph (`chunk_size=1500`), caches parsed JSON under `processed_data/`, and upserts vectors to Qdrant.
- **Real-Time Streaming & UI**: FastAPI `/stream` SSE endpoint streams responder tokens alongside `plan` and `sources` metadata to the Streamlit chat interface (`ui/app.py`).
- **Observability**: Instrumented across API endpoints, ingestion, guardrails, retrieval, and LLM nodes with **Pydantic Logfire**.

---

## Project Structure

```text
RAG_project/
├── main.py                        # FastAPI app (/query, /stream, /graph) + unified launcher
├── pyproject.toml                 # Project metadata & dependencies (uv / pip)
├── requirements.txt               # Pip requirements reference
├── graph.png                      # Generated LangGraph workflow diagram
├── ui/
│   └── app.py                     # Streamlit chat UI (connects to :8000/stream)
├── src/
│   ├── config/config.py           # Environment-backed Settings
│   ├── agents/
│   │   ├── graph.py               # LangGraph StateGraph + MemorySaver checkpointer
│   │   ├── state.py               # AgentState TypedDict
│   │   └── nodes/
│   │       ├── planner.py         # Conversational vs. technical intent router
│   │       ├── retriever.py       # Qdrant search + FlashRank reranking
│   │       └── responder.py       # Final answer synthesis via Groq
│   ├── guardrails/
│   │   ├── rails.py               # Two-layer guard() entrypoint
│   │   └── colang_rules.py        # NeMo Colang 1.0 & YAML rail definitions
│   ├── ingestion/
│   │   ├── processor.py           # CLI & pipeline for parsing, chunking, and indexing
│   │   ├── chunking/splitter.py   # Paragraph-aware text chunker
│   │   ├── connectors/            # Connector interfaces (base_connector.py)
│   │   └── loaders/               # pdf.py, html.py, text.py, office.py
│   ├── retrieval/
│   │   ├── embeddings.py          # Gemini embeddings + all-mpnet-base-v2 fallback
│   │   ├── qdrant_service.py      # Qdrant query_points search wrapper
│   │   └── ranking_service.py     # FlashRank cross-encoder reranker
│   ├── llm/groq_service.py        # Direct Groq chat helper
│   └── auth/models.py             # Pydantic RBAC schemas (Role, Department, UserContext)
├── data/                          # Raw source documents (e.g., Odoo 19 docs)
├── processed_data/                # Cached parsed/chunked JSON outputs
└── reference_docs/                # Architecture, env, reranking, guardrails & eval guides
```

---

## Prerequisites & Installation

- **Python**: `>= 3.12`
- **Package Manager**: [`uv`](https://docs.astral.sh/uv/) (recommended) or `pip`

### Using `uv` (Recommended)

```bash
uv sync
```

### Using `pip`

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> **macOS ARM / Python 3.12 Note:** `transformers` is pinned to `>=4.41,<5` in `pyproject.toml` and `requirements.txt` to avoid import hangs on macOS Apple Silicon with Python 3.12.

---

## Configuration

Create a `.env` file in the project root with the following environment variables:

| Variable | Required | Default | Description |
| :--- | :--- | :--- | :--- |
| `GROQ_API_KEY` | **Yes** | — | Primary Groq API key used by the planner, responder, and topic classifier (`main.py` raises on startup if missing). |
| `QDRANT_CLUSTER_ENDPOINT` | **Yes** (for retrieval/ingestion) | — | Qdrant cluster URL (e.g., `https://<cluster>.cloud.qdrant.io:6333` or local Qdrant URL). |
| `QDRANT_API_KEY` | For Qdrant Cloud | — | Qdrant API key. |
| `GROQ_MODEL` | No | `openai/gpt-oss-120b` | Groq model identifier used for reasoning and guard classification. |
| `GROQ_FALLBACK_API_KEY` | No | — | Secondary Groq API key stored in `Settings`. |
| `GEMINI_API_KEY` | No | — | Google Gemini key for `gemini-embedding-2-preview` (3072-dim). If omitted or unreachable, falls back to local `all-mpnet-base-v2` (768-dim). |
| `ENABLE_NEMO_GUARDRAILS` | No | `false` | Set to `true` to enable Layer 2 NeMo `LLMRails` alongside the LLM topic classifier. |
| `LOGFIRE_TOKEN` | No | — | Pydantic Logfire token. Telemetry is sent automatically when present (`send_to_logfire="if-token-present"`). |

> **Important:** Ensure the Qdrant collection (`enterprise_rag`) vector dimension matches the embedding model in use (`3072` for Gemini vs. `768` for `all-mpnet-base-v2`). If switching embedding models, re-ingest with `--wipe`.

---

## Usage

### 1. Ingest Documents into Qdrant

Run the ingestion pipeline against a directory of documents (`.pdf`, `.html`, `.htm`, `.txt`, `.docx`, `.pptx`):

```bash
# Ingest all subfolders under data/ and recreate the Qdrant collection
uv run python -m src.ingestion.processor data --wipe

# Or ingest a specific folder with an explicit source_type label
uv run python -m src.ingestion.processor "data/odoo documentation" odoo
```

Parsed chunks are saved locally as JSON under `processed_data/<source_type>/` and indexed into the `enterprise_rag` Qdrant collection.

### 2. Start Mindloom (API + UI)

```bash
# Starts FastAPI backend (http://localhost:8000) and Streamlit UI (http://localhost:8501)
uv run python main.py
```

Additional launcher flags:

```bash
uv run python main.py --no-ui       # Start only the FastAPI backend
uv run python main.py --no-reload   # Start backend + UI without uvicorn hot-reload
```

You can also regenerate the workflow diagram (`graph.png`) directly:

```bash
uv run python -m src.agents.graph
```

---

## API Reference

Once the backend is running at `http://localhost:8000`:

| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `/` | `GET` | Health check returning API status. |
| `/graph` | `GET` | Returns the compiled LangGraph workflow as a Mermaid PNG (`image/png`). |
| `/query` | `POST` | Synchronous RAG endpoint returning `question`, `answer`, `thought_process`, `status`, and `sources`. |
| `/stream` | `POST` | SSE endpoint streaming `{"token": "..."}` chunks and `{"metadata": {"plan": ..., "sources": ...}}` events, ending with `[DONE]`. |

### Example Request (`POST /query`)

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"q": "How do I configure manufacturing in Odoo?", "thread_id": "user-123"}'
```

---

## Additional Modules & Reference Docs

- **RBAC Schemas (`src/auth/models.py`)**: Defines `Role` (`admin`, `employee`), `Department` (`general`, `hr`, `engineering`, `finance`, `sales`, `legal`), and `UserContext` data contracts for future department-scoped document filtering.
- **Reference Documentation (`reference_docs/`)**: Contains design guides covering ingestion, node intelligence, Logfire/LangSmith observability, FlashRank reranking, guardrails, LLM gateways, and RAGAS/DeepEval evaluation workflows.
