<div align="center">

# 🔁 Agentic Loop

### Agentic RAG with Query Decomposition & Grounded Step-Back Retrieval

*A compact, production-style Retrieval-Augmented Generation agent that **thinks before it answers** — decomposing questions, retrieving iteratively, grading its own evidence, and reflecting until the context is sufficient.*

<br/>

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3.x-000000?logo=flask&logoColor=white)
![FAISS](https://img.shields.io/badge/FAISS-vector%20search-005571)
![OpenAI Compatible](https://img.shields.io/badge/LLM-OpenAI--compatible-412991?logo=openai&logoColor=white)
![Swagger](https://img.shields.io/badge/API-Swagger%20UI-85EA2D?logo=swagger&logoColor=black)
![License](https://img.shields.io/badge/License-MIT-blue)

</div>

---

## 📖 Overview

**Agentic Loop** is a self-contained Agentic RAG system written in plain, readable
Python. It is backed by **any OpenAI-compatible LLM server** (vLLM, LM Studio,
Ollama, T-Systems LLM Hub, Azure OpenAI, …) and a local **FAISS** vector index,
and is exposed through a **Flask REST API** with an interactive **Swagger UI** and
a professional single-page web frontend that visualises every step of the pipeline.

Unlike a single-shot RAG call, the agent runs a **closed feedback loop**: it breaks
a question into focused sub-queries, retrieves and grades evidence, decides whether
the evidence is *sufficient*, and only then generates a grounded, cited answer.

### ✨ Key features

| Capability | Description |
|---|---|
| 🧩 **Query decomposition** | Splits multi-part questions (e.g. *"customer name **and** locations"*) into focused sub-queries so each fact gets its own retrieval pass. |
| 🪜 **Grounded step-back** | Reformulates queries with document-like synonyms/keywords to widen recall — without drifting into abstract meta-questions. |
| 🧪 **Self-grading** | An LLM relevance grader filters out irrelevant chunks; a sufficiency check decides whether to loop again. |
| ♻️ **Reflective loop** | Iterates up to `max_iterations`, accumulating a de-duplicated context pool. |
| 🛟 **Raw-chunk fallback** | If the grader over-filters, raw retrieved chunks are still passed to the LLM so real answers aren't lost. |
| 📎 **Grounded answers** | Answers strictly from context with inline `[source]` citations; says so honestly when info is missing. |
| 🔍 **Full transparency** | Every `/ask` returns a step-by-step `trace` of the loop, rendered live in the UI. |
| 🔌 **Pluggable backend** | Point `config.yaml` at any OpenAI-compatible chat + embeddings server. |

---

## 🏗️ Agent architecture

```mermaid
flowchart TB
    subgraph Client["🖥️ Clients"]
        UI["Web UI<br/>(templates/index.html)"]
        CLI["CLI<br/>(client.py)"]
        EXT["External app<br/>(import run_agent)"]
    end

    subgraph API["🌐 Flask API — app.py"]
        H["GET /health"]
        I["POST /ingest"]
        A["POST /ask"]
    end

    subgraph Core["🧠 Agent core — agent/"]
        ING["ingest.py<br/>load · chunk · embed"]
        QT["query_transform.py<br/>decompose · reformulate"]
        AG["agentic_rag.py<br/>the loop / brain"]
        GR["grader.py<br/>relevance · sufficiency"]
        VS["vector_store.py<br/>FAISS index"]
        LLM["llm_client.py<br/>chat · embed"]
        CFG["config.py + config.yaml"]
    end

    subgraph Ext["☁️ External"]
        SRV["OpenAI-compatible<br/>LLM + Embeddings server"]
        DISK["💾 storage/<br/>index.faiss + chunks.pkl"]
    end

    UI --> API
    CLI --> API
    EXT -.direct import.-> AG

    I --> ING
    A --> AG

    ING --> VS
    AG --> QT
    AG --> GR
    AG --> VS
    QT --> LLM
    GR --> LLM
    AG --> LLM
    ING --> LLM

    LLM --> SRV
    VS --> DISK
    CFG -.config.-> LLM
    CFG -.config.-> VS

    classDef api fill:#e8f0ff,stroke:#3257f0,color:#1a2b6b;
    classDef core fill:#eafaf1,stroke:#1f9d6b,color:#0c5132;
    classDef ext fill:#fff5e6,stroke:#d98b00,color:#7a4d00;
    class H,I,A api;
    class ING,QT,AG,GR,VS,LLM,CFG core;
    class SRV,DISK ext;
```

---

## 🔄 Sequence diagram — the agentic loop (`POST /ask`)

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant API as Flask API (/ask)
    participant Agent as agentic_rag.run_agent
    participant QT as query_transform
    participant VS as vector_store (FAISS)
    participant Grader as grader
    participant LLM as LLM server

    User->>API: POST /ask { "query": "..." }
    API->>Agent: run_agent(query)

    Agent->>QT: decompose_query(query)
    QT->>LLM: split into sub-queries
    LLM-->>QT: ["sub-query 1", "sub-query 2", ...]
    QT-->>Agent: sub_queries

    loop until sufficient OR max_iterations
        alt iteration > 0
            Agent->>QT: reformulate_query(sub-queries, level)
            QT->>LLM: grounded synonym rewrite
            LLM-->>QT: rewritten queries
        end
        Agent->>VS: search(each query)
        VS-->>Agent: candidate chunks
        Agent->>Grader: is_relevant(chunk, query)
        Grader->>LLM: YES / NO grade
        LLM-->>Grader: relevance
        Grader-->>Agent: relevant chunks
        Agent->>Agent: accumulate (de-dup) into context pool
        Agent->>Grader: is_sufficient(context, query)
        Grader->>LLM: YES / NO
        LLM-->>Grader: sufficiency
        Grader-->>Agent: sufficient?
    end

    opt context pool empty
        Agent->>VS: raw search per sub-query (fallback)
        VS-->>Agent: raw chunks
    end

    Agent->>LLM: generate grounded answer (context only + cite sources)
    LLM-->>Agent: answer
    Agent-->>API: { answer, sources, iterations, trace }
    API-->>User: 200 JSON response
```

---

## 📂 Directory structure

```
Agentic-Loop/
├── agent/                  # 🧠 the agent (all core logic lives here)
│   ├── config.yaml         # ← set your LLM base URL, model & params here
│   ├── config.py           # loads config.yaml (env vars can override)
│   ├── llm_client.py       # OpenAI-compatible chat + embeddings client
│   ├── vector_store.py     # FAISS index (build / save / load / search)
│   ├── ingest.py           # read data/, chunk, embed, build index (+ upload)
│   ├── query_transform.py  # query decomposition + grounded step-back
│   ├── grader.py           # relevance grading + sufficiency check
│   └── agentic_rag.py      # the agentic loop (the "brain")
├── templates/
│   └── index.html          # single-page professional web UI
├── static/
│   ├── css/styles.css      # light, professional theme
│   └── js/app.js           # frontend logic (pipeline + loop visualisation)
├── data/                   # ← drop your .txt / .md / .pdf files here
├── storage/                # FAISS index saved here (auto-created)
├── app.py                  # Flask API + web frontend (health / ingest / ask)
├── client.py               # CLI client for the API
├── requirements.txt
└── README.md
```

---

## ⚙️ Configuration

All settings live in **[agent/config.yaml](agent/config.yaml)** — the single
source of truth. Point it at your OpenAI-compatible server:

```yaml
llm:
  base_url: "http://localhost:8000/v1"   # your server (OpenAI-compatible)
  model: "my-custom-llm"                 # your chat model name
  api_key: "sk-..."                      # any non-empty value if unused
  temperature: 0.0
  max_tokens: 5000

embeddings:
  model: "my-embedding-model"            # your embedding model name

retrieval:
  top_k: 3                               # chunks fetched per query
  chunk_size: 1500                       # characters per chunk
  chunk_overlap: 100                     # overlap between chunks
  index_dir: "storage"                   # where the FAISS index is saved
  data_dir: "data"                       # where source documents live

agent:
  max_iterations: 3                      # max retrieve→reflect loops
```

Any of these can be overridden **without editing the file** using environment
variables:

| Variable | Overrides |
|---|---|
| `LLM_BASE_URL` | `llm.base_url` |
| `LLM_MODEL` | `llm.model` |
| `EMBEDDING_MODEL` | `embeddings.model` |
| `OPENAI_API_KEY` | `llm.api_key` |

---

## 🚀 Quickstart

```bash
# 1. Create a virtual environment & install dependencies
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Configure your LLM in agent/config.yaml (see above)

# 3. Start the server (Flask, port 5001)
python app.py
```

Then open:

- 🌐 **Web UI** → <http://localhost:5001/>
- 📜 **Swagger UI** → <http://localhost:5001/apidocs>

> **Note:** Port `5001` is used to avoid clashing with macOS AirPlay on `5000`.

---

## 🔌 API reference

Base URL: `http://localhost:5001`

### `GET /health`

Liveness check that echoes the active LLM / embedding configuration.

```bash
curl http://localhost:5001/health
```

```json
{
  "status": "ok",
  "llm_base_url": "http://localhost:8000/v1",
  "llm_model": "my-custom-llm",
  "embedding_model": "my-embedding-model"
}
```

---

### `POST /ingest`

(Re)builds the FAISS index. Optionally **upload** one or more documents
(`multipart/form-data`); otherwise it indexes whatever already exists in `data/`.

| | |
|---|---|
| **Content-Type** | `multipart/form-data` |
| **Field** | `files` *(optional, repeatable)* — `.txt` / `.md` / `.pdf` |

```bash
# Re-index existing files in data/
curl -X POST http://localhost:5001/ingest

# Upload & index new documents
curl -X POST http://localhost:5001/ingest \
     -F "files=@./docs/handbook.pdf" \
     -F "files=@./docs/notes.md"
```

```json
{
  "status": "ok",
  "uploaded": ["handbook.pdf", "notes.md"],
  "files": ["handbook.pdf", "notes.md"],
  "chunks": 42,
  "steps": [
    { "name": "Scan knowledge base",  "detail": "Found 2 supported file(s)..." },
    { "name": "Read & extract text",  "detail": "Extracted text from..." },
    { "name": "Split into chunks",    "detail": "Created 42 chunks..." },
    { "name": "Generate embeddings",  "detail": "Embedded 42 chunks (dim 1024)..." },
    { "name": "Build vector index",   "detail": "Built FAISS cosine index..." }
  ]
}
```

| Status | Meaning |
|---|---|
| `200` | Index built successfully. |
| `400` | No supported documents found in `data/`. |
| `503` | The LLM / embedding server is unreachable. |

---

### `POST /ask`

Runs the full agentic loop and returns a grounded, cited answer plus the trace.

| | |
|---|---|
| **Content-Type** | `application/json` |
| **Body** | `{ "query": "<your question>" }` |

```bash
curl -X POST http://localhost:5001/ask \
     -H "Content-Type: application/json" \
     -d '{"query": "What is the customer name and locations?"}'
```

```json
{
  "query": "What is the customer name and locations?",
  "answer": "The customer is Carl Zeiss AG ... [source.pdf]",
  "iterations": 2,
  "used_fallback": false,
  "sources": ["source.pdf"],
  "trace": [
    {
      "iteration": 1,
      "step_back_question": "customer name | customer locations",
      "specific_relevant": 3,
      "broad_relevant": 6,
      "relevant_chunks_added": 3,
      "context_pool_size": 3,
      "sufficient": false
    }
  ]
}
```

| Status | Meaning |
|---|---|
| `200` | Grounded answer with `sources`, `iterations`, and `trace`. |
| `400` | Missing `query` field. |
| `409` | Index not built yet — call `/ingest` first. |
| `503` | The LLM / embedding server is unreachable. |

---

## 🧱 Using the agent directly in an existing app

The agent is a plain Python package — you don't need the Flask layer to use it.
Import `run_agent` and call it directly from your own application, script, or
service.

```python
from agent.agentic_rag import run_agent
from agent.ingest import ingest

# (One-time) build the index from files in the configured data/ folder.
ingest()

# Ask a question — returns a dict with the answer, sources, and full trace.
result = run_agent("What is the customer name and locations?")

print(result["answer"])
print("Sources:", result["sources"])
print("Iterations:", result["iterations"])
for step in result["trace"]:
    print(step["iteration"], step["step_back_question"], "→", step["context_pool_size"])
```

**Configuration in code** — point the agent at any server via environment
variables *before* the first call (config is read once and cached):

```python
import os
os.environ["LLM_BASE_URL"]   = "https://my-llm-server/v1"
os.environ["LLM_MODEL"]      = "Llama-3.3-70B-Instruct"
os.environ["EMBEDDING_MODEL"] = "text-embedding-bge-m3"
os.environ["OPENAI_API_KEY"] = "sk-..."

from agent.agentic_rag import run_agent
print(run_agent("Summarise the document.")["answer"])
```

**Lower-level building blocks** are also reusable independently:

```python
from agent.vector_store import get_store          # FAISS search
from agent.query_transform import decompose_query  # split a question
from agent.grader import is_relevant, is_sufficient # LLM grading
from agent.llm_client import chat, embed           # raw model calls

chunks = get_store().search("pricing model", top_k=5)
subqs  = decompose_query("What is the price and the SLA?")
```

### 🖥️ CLI client

A ready-made command-line client ([client.py](client.py)) wraps the API:

```bash
python client.py health
python client.py ingest
python client.py ask "What is the agentic loop in RAG?"

# Target a different server:
API_URL=http://localhost:5001 python client.py health
```

---

## 🧠 How the loop works

```mermaid
flowchart LR
    Q["❓ Question"] --> D["🧩 Decompose<br/>into sub-queries"]
    D --> R["🔎 Retrieve<br/>(FAISS)"]
    R --> G["🧪 Grade<br/>relevance"]
    G --> ACC["♻️ Accumulate<br/>context pool"]
    ACC --> S{"Sufficient?"}
    S -- "No · step back" --> RF["🪜 Reformulate"]
    RF --> R
    S -- "Yes / max iters" --> GEN["✍️ Generate<br/>grounded answer"]
    GEN --> OUT["✅ Answer + sources + trace"]

    classDef step fill:#eafaf1,stroke:#1f9d6b,color:#0c5132;
    class D,R,G,ACC,RF,GEN step;
```

1. **Decompose** — split a multi-part question into focused sub-queries.
2. **Retrieve** — fetch chunks from FAISS for each query.
3. **Grade** — keep only chunks the LLM judges relevant (filter out junk).
4. **Accumulate** — merge relevant chunks into a de-duplicated context pool.
5. **Reflect** — if context is insufficient, reformulate (grounded step-back)
   and loop again.
6. **Generate** — once sufficient (or `max_iterations` reached), answer using
   **only** the gathered context, with inline `[source]` citations. A raw-chunk
   **fallback** ensures the LLM still receives context even if the grader
   over-filters.

Tune `top_k`, `chunk_size`, `chunk_overlap`, and `max_iterations` in
[agent/config.yaml](agent/config.yaml).

---

## 🛠️ Tech stack

| Layer | Technology |
|---|---|
| **API / web** | Flask · Flasgger (Swagger UI) · Jinja2 · vanilla JS |
| **Vector search** | FAISS (`IndexFlatIP`, L2-normalised → cosine) · NumPy |
| **LLM access** | `openai` SDK against any OpenAI-compatible server |
| **Documents** | `pypdf` for PDF text extraction |
| **Config** | PyYAML + environment-variable overrides |

---

## 📄 License

Released under the **MIT License**. See `LICENSE` for details.
