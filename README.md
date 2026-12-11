# DocMind

**Ask questions about your own documents and get answers with sources.**
Upload PDF, Word or Markdown files; DocMind indexes them into a vector database and answers in
natural language, citing the exact document and page every statement comes from.

![CI](https://img.shields.io/badge/CI-GitHub_Actions-2088FF?logo=githubactions&logoColor=white)
![Python](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-async-009688?logo=fastapi&logoColor=white)
![Qdrant](https://img.shields.io/badge/vector_DB-Qdrant-DC244C)
![Reflex](https://img.shields.io/badge/UI-Reflex_(pure_Python)-6E56CF)

| Light | Dark |
|---|---|
| ![chat](docs/img/chat_light.png) | ![chat dark](docs/img/chat_dark.png) |

## Features

- **Grounded answers with citations.** The model only sees retrieved chunks and cites them as `[1]`, `[2]`; hover a citation to see the source passage, file and page.
- **Multilingual.** Multilingual embeddings: ask in Russian about English documents and vice versa.
- **Streaming.** Answers arrive token by token over Server-Sent Events.
- **Swappable LLM.** Claude (default), any local model through Ollama, or an offline extractive mode for demos and tests.
- **Optional reranking.** A cross-encoder re-scores the top candidates for higher precision.
- **Per-document filters.** Restrict a question to selected documents.
- **Idempotent ingestion.** Re-uploading a file replaces its old chunks (deterministic chunk ids).
- **Measured quality.** Retrieval metrics (hit rate, MRR) and RAGAS answer metrics (faithfulness, context recall).
- **Pure-Python UI** built with [Reflex](https://reflex.dev), light and dark themes.

## Architecture

```mermaid
flowchart LR
    subgraph UI["Reflex UI (Python)"]
        U[Upload / Chat]
    end
    subgraph API["FastAPI (async)"]
        R1["POST /documents"]
        R2["POST /ask/stream (SSE)"]
    end
    subgraph Ingestion
        L["Loaders<br/>PyMuPDF · python-docx · Markdown"] --> C["Recursive chunker<br/>with overlap"]
    end
    subgraph Retrieval
        E["Embedder<br/>sentence-transformers"] --> Q[("Qdrant")]
        Q --> RR["Cross-encoder<br/>reranker (optional)"]
    end
    LLM["LLM<br/>Claude · Ollama"]

    U -- HTTP --> R1 --> L
    C --> E
    U -- SSE --> R2 --> E
    RR --> P["Prompt with<br/>numbered sources"] --> LLM --> R2
```

**Ask flow:** question → embedding → top-k similar chunks in Qdrant → (rerank) → prompt with numbered
`<source>` blocks → the LLM streams an answer that cites `[n]` → the UI renders the answer and
citation cards.

### Project layout

```
src/docmind/
├── ingestion/        loaders (PDF/DOCX/MD/TXT) and the recursive chunker
├── llm/              LLM protocol + Anthropic, Ollama and offline implementations
├── api/              FastAPI app, request/response schemas
├── embeddings.py     Embedder protocol, sentence-transformers and hashing backends
├── vectorstore.py    Qdrant wrapper (upsert, filtered search, delete, list)
├── retrieval.py      dense retrieval + optional cross-encoder reranking
├── rag.py            RAGService: ingest, search, stream cited answers
├── container.py      builds the object graph from settings
└── cli.py            `docmind ingest` / `docmind ask`
ui/                   Reflex web app (talks to the API over HTTP)
eval/                 labelled questions + evaluation script
tests/                unit and API tests (run offline, no model downloads)
```

Design choices worth noting:

- **Protocols instead of a framework.** Embedder, LLM and reranker are small `Protocol`s, so each backend is swappable and the pipeline is tested with in-process fakes. The RAG logic is ~150 lines you can read end to end, with no LangChain/LlamaIndex magic in between.
- **Async API, sync compute.** Endpoints are `async`; CPU-bound embedding runs in a worker thread so the event loop keeps serving streams.
- **Prompt-injection hygiene.** Document text goes into delimited `<source>` blocks and the system prompt tells the model to treat it as data.

## Quick start

### Docker (everything in one command)

```bash
cp .env.example .env          # put your ANTHROPIC_API_KEY here
docker compose up --build
```

Open http://localhost:3000 for the UI and http://localhost:8000/docs for the API docs.

Local LLM instead of Claude:

```bash
docker compose --profile local up --build
docker compose exec ollama ollama pull llama3.1:8b
# set DOCMIND_LLM_PROVIDER=ollama in .env and restart the api service
```

### Local development

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
docker run -d -p 6333:6333 qdrant/qdrant                # or DOCMIND_QDRANT_URL=":memory:"

uvicorn docmind.api.main:app --reload                   # API on :8000
cd ui && pip install -r requirements.txt && reflex run  # UI on :3000
```

No API key? Run fully offline: `DOCMIND_LLM_PROVIDER=fake` answers by quoting the best source.
(The screenshots above were taken in this mode.)

### CLI

```bash
docmind ingest ./sample_docs
docmind ask "How many vacation days can be carried over?"
```

## API

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Status, number of indexed chunks, active LLM |
| `POST` | `/documents` | Upload one or more files (multipart) |
| `GET` | `/documents` | List indexed documents |
| `DELETE` | `/documents/{doc_id}` | Remove a document |
| `POST` | `/search` | Semantic search, returns scored chunks |
| `POST` | `/ask` | Answer with citations (JSON) |
| `POST` | `/ask/stream` | Same, streamed as SSE: `citations`, `token`…, `done` |

```bash
curl -F "files=@sample_docs/vacation_policy.md" localhost:8000/documents
curl -X POST localhost:8000/ask -H "Content-Type: application/json" \
     -d '{"question": "How many vacation days do I get?"}'
```

## Configuration

All settings are environment variables with the `DOCMIND_` prefix (see [.env.example](.env.example)).

| Variable | Default | |
|---|---|---|
| `DOCMIND_LLM_PROVIDER` | `anthropic` | `anthropic`, `ollama` or `fake` |
| `DOCMIND_ANTHROPIC_MODEL` | `claude-opus-5-5` | Any Claude model id |
| `DOCMIND_ANTHROPIC_EFFORT` | `medium` | `low` … `max`: depth vs. cost |
| `DOCMIND_EMBEDDING_MODEL` | `paraphrase-multilingual-MiniLM-L12-v2` | Any sentence-transformers model, or `hashing` for offline |
| `DOCMIND_RERANKER_MODEL` | – | e.g. `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` |
| `DOCMIND_TOP_K` | `5` | Sources passed to the LLM |
| `DOCMIND_CHUNK_SIZE` / `_OVERLAP` | `800` / `150` | Characters |

## Evaluation

```bash
python eval/evaluate.py            # retrieval: hit rate@k and MRR
python eval/evaluate.py --ragas    # + RAGAS faithfulness and context recall (Claude as judge)
```

`eval/dataset.jsonl` holds questions (English and Russian) with reference answers and the expected
source file. Add your own rows to benchmark chunk size, embedding model or reranker changes.

## Tests

```bash
pytest              # fast suite: chunking, loaders, retrieval, RAG flow, API, SSE
pytest -m slow      # also downloads a real embedding model and checks cross-lingual similarity
ruff check . && mypy src
```

CI (GitHub Actions) runs lint, type checks, tests, an offline eval and builds the Docker image.

## Roadmap

- Hybrid search (BM25 + dense) with reciprocal rank fusion
- OCR for scanned PDFs
- Chat history / follow-up questions
- Per-user collections and auth

## License

MIT
