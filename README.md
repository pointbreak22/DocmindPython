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

- **Grounded answers with citations.** The model only sees retrieved chunks and cites them as `[1]`, `[2]`; hover a citation to see the passage and open the original file (PDFs open on the cited page).
- **Hybrid search.** Dense embeddings find paraphrases, BM25 finds exact terms such as error codes, names and numbers; Qdrant fuses both rankings with Reciprocal Rank Fusion. Switchable per question: hybrid, semantic only or keywords only.
- **Follow-up questions.** The conversation history goes to the LLM, and a follow-up like "and for sick leave?" is searched together with the previous question.
- **Multilingual.** Multilingual embeddings: ask in Russian about English documents and vice versa.
- **Streaming.** Answers arrive token by token over Server-Sent Events.
- **Swappable LLM.** Claude (default), any of hundreds of models through OpenRouter (including free ones), a local model through Ollama, or an offline extractive mode for demos and tests.
- **Optional reranking.** A cross-encoder re-scores the top candidates for higher precision.
- **Chat sessions.** Several independent chats, each with its own history, attached documents (none attached = search everything) and search settings (mode, number of sources). Chats are stored in SQLite, so they survive a page reload and a server restart; the browser reopens the last chat.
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
        E["Dense embedder<br/>sentence-transformers"] --> Q[("Qdrant<br/>dense + sparse<br/>RRF fusion")]
        B["BM25 encoder<br/>stemmed ru/en"] --> Q
        Q --> RR["Cross-encoder<br/>reranker (optional)"]
    end
    LLM["LLM<br/>Claude · OpenRouter · Ollama"]

    U -- HTTP --> R1 --> L
    C --> E & B
    U -- SSE --> R2 --> E & B
    RR --> P["Prompt with<br/>numbered sources"] --> LLM --> R2
```

**Ask flow:** question (+ previous question for follow-ups) → dense embedding and BM25 terms →
Qdrant runs both searches and fuses them with RRF → (rerank) → prompt with conversation history and
numbered `<source>` blocks → the LLM streams an answer that cites `[n]` → the UI renders the answer
and citation cards linking to the original files.

### How hybrid search works

Each chunk is stored with two vectors: a dense embedding and a sparse BM25 vector. The sparse vector
holds the saturated, length-normalised frequency of each stemmed term (Snowball stemmers for Russian
and English, so "отпуска" matches "отпуск"); Qdrant applies IDF over the whole collection
(`Modifier.IDF`), so there is no separate keyword index to maintain. At query time both searches run
inside one Qdrant request and their rankings are merged with Reciprocal Rank Fusion, which needs no
score calibration between the two very different scales.

### Project layout

```
src/docmind/
├── ingestion/        loaders (PDF/DOCX/MD/TXT) and the recursive chunker
├── llm/              LLM protocol + Anthropic, OpenRouter, Ollama and offline implementations
├── api/              FastAPI app, request/response schemas
├── embeddings.py     Embedder protocol, sentence-transformers and hashing backends
├── sparse.py         BM25 sparse vectors with ru/en stemming
├── vectorstore.py    Qdrant wrapper: dense + sparse vectors, hybrid/dense/sparse search
├── retrieval.py      retrieval modes + optional cross-encoder reranking
├── storage.py        keeps uploaded originals for citation links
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
docker run -d -p 6333:6333 qdrant/qdrant                # or DOCMIND_QDRANT_URL=data/qdrant (no Docker)

uvicorn docmind.api.main:app --reload                   # API on :8000
cd ui && pip install -r requirements.txt && reflex run  # UI on :3000
```

Using OpenRouter instead: set `DOCMIND_LLM_PROVIDER=openrouter`, `OPENROUTER_API_KEY=sk-or-...` and optionally
`DOCMIND_OPENROUTER_MODEL` (default `openrouter/auto`; any model id from openrouter.ai/models, including `:free` ones).

No API key? Run fully offline: `DOCMIND_LLM_PROVIDER=fake` lists the source sentences that best match the question, with citations.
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
| `GET` | `/documents/{doc_id}/file` | The original file (inline; PDFs accept `#page=N`) |
| `DELETE` | `/documents/{doc_id}` | Remove a document |
| `POST` | `/search` | Search (hybrid by default), returns scored chunks |
| `POST` | `/ask` | Answer with citations (JSON); accepts `mode` and `history` |
| `POST` | `/ask/stream` | Same, streamed as SSE: `citations`, `token`…, `done` |
| `GET` / `POST` | `/chats` | List chats / create one (`title`, `doc_ids`, `top_k`, `mode`) |
| `GET` / `PATCH` / `DELETE` | `/chats/{id}` | Read, update (rename, attach documents, save settings) or delete a chat |
| `GET` / `DELETE` | `/chats/{id}/messages` | A chat's saved history / clear it |
| `POST` | `/chats/{id}/ask/stream` | Ask inside a chat: uses its documents, settings and history, saves both messages |

`POST /documents?chat_id=…` attaches the uploaded files to that chat.

```bash
curl -F "files=@sample_docs/vacation_policy.md" localhost:8000/documents
curl -X POST localhost:8000/ask -H "Content-Type: application/json" -d '{
  "question": "and for sick leave?",
  "mode": "hybrid",
  "history": [
    {"role": "user", "content": "How many vacation days do I get?"},
    {"role": "assistant", "content": "28 calendar days per year [1]."}
  ]
}'
```

## Configuration

All settings are environment variables with the `DOCMIND_` prefix (see [.env.example](.env.example)).

| Variable | Default | |
|---|---|---|
| `DOCMIND_LLM_PROVIDER` | `anthropic` | `anthropic`, `openrouter`, `ollama` or `fake` |
| `OPENROUTER_API_KEY` | — | Key for the `openrouter` provider |
| `DOCMIND_OPENROUTER_MODEL` | `openrouter/auto` | Any OpenRouter model id |
| `DOCMIND_ANTHROPIC_MODEL` | `claude-opus-5-5` | Any Claude model id |
| `DOCMIND_ANTHROPIC_EFFORT` | `medium` | `low` … `max`: depth vs. cost |
| `DOCMIND_EMBEDDING_MODEL` | `paraphrase-multilingual-MiniLM-L12-v2` | Any sentence-transformers model, or `hashing` for offline |
| `DOCMIND_RERANKER_MODEL` | – | e.g. `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` |
| `DOCMIND_SEARCH_MODE` | `hybrid` | `hybrid`, `dense` or `sparse` (BM25) |
| `DOCMIND_TOP_K` | `5` | Sources passed to the LLM |
| `DOCMIND_HISTORY_TURNS` | `6` | Previous messages sent with a follow-up |
| `DOCMIND_QDRANT_URL` | `http://localhost:6333` | Qdrant server, a local folder such as `data/qdrant` (persistent, no Docker) or `:memory:` |
| `DOCMIND_CHATS_DB` | `data/chats.db` | SQLite file with chats, their documents, settings and history |
| `DOCMIND_DATA_DIR` | `data/files` | Where uploaded originals are kept |
| `DOCMIND_CHUNK_SIZE` / `_OVERLAP` | `800` / `150` | Characters |

## Evaluation

```bash
python eval/evaluate.py            # retrieval: hit rate@1/@k and MRR for each search mode
python eval/evaluate.py --ragas    # + RAGAS faithfulness and context recall (Claude as judge)
```

`eval/dataset.jsonl` holds questions (English and Russian) with reference answers and the expected
source file. Add your own rows to benchmark chunk size, embedding model or reranker changes.

The output compares the three search modes side by side:

```
mode        hit_rate@1    hit_rate@3           mrr
hybrid           0.800         0.933         0.867
dense            0.733         0.867         0.800
sparse           0.800         0.800         0.800
```

(These numbers come from the offline CI smoke test with a hashing embedder; run the script with the
real embedding model for meaningful figures. Questions with exact identifiers like `E-4471` are
where BM25 and hybrid search pull ahead.)

## Tests

```bash
pytest              # fast suite: chunking, loaders, retrieval, RAG flow, API, SSE
pytest -m slow      # also downloads a real embedding model and checks cross-lingual similarity
ruff check . && mypy src
```

CI (GitHub Actions) runs lint, type checks, tests, an offline eval and builds the Docker image.

## Roadmap

- OCR for scanned PDFs
- LLM-based query rewriting for follow-ups
- Per-user collections and auth

## License

MIT
