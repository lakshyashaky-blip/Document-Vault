# The Vault — Document Vault + RAG

A full-stack app for uploading PDFs, extracting their text, browsing your own
library, and asking natural-language questions answered via Retrieval-Augmented
Generation (RAG) over your documents.

![CI](https://github.com/lakshyashaky-blip/Document-Vault/actions/workflows/ci.yml/badge.svg)
## Screenshots

<p>
  <img src="docs/screenshots/signup.png" alt="Sign up screen" width="420">
  <img src="docs/screenshots/library.png" alt="Document library view" width="420">
</p>

## Stack

| Layer | Technology |
|---|---|
| Backend | Python 3.11, Flask, SQLAlchemy |
| Database | **PostgreSQL** (production) / SQLite (local/tests) |
| Migrations | **Alembic** |
| Auth | bcrypt + JWT in an HttpOnly cookie |
| PDF parsing | `pypdf` |
| RAG embeddings | `sentence-transformers` (local, no API key needed) |
| RAG generation | Anthropic / Groq / Google Gemini (pick one) |
| Frontend | Plain HTML/CSS/JS (served by Flask) |
| Containerisation | **Docker** + **docker-compose** |
| CI | **GitHub Actions** (pytest + migration smoke-test + Docker build) |

---

## Project layout

```
document-vault/
├── Dockerfile
├── docker-compose.yml        # local dev with Postgres
├── .env.example
├── pytest.ini
├── .github/
│   └── workflows/
│       └── ci.yml            # run pytest + docker build on every push
├── backend/
│   ├── app.py                # Flask app factory
│   ├── config.py             # Config + TestingConfig
│   ├── extensions.py         # db = SQLAlchemy()
│   ├── models.py             # User, Document, Chunk
│   ├── auth.py               # /api/auth/signup|login|logout|me
│   ├── documents.py          # /api/documents  (upload/list/get/download/reindex/delete)
│   ├── rag.py                # /api/rag/ask and /api/rag/ask/stream (SSE)
│   ├── reindex.py            # CLI: rebuild chunks for already-uploaded documents
│   ├── alembic.ini
│   ├── migrations/
│   │   ├── env.py
│   │   ├── script.py.mako
│   │   └── versions/
│   │       └── 0001_initial.py   # initial schema
│   ├── utils/
│   │   ├── security.py       # bcrypt + JWT + @login_required decorator
│   │   ├── pdf_utils.py      # per-page text extraction + sentence-aware chunking
│   │   ├── embeddings.py     # sentence-transformers + cached vectors + cosine similarity
│   │   ├── retrieval.py      # BM25 + embedding hybrid search, RRF, optional rerank, relevance gate
│   │   ├── llm.py            # Anthropic -> Groq -> Gemini streaming with automatic fallback
│   │   └── indexing.py       # chunk + embed + store a document
│   ├── requirements.txt
│   └── uploads/
├── eval/
│   ├── run_eval.py           # retrieval accuracy harness (Hit@k, MRR, "I don't know" gate)
│   ├── dataset.json          # 24 answerable + 6 unanswerable questions with ground truth
│   ├── corpus/               # 6 sample documents the questions are about
│   └── README.md
├── frontend/
│   ├── index.html
│   ├── library.html
│   ├── document.html         # extracted text + streaming chat panel
│   └── static/{css,js}/      # chat.js / chat.css = the "Ask this document" chat
└── tests/
    ├── conftest.py           # app/client fixtures + helpers
    ├── test_auth.py          # auth endpoint tests (signup, login, logout, /me)
    ├── test_documents.py     # upload, list, get, delete, isolation tests
    ├── test_rag.py           # cosine_search unit tests + /api/rag/ask tests
    ├── test_rag_pipeline.py  # chunking, hybrid retrieval, citations, history, streaming, fallback
    ├── test_eval_harness.py  # evaluation dataset + harness checks
    └── test_requirements.py  # guards against requirements typos / the httpx clash
```

---

## How the RAG pipeline works

1. **Ingest** - each page is split into *sentences* (re-joining PDF line wraps but keeping
   headings, table rows and bullets separate) and packed into chunks of up to 800 characters.
   Chunks never end mid-sentence, consecutive chunks repeat the last ~150 characters worth of
   sentences, and a chunk never spans pages, so every chunk has one exact page number to cite.
   Chunks are embedded locally with `all-MiniLM-L6-v2`.
2. **Choose how the model reads the document** - documents up to `FULL_CONTEXT_CHARS`
   (default 20,000 characters, roughly 8-10 pages) are sent to the LLM **in full**, so it really
   reads them (summaries, "what are the main points", questions spanning several pages). Bigger
   documents use retrieval:
   - *specific questions* -> **hybrid search**: embedding similarity (finds paraphrases) plus
     BM25 keyword search (finds exact names and numbers), merged with Reciprocal Rank Fusion.
     Set `RERANK_ENABLED=true` to re-order the top candidates with a cross-encoder.
   - *broad questions* ("summarise", "key dates") -> a few best matches plus passages spread
     evenly across the whole document.
   Retrieval is filtered by `user_id` in the database query, so one user can never retrieve
   another user's text.
3. **"I don't know" handling** - if nothing in a big document matches (best embedding similarity
   below `MIN_SIMILARITY` and no chunk containing most of the question's keywords), the model is
   told so and answers honestly or explains what the document does cover; with
   `STRICT_GATE=true` the app replies "I couldn't find that" without calling the LLM at all.
4. **Citations** - the model gets numbered passages `[1]`, `[2]`... and cites them. The UI turns
   each `[n]` into a clickable badge that opens the passage, its page number and a
   "Jump to page" button, and highlights which sources were actually used.
5. **Follow-ups** - the browser sends the last few Q&A turns (`HISTORY_TURNS`) with each
   question, and short follow-ups like "what about the second point?" borrow the previous
   question's words for retrieval. History is validated server-side (roles, length,
   alternation) and is never treated as a source of facts.
6. **Streaming** - `POST /api/rag/ask/stream` is a Server-Sent Events endpoint: a `sources`
   event, then `token` events as the model writes, then a final `done` event. Providers are
   tried in order Anthropic -> Groq -> Gemini; if one fails before producing text (bad key,
   quota, outage) the next is used automatically. `POST /api/rag/ask` is the non-streaming
   equivalent. Behind a reverse proxy, disable response buffering for this endpoint (the
   app already sends `X-Accel-Buffering: no`).

Documents uploaded before this version still work but were chunked the old way - click
**Re-index** on the document page, or run `python reindex.py` in `backend/`, to rebuild them.

---

## Evaluating retrieval quality

```bash
python eval/run_eval.py          # from the repo root, with the backend venv active
```

The harness indexes a small corpus (`eval/corpus/`), asks 24 questions whose answers are known,
and reports **Hit@1 / Hit@3 / Hit@5, MRR**, how well the "I don't know" threshold separates
answerable from unanswerable questions (plus a `MIN_SIMILARITY` sweep to tune it), and compares
fixed-size vs sentence-aware chunking and embeddings-only vs keyword-only vs hybrid retrieval.
Results are saved to `eval/results/latest.md`. See `eval/README.md` for details, how to add your
own documents and questions, and how to quote the numbers honestly.

---

## Running locally (plain Python)

```bash
cd backend
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

cp ../.env.example .env
# Edit .env — set JWT_SECRET and one LLM key (ANTHROPIC / GROQ / GEMINI)

# Apply DB migrations
alembic upgrade head

python app.py
```

Open **http://localhost:5000**.

---

## Running locally with Docker + PostgreSQL

```bash
cp .env.example .env   # edit JWT_SECRET + LLM key

docker-compose up --build
```

The app will be at **http://localhost:8000**.  
Postgres data is persisted in a named Docker volume (`pgdata`).

---

## Running the tests

```bash
# From the repo root:
python -m pytest

# With coverage:
pip install pytest-cov
python -m pytest --cov=backend --cov-report=term-missing
```

Tests use an **in-memory SQLite** database (via `TestingConfig`) and mock out
the PDF extractor, sentence-transformer, and LLM calls, so they run in
seconds with no external dependencies.

---

## Deploying to Render (free tier)

1. Push this repo to GitHub.
2. On [Render](https://render.com) create a new **Web Service**:
   - **Build command**: `pip install -r backend/requirements.txt`
   - **Start command**: `cd backend && alembic upgrade head && gunicorn --bind 0.0.0.0:$PORT --workers 2 --timeout 120 'app:create_app()'`
   - Or use **Docker** deploy — Render will pick up the `Dockerfile` automatically.
3. Add a **PostgreSQL** database on Render; it will inject `DATABASE_URL` for you.
4. Set the other env vars from `.env.example` in the Render dashboard.

---

## CI / GitHub Actions

Every push triggers `.github/workflows/ci.yml` which:

1. **pytest** — runs all tests against in-memory SQLite.
2. **Alembic smoke-test** — runs `alembic upgrade head` against a real PostgreSQL 16 container.
3. **Docker build** — builds the production image to catch any `Dockerfile` issues early.

---

## Security design notes

### JWT-in-cookie vs server-side sessions
- **Stateless**: no session store to manage or scale.
- **HttpOnly + SameSite=Lax**: token is never readable by JS (mitigates XSS); not sent on cross-site form submissions (mitigates CSRF).
- **Short expiry (24h)**: limits blast radius if intercepted.
- Trade-off: revoking a JWT before expiry requires a denylist (not implemented — out of scope for Stage 1).

### Authorization
Every document/chunk read, download, and delete goes through `_get_owned_document_or_404()`, which filters by `user_id` **in the same query** — a document belonging to another user returns an identical 404, so IDs can't be enumerated.

---

## Known limitations / next steps

- No email verification or password reset.
- No JWT revocation/denylist.
- Embeddings/cosine search are in-process O(n) — fine for personal use; swap for FAISS/pgvector at scale.
- No rate limiting on `/api/rag/ask*` (each call costs an LLM API call).
- Scanned/image-only PDFs have no extractable text, so they can't be searched (no OCR yet).
- Chat history lives in the browser tab (sessionStorage), not in the database.
