# AI Learning Project

A step-by-step learning project for building a portfolio-ready AI application.
The planned features are an AI chatbot, document upload and RAG, bounded AI
agents, a machine-learning demo, multimodal input, and a FastAPI + Streamlit
application that can be containerized and deployed.

The project is being built incrementally. It includes an OpenAI-powered
chatbot, document Q&A using retrieval-augmented generation (RAG), and a
bounded document research agent. Later milestones will add machine learning
and multimodal input.

See [AI_LEARNING_PROJECT_PLAN.md](AI_LEARNING_PROJECT_PLAN.md) for the full
architecture, milestones, and definition of done.

## Repository layout

```text
backend/
  app/
    api/       # HTTP routes
    adapters/  # External model, embedding, and storage integrations
    core/      # Shared settings and infrastructure
    services/  # Application logic
  tests/
frontend/      # Streamlit application
docker/        # API and frontend Dockerfiles
compose.yaml   # Local multi-service development environment
```

## Requirements

- Python 3.11 or newer
- Docker Desktop with Docker Compose (optional, for containerized setup)

## Run locally

From the repository root, create and activate a virtual environment, then
install the project and development dependencies:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Before starting the API, configure your OpenAI key in its terminal:

```powershell
$env:OPENAI_API_KEY = "your-openai-api-key"
```

Optionally set `OPENAI_MODEL` and `OPENAI_EMBEDDING_MODEL` there; they default
to `gpt-4o-mini` and `text-embedding-3-small`. Chat and embedding API usage may
incur charges.

Start the API in that terminal:

```powershell
uvicorn backend.app.main:app --reload
```

Start the Streamlit UI in another terminal:

```powershell
streamlit run frontend/app.py
```

Open the Streamlit URL printed in the terminal. The API health endpoint is
available at <http://127.0.0.1:8000/health>, and its interactive API docs are
at <http://127.0.0.1:8000/docs>. Chat history is held in the Streamlit session
and the latest 20 messages are sent to the API for each reply.

## Document Q&A (RAG)

The first RAG version accepts UTF-8 `.txt` and `.md` files up to 512 KiB.
FastAPI validates each upload, splits its text into overlapping chunks, gets
OpenAI embeddings, and stores the original file plus its chunks and vectors
locally. Questions retrieve the three most similar chunks and ask the chat
model to answer using those excerpts, with numbered source references.

- `POST /documents` uploads and indexes a document.
- `GET /documents` lists indexed documents.
- `POST /documents/{document_id}/questions` asks about one document.
- `DELETE /documents/{document_id}` removes a document and its index.
- `POST /agent/tasks` asks a bounded agent to research a selected document,
  summarize evidence, and return source references plus its read-only tool
  trace.

The document agent has one allowlisted tool (`search_document`), can make at
most three searches, and cannot choose a different document or access shell,
network, or write tools. Retrieved document text is treated as untrusted
content. Agent runs call the configured OpenAI chat model and embeddings API.
OpenAI requests use a 15-second timeout with automatic SDK retries disabled.

For local runs, the SQLite index is `data/rag.sqlite3` and original uploads are
in `data/uploads/`; both are ignored by Git. Docker Compose stores them in its
`rag-data` named volume, which remains after `docker compose down` unless the
volume is explicitly removed. The local demo has no authentication and is
intended for one user; do not expose it publicly with private documents.

The frontend reads `API_BASE_URL` and defaults to `http://127.0.0.1:8000`.
To override it in PowerShell, set `$env:API_BASE_URL` before starting
Streamlit. `.env.example` documents the variables; local PowerShell sessions
do not automatically load a `.env` file.

The backend logs chat request counts, selected model, request duration, and
provider failure metadata to the API terminal. By default it does not log
prompts, replies, or API keys. To log request/response content previews while
developing locally, set `$env:LOG_CHAT_CONTENT = "true"` before starting the
API. Each message and reply preview is limited to 500 characters. Do not
enable this for production or when chatting with sensitive data. For Docker
Compose, set `LOG_CHAT_CONTENT=true` in `.env`, then follow API logs with
`docker compose logs -f api`.

## Run with Docker Compose

From the repository root:

```powershell
docker compose up --build
```

Open <http://localhost:8501> for Streamlit and
<http://localhost:8000/docs> for the API docs. Stop the services with
`Ctrl+C`, then run `docker compose down`.

Docker Compose reads a root `.env` file automatically. Copy `.env.example` to
`.env` and add your OpenAI key there before starting the containers. The `.env`
file is ignored by Git.

## Quality checks

```powershell
pytest
```

## Current milestone

- [x] Initial repository structure
- [x] FastAPI health endpoint
- [x] Streamlit-to-FastAPI health check
- [x] Local Docker Compose setup
- [x] Health endpoint test
- [x] OpenAI-backed chatbot and model provider integration
- [x] TXT/Markdown document upload, local vector search, and cited RAG answers
- [x] Bounded document research agent with read-only search, citations, and activity trace
- [ ] Machine-learning demonstration
- [ ] Multimodal input
- [ ] Deployment and portfolio polish
