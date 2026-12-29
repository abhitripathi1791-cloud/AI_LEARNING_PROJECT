# AI Learning Project

A step-by-step learning project for building a portfolio-ready AI application.
The planned features are an AI chatbot, document upload and RAG, bounded AI
agents, a machine-learning demo, multimodal input, and a FastAPI + Streamlit
application that can be containerized and deployed.

The project is being built incrementally. The starter includes a FastAPI
backend and Streamlit frontend with an OpenAI-powered chatbot. Later milestones
will add document RAG, bounded agents, machine learning, and multimodal input.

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

Optionally set `OPENAI_MODEL` there too; it defaults to `gpt-4o-mini`.
OpenAI API usage may incur charges.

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
- [ ] Document upload and RAG
- [ ] Bounded AI agents
- [ ] Machine-learning demonstration
- [ ] Multimodal input
- [ ] Deployment and portfolio polish
