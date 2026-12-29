# AI Learning Project

A step-by-step learning project for building a portfolio-ready AI application.
The planned features are an AI chatbot, document upload and RAG, bounded AI
agents, a machine-learning demo, multimodal input, and a FastAPI + Streamlit
application that can be containerized and deployed.

The project is being built incrementally. The current starter provides a
FastAPI health endpoint and a Streamlit page that checks the API connection;
the AI features will be added in later milestones.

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

Start the API in one terminal:

```powershell
uvicorn backend.app.main:app --reload
```

Start the Streamlit UI in another terminal:

```powershell
streamlit run frontend/app.py
```

Open the Streamlit URL printed in the terminal. The API health endpoint is
available at <http://127.0.0.1:8000/health>, and its interactive API docs are
at <http://127.0.0.1:8000/docs>.

The frontend reads `API_BASE_URL` and defaults to `http://127.0.0.1:8000`.
To override it in PowerShell, set `$env:API_BASE_URL` before starting
Streamlit. `.env.example` documents the variable; the application does not
automatically load a `.env` file.

## Run with Docker Compose

From the repository root:

```powershell
docker compose up --build
```

Open <http://localhost:8501> for Streamlit and
<http://localhost:8000/docs> for the API docs. Stop the services with
`Ctrl+C`, then run `docker compose down`.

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
- [ ] Chatbot and model provider integration
- [ ] Document upload and RAG
- [ ] Bounded AI agents
- [ ] Machine-learning demonstration
- [ ] Multimodal input
- [ ] Deployment and portfolio polish
