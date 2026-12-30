# AI Learning Project: Build Plan

## 1. Project goal

Build a portfolio-ready AI application that teaches the full path from a simple
chatbot to a deployed, multimodal assistant. The application will let a user:

- Chat with an AI model.
- Upload documents and ask questions grounded in those documents (RAG).
- Use a small set of bounded AI-agent tools.
- Run a demonstrative machine-learning workflow.
- Submit images and, as a later extension, audio for multimodal analysis.
- Use the application through a Streamlit interface backed by a FastAPI service.

The project should be built incrementally. Each phase should leave a working,
testable application; avoid starting with a large, tightly coupled system.

## 2. Suggested initial stack

Choose familiar, replaceable components so the learning project stays focused:

| Area | Initial choice |
|---|---|
| Language | Python |
| API | FastAPI, Pydantic, Uvicorn |
| UI | Streamlit |
| Relational data | PostgreSQL; SQLite may be used for the first local prototype |
| Vector search | PostgreSQL with pgvector, or a local vector store for the first RAG exercise |
| File storage | Local Docker volume in development; object storage in deployment |
| Model access | A provider-neutral service boundary, with one hosted model or local model selected for the first implementation |
| ML | scikit-learn for a small, explainable baseline |
| Containers | Docker and Docker Compose |
| Quality | pytest, Ruff, type checking, and GitHub Actions |

Keep model-provider credentials in environment variables, never in source
control. Model, database, and storage choices can be swapped later behind
small interfaces.

## 3. System shape

```text
Browser
  |
  v
Streamlit UI
  |  HTTP requests (typed request/response payloads)
  v
FastAPI
  |-- Chat service --------------------> LLM provider / local model
  |-- Document service --> parser --> chunker --> embedding service
  |                                             |--> vector index
  |-- Retrieval service <-----------------------|
  |-- Agent service --> allowlisted tools --> application services
  |-- ML service ----------------------> saved scikit-learn model
  |-- Multimodal service --------------> vision/audio-capable model
  |
  +--> PostgreSQL (users/sessions/metadata)
  +--> File storage (uploaded originals, outside the database)
```

Streamlit should call the API rather than duplicate business logic. The API
should own validation, authorization boundaries, orchestration, persistence,
and error handling. Model providers should be called only from backend
services. In development, Docker Compose can run the API, UI, and supporting
services together.

## 4. Build flow and milestones

### Phase 0 — Define the MVP and repository

1. Pick a project name and write a short problem statement and demo scenario.
2. Create the GitHub repository, Python environment, `.gitignore`, and README.
3. Add a minimal dependency manifest and configuration approach.
4. Sketch API and UI responsibilities; define the first request and response
   schemas.
5. Add a health endpoint and a minimal Streamlit page that can call it.

**Exit check:** the UI can reach the API locally, and setup instructions work
from a clean checkout.

### Phase 1 — Basic AI chatbot

1. Add a backend model-client interface and configure one model implementation.
2. Add a chat endpoint with validated input, bounded message history, and
   clear errors when configuration or the provider is unavailable.
3. Add a Streamlit chat experience with loading state and readable errors.
4. Keep secrets in local environment configuration; commit only a safe
   example configuration file.
5. Add unit tests around request validation and the model-client boundary,
   using a fake client rather than paid/live model calls.

**Exit check:** a user can hold a short chat, and automated tests run without
provider credentials.

### Phase 2 — Document upload and RAG

1. Start with UTF-8 TXT/Markdown uploads and server-side file/size validation;
   add PDF parsing after the first end-to-end slice works.
2. Store original files locally and keep document metadata, chunks, and
   embeddings in a persistent SQLite index for the first single-user version.
3. Split extracted text into overlapping chunks and retain source metadata
   (document and chunk).
4. Create embeddings with the configured embedding model and save vectors in
   the index.
5. Retrieve a bounded top-k of chunks by cosine similarity, scoped to the
   selected document.
6. Ask the chat model to answer only from retrieved passages and return
   numbered source citations and excerpts.
7. Add upload, document listing/deletion, and question flows to Streamlit.
8. Test parsing, chunk metadata, retrieval, citations, persistence, and
   failure paths with fixtures and fake embeddings/model clients.

**Exit check:** questions can be answered from an uploaded sample document,
with relevant source citations and no access to another user's documents.

### Phase 3 — Bounded AI agents

1. Define a bounded task: research and summarize one user-selected document.
2. Provide one explicitly allowed typed tool, `search_document`, which calls
   the existing scoped retrieval service and is read-only.
3. Validate tool arguments, bind searches to the selected document, and cap
   searches, output tokens, and retrieved passages.
4. Treat retrieved text as untrusted data; do not provide shell, arbitrary
   network, or write tools.
5. Return citations and a concise tool activity trace to Streamlit.
6. Test allowed, invalid, repeated, and failed tool calls using a fake model
   client rather than nondeterministic live output.

**Exit check:** the agent completes the task using only the scoped read-only
search tool, cites returned passages, and stops safely at the configured
tool-call limit or when validation/provider errors occur.

### Phase 4 — Demonstrative machine learning

1. Select a small, public or synthetic dataset and state the prediction task.
2. Build a reproducible preprocessing and training pipeline with a
   train/test split and a simple baseline model.
3. Report appropriate evaluation metrics and explain their limitations.
4. Save the model as a versioned artifact and load it through a backend
   prediction service.
5. Expose a typed prediction endpoint and a small UI form for inference.
6. Test preprocessing consistency, model loading, and representative
   predictions.

**Exit check:** training is reproducible and the API can serve predictions
from the saved model. Clearly label this as a demonstration, not a validated
high-stakes predictor.

### Phase 5 — Multimodal capability

1. Start with image upload and one bounded capability, such as describing an
   image or answering a question about it.
2. Validate content type, size, and image dimensions; do not trust filename
   extensions alone.
3. Send image input through a backend multimodal adapter and show the result
   in Streamlit.
4. Preserve privacy: avoid retaining media unless needed, document retention,
   and provide deletion where stored.
5. Add audio transcription or audio question-answering only after the image
   flow works; treat it as a separate optional extension with its own limits
   and tests.

**Exit check:** the image path works end to end and rejects unsupported or
oversized inputs predictably.

### Phase 6 — Reliability, security, and usability

1. Centralize configuration and validate required settings at startup.
2. Add structured logs with request identifiers; do not log secrets, full
   documents, or unnecessary personal data.
3. Add timeouts, bounded retries where safe, and clear handling of provider
   rate limits and outages.
4. Add authentication and ownership checks before exposing the app to
   multiple users or the public internet.
5. Add upload quotas, retention/deletion behavior, and resource limits.
6. Review prompt injection risks in retrieved documents and agent tool
   boundaries; treat document text as untrusted input.
7. Add API tests, UI smoke checks where practical, and a concise manual demo
   checklist.

**Exit check:** documented limits and failure behavior are tested, and user
data is isolated at every document and agent operation.

### Phase 7 — Docker and deployment

1. Create a production-oriented Dockerfile for the API and a separate one for
   Streamlit, or a shared image with distinct commands if that is simpler.
2. Use Docker Compose for local API, UI, database, and required vector
   services; persist development data in named volumes.
3. Add health checks, non-root runtime users, pinned dependencies, and
   `.dockerignore`.
4. Keep secrets out of images and Compose defaults; configure them through
   the deployment platform's secret mechanism.
5. Deploy a private or low-risk demo first. Configure HTTPS, persistent
   storage, database backups, allowed origins, and resource limits before
   public access.
6. Run migrations and smoke tests as part of deployment; document rollback
   and teardown steps.

**Exit check:** a clean environment can build and start the services, and the
deployed demo passes health and core-flow smoke tests.

### Phase 8 — GitHub portfolio polish

1. Write a clear README with the problem, features, architecture diagram,
   screenshots or a short demo, and local setup steps.
2. Document environment variables using placeholders only; never publish real
   API keys or personal data.
3. Include API docs link, example requests, test commands, Docker commands,
   and known limitations.
4. Add GitHub Actions for linting, type checks, tests, and a Docker build.
5. Use small commits and issues/milestones to show progression; make releases
   or tagged milestones for major phases.
6. Add a short “What I learned” section and identify which pieces are
   educational prototypes versus production-ready components.

**Exit check:** another developer can understand the architecture, run the
project, and verify its main features using the repository documentation.

## 5. Suggested repository layout

```text
ai-learning-assistant/
|-- backend/
|   |-- app/
|   |   |-- api/              # FastAPI routers and schemas
|   |   |-- services/         # chat, documents, retrieval, agents, ML, media
|   |   |-- adapters/         # model, embedding, storage integrations
|   |   |-- core/             # settings, logging, shared errors
|   |   `-- main.py
|   `-- tests/
|-- frontend/
|   |-- app.py                # Streamlit entry point
|   `-- components/
|-- models/                   # small, versioned demo artifacts or instructions
|-- data/                     # local-only; excluded from Git
|-- docker/
|-- .github/workflows/
|-- .env.example              # placeholders only
|-- .gitignore
|-- compose.yaml
|-- README.md
`-- pyproject.toml
```

Adjust the layout to the chosen package manager and database migration tool.
Do not commit uploaded files, generated embeddings, local databases, model
secrets, or large trained model artifacts unless they are intentionally
small, redistributable, and useful to the demo.

## 6. Core API surface (initial proposal)

Keep the first API small and evolve it with the UI:

| Method and path | Purpose |
|---|---|
| `GET /health` | Liveness/readiness information |
| `POST /chat` | Send a chat message |
| `POST /documents` | Upload and enqueue/index a document |
| `GET /documents` | List documents visible to the caller |
| `DELETE /documents/{document_id}` | Delete a document and associated chunks |
| `POST /documents/{document_id}/questions` | Ask a question against a document |
| `POST /agent/tasks` | Run the initially bounded agent task |
| `POST /ml/predict` | Run the demonstration model |
| `POST /media/image-question` | Ask a question about an uploaded image |

Keep OpenAPI schemas explicit and version routes if the public contract later
changes.

## 7. Definition of done for the whole learning project

- The core chatbot, cited document Q&A, bounded agent, ML prediction, and image
  flow work through Streamlit and FastAPI.
- Services have clear boundaries and configuration is externalized.
- Tests cover core behavior and important error/security boundaries.
- Docker Compose starts a reproducible local demo.
- A deployment has a documented setup and a tested health check.
- GitHub documentation explains setup, architecture, limitations, and the
  learning journey.

## 8. Scope guardrails

- Build a vertical slice first; do not build every feature before testing the
  first one.
- Avoid autonomous agents with unrestricted shell, network, or database access.
- Do not use sensitive personal or confidential documents for demos.
- Use synthetic/sample data for the ML demonstration and report metrics
  honestly.
- Keep cloud deployment optional until the local Docker flow is reliable.
- Treat provider choice, vector-store choice, and authentication as decisions
  to make when each phase needs them, rather than blocking the initial
  chatbot MVP.
