import logging

from fastapi import FastAPI

from backend.app.api.agents import router as agents_router
from backend.app.api.documents import router as documents_router
from backend.app.api.router import router

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logging.getLogger("backend").setLevel(logging.INFO)

app = FastAPI(
    title="AI Learning Project API",
    description="Backend API for the AI Learning Project.",
    version="0.1.0",
)
app.include_router(router)
app.include_router(documents_router)
app.include_router(agents_router)
