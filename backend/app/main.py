from fastapi import FastAPI

from backend.app.api.router import router

app = FastAPI(
    title="AI Learning Project API",
    description="Backend API for the AI Learning Project.",
    version="0.1.0",
)
app.include_router(router)
