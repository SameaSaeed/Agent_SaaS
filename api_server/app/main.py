"""Canonical FastAPI application entrypoint.

Run with: ``uvicorn app.main:app``
"""

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse

from api.v1.internal.router import router as internal_router
from api.v1.router import api_router
from app.lifespan import lifespan
from shared.config.config import settings
from shared.logging import configure_logging

configure_logging(settings.LOG_LEVEL)

app = FastAPI(title="VLLM-chatbot", lifespan=lifespan)
app.include_router(api_router, prefix="/api/v1")
# Celery-server callbacks. Expose only on the private network between the two servers.
app.include_router(internal_router, prefix="/internal/v1", include_in_schema=False)


@app.get("/", include_in_schema=False)
async def chat_page() -> FileResponse:
	"""Serve the ChatGPT-style chat frontend."""
	page = Path(__file__).parent / "static" / "chat.html"
	return FileResponse(page, media_type="text/html")


@app.get("/chat", include_in_schema=False)
async def chat_alias() -> FileResponse:
	"""Serve the chat frontend from an alternate friendly URL."""
	page = Path(__file__).parent / "static" / "chat.html"
	return FileResponse(page, media_type="text/html")


@app.get("/training-playground", include_in_schema=False)
async def training_playground() -> FileResponse:
	"""Serve the dynamic chunking-strategy form for trying the training API."""
	page = Path(__file__).parent / "static" / "training-playground.html"
	return FileResponse(page, media_type="text/html")
