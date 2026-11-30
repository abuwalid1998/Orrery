"""ASGI entrypoint for multi-worker servers: ``uvicorn orrery.asgi:app`` / gunicorn -k uvicorn.workers.UvicornWorker."""

from .app import create_app

app = create_app()
