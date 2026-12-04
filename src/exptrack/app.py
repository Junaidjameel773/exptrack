"""FastAPI application serving the exptrack API and dashboard."""

from fastapi import FastAPI

from exptrack import __version__

app = FastAPI(title="exptrack", version=__version__)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "version": __version__}
