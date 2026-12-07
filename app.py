"""Entry point kept for `fastapi dev app.py` / `uvicorn app:app`."""

from server.main import app

__all__ = ["app"]

if __name__ == "__main__":  # pragma: no cover
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=5000, reload=False)
