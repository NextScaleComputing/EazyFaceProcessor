from __future__ import annotations

import os
import sys
from pathlib import Path

import uvicorn

if __package__ in {None, ""}:
    repo_dir = str(Path(__file__).resolve().parent)
    if repo_dir not in sys.path:
        sys.path.insert(0, repo_dir)
    from app import app
else:
    from .app import app

if __name__ == "__main__":
    host = os.getenv("EXTRACTOR_HOST") or os.getenv("PROCESSOR_HOST", "127.0.0.1")
    port = int(os.getenv("EXTRACTOR_PORT") or os.getenv("PROCESSOR_PORT", "8000"))
    uvicorn.run(app, host=host, port=port)
