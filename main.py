from pathlib import Path
import os
import sys

import uvicorn

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from EazyFaceExtractor.app import app

if __name__ == "__main__":
    host = os.getenv("EXTRACTOR_HOST") or os.getenv("PROCESSOR_HOST", "127.0.0.1")
    port = int(os.getenv("EXTRACTOR_PORT") or os.getenv("PROCESSOR_PORT", "8000"))
    uvicorn.run(app, host=host, port=port)

