"""
Entry point for NeuroHome Multimodal BCI Server.
Runs the FastAPI Backend Gateway on http://localhost:8000.
"""

import sys
from pathlib import Path
import uvicorn

ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "imagined_speech"))

from imagined_speech.app import app

if __name__ == "__main__":
    print("=" * 65)
    print("  NEUROHOME MULTIMODAL ASSISTIVE BCI SERVER")
    print("  - Mode 1: Smart Home Appliance Controller (P300 & Voice)")
    print("  - Mode 2: Thought-to-Image (Authentic Dataset Retrieval)")
    print("  - Mode 3: Imagined Speech Decoder")
    print("  Serving Dashboard on: http://localhost:8000")
    print("=" * 65)
    uvicorn.run("imagined_speech.app:app", host="127.0.0.1", port=8000, reload=False, log_level="info")
