#!/usr/bin/env python
"""
Start MixTRAJ Web Application Server
"""

import sys
import os
from pathlib import Path

if os.name == "nt":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

webapp_dir = Path(__file__).resolve().parent
project_root = webapp_dir.parent
backend_dir = webapp_dir / "backend"
frontend_dir = webapp_dir / "frontend"
src_dir = project_root / "src"

sys.path.insert(0, str(webapp_dir))
sys.path.insert(0, str(src_dir))

import uvicorn

if __name__ == "__main__":
    print("=" * 60)
    print("MixTRAJ Web Application")
    print("=" * 60)
    print()
    print("Starting server at http://localhost:8000")
    print("Press Ctrl+C to stop")
    print()
    
    uvicorn.run(
        "backend.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        reload_dirs=[str(backend_dir), str(frontend_dir), str(src_dir)],
        app_dir=str(webapp_dir),
    )
