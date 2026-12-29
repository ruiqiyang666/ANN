"""Unified local testing launcher for the Phase2 Dashboard.

Delegates 100% of routing, UI pages (Overview, Realtime ANN, Data Center,
Training Workbench, AI Chat, and optional Account/Permission Auth), and API
handling to :func:`api.application.create_app` so local and company deployments
never diverge.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys

# Pre-load PyTorch before NumPy/Pandas when a PyTorch model adapter is configured
# to avoid Windows c10.dll initialization conflicts.
if os.getenv("PHASE2_MODEL_ADAPTER", "").strip() not in ("", "mock", "unconfigured"):
    try:
        import torch  # noqa: F401
    except Exception:
        pass

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_DIR = REPO_ROOT / "app"
LOCAL_DIR = Path(__file__).resolve().parent
RUNTIME_DIR = LOCAL_DIR / ".runtime"
RUNTIME_DIR.mkdir(parents=True, exist_ok=True)

if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from api.application import create_app

HOST = os.getenv("PHASE2_LOCAL_HOST") or "127.0.0.1"
PORT = int(os.getenv("PHASE2_LOCAL_PORT") or "18925")
RAW_MODE = (os.getenv("PHASE2_LOCAL_MODE") or os.getenv("PHASE2_MODE") or "mock").strip().lower()
RUNTIME_MODE = "local_mock" if RAW_MODE in ("mock", "local_mock") else "local_replay"

if os.environ.get("PHASE2_AUTH_ENABLED") == "1" and not os.environ.get("PHASE2_AUTH_DATABASE"):
    os.environ["PHASE2_AUTH_DATABASE"] = str(RUNTIME_DIR / "accounts.sqlite3")

real_data_env = os.environ.get("PHASE2_REAL_DATA_DIR")
app = create_app(
    RUNTIME_DIR / "output",
    real_data=Path(real_data_env) if real_data_env else None,
    index_output=RUNTIME_DIR / "index",
    suite=True,
    runtime_mode=RUNTIME_MODE,
)

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=HOST, port=PORT, access_log=False)
