"""Shared helpers for the experiment scripts: result records and timing."""
from __future__ import annotations

import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy
import torch

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def _git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                             capture_output=True, text=True, check=True)
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT,
                               capture_output=True, text=True, check=True).stdout.strip()
        return out.stdout.strip() + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def environment() -> dict:
    try:
        import pennylane
        pl = pennylane.__version__
    except ImportError:
        pl = None
    return {"python": platform.python_version(), "platform": platform.platform(),
            "torch": torch.__version__, "numpy": np.__version__, "scipy": scipy.__version__,
            "pennylane": pl, "commit": _git_commit(),
            "command": " ".join([Path(sys.argv[0]).name] + sys.argv[1:])}


def save(name: str, payload: dict, started: float) -> Path:
    """Write ``results/<name>.json`` with the payload, the environment and the wall time."""
    RESULTS.mkdir(exist_ok=True)
    record = {"experiment": name,
              "finished": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "wall_seconds": round(time.time() - started, 1),
              "environment": environment(), **payload}
    path = RESULTS / f"{name}.json"
    path.write_text(json.dumps(record, indent=2))
    print(f"saved {path.relative_to(ROOT)}  ({record['wall_seconds']} s)")
    return path
