from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
TRAINING_DIR = SCRIPTS_DIR.parent
CHUYENNGANH_DIR = TRAINING_DIR.parent
REPO_ROOT = CHUYENNGANH_DIR.parent
UAVDET_ROOT = TRAINING_DIR

CONFIG_DIR = TRAINING_DIR / "configs"
DATA_DIR = TRAINING_DIR / "data"
CKPT_DIR = TRAINING_DIR / "checkpoints"
LOG_DIR = TRAINING_DIR / "logs"
RESULTS_DIR = TRAINING_DIR / "results"
MODELS_DIR = TRAINING_DIR / "models"

# On Colab, point these at Google Drive so artefacts survive a crash.
import os as _os

def _env_path(env: str, default: Path) -> Path:
    v = _os.environ.get(env)
    return Path(v).expanduser().resolve() if v else default

LOG_DIR = _env_path("THESIS_LOG_DIR", LOG_DIR)
RESULTS_DIR = _env_path("THESIS_RESULTS_DIR", RESULTS_DIR)
CKPT_DIR = _env_path("THESIS_CKPT_DIR", CKPT_DIR)


import re as _re


def model_dir(stem: str) -> Path:
    """Map a run/checkpoint stem to its per-model folder under models/."""
    m = _re.match(r"density_([a-z0-9_]+?)_(?:binary|density)?_?in(\d+)_seed(\d+)",
                  stem)
    if not m:
        raise SystemExit(f"cannot derive model folder from stem {stem!r}")
    return MODELS_DIR / f"{m.group(1)}_in{m.group(2)}_seed{m.group(3)}"

if str(UAVDET_ROOT) not in sys.path:
    sys.path.insert(0, str(UAVDET_ROOT))


def require(module: str, hint: str = "") -> None:
    """Fail loudly and usefully instead of with a bare ImportError."""
    try:
        __import__(module)
    except ImportError:
        msg = f"missing dependency: {module}"
        if hint:
            msg += f"\n  {hint}"
        msg += f"\n  see {TRAINING_DIR / 'requirements.txt'}"
        raise SystemExit(msg)


# ---------------------------------------------------------------------------
def git_sha() -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=10,
        )
        return out.stdout.strip() or None
    except Exception:
        return None


def git_dirty() -> bool | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "status", "--porcelain"],
            capture_output=True, text=True, timeout=10,
        )
        return bool(out.stdout.strip())
    except Exception:
        return None


def write_manifest(name: str, payload: dict, out_dir: Path | None = None) -> Path:
    """Record everything needed to reproduce or discredit a result."""
    out_dir = out_dir or RESULTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = dict(payload)
    payload.setdefault("git_sha", git_sha())
    payload.setdefault("git_dirty", git_dirty())
    payload.setdefault("python", sys.version.split()[0])
    out = out_dir / f"{name}.json"
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, default=str)
    return out


def pick_device(requested: str | None = None) -> str:
    """cuda > mps > cpu, unless overridden. Reports what it picked and why."""
    import torch

    if requested and requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def set_seed(seed: int) -> None:
    import random

    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
