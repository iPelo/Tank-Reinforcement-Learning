"""Save and load models (models/latest.pt and models/best.pt)."""
from __future__ import annotations

from pathlib import Path

import torch

from ..config import MODELS_DIR
from .model import ActorCritic

LATEST = MODELS_DIR / "latest.pt"
BEST = MODELS_DIR / "best.pt"


def save(path: Path, model, opt=None, **info) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {"model": model.state_dict(), **info}
    if opt is not None:
        state["opt"] = opt.state_dict()
    torch.save(state, path)


def load(path: Path | str | None = None):
    """Returns (model, info). Falls back best -> latest -> fresh model."""
    model = ActorCritic()
    candidates = [Path(path)] if path else [BEST, LATEST]
    for p in candidates:
        if p.exists():
            info = torch.load(p, map_location="cpu")
            model.load_state_dict(info.pop("model"))
            info["path"] = str(p)
            return model, info
    return model, {}
