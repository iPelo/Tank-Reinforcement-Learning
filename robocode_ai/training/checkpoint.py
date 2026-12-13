"""Save and load model checkpoints."""
from __future__ import annotations

from pathlib import Path

import torch


def save(path: Path, model, opt=None, **info) -> None:
    """Writes the model (and optimizer) state plus any extra info, e.g. update count or feature spec."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {"model": model.state_dict(), **info}
    if opt is not None:
        state["opt"] = opt.state_dict()
    torch.save(state, path)


def load(path: Path | str, model, opt=None) -> dict:
    """Loads a checkpoint into model (and opt) and returns the extra info stored with it."""
    info = torch.load(Path(path), map_location="cpu")
    model.load_state_dict(info.pop("model"))
    opt_state = info.pop("opt", None)
    if opt is not None and opt_state is not None:
        opt.load_state_dict(opt_state)
    info["path"] = str(path)
    return info
