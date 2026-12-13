"""Settings from config/default.toml, overridden by config/local.toml (machine-specific, not in git)."""
from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from .paths import CONFIG_DIR, ROOT


@dataclass
class JavaSettings:
    home: str = ""
    min_version: int = 27
    max_heap: str = "512m"


@dataclass
class RobocodeSettings:
    version: str = "1.13.0"
    home: str = ".robocode"
    workers_dir: str = ".robocode-workers"
    installer: str = ""
    installer_url: str = ""
    installer_sha256: str = ""


@dataclass
class OpponentSettings:
    sources: list[str] = field(default_factory=list)
    skip: list[str] = field(default_factory=list)


@dataclass
class BattleSettings:
    rounds: int = 6
    field: tuple[int, int] = (600, 600)
    gun_cooling: float = 0.1
    inactivity: int = 450
    sentry_border: int = 100


@dataclass
class WorkerSettings:
    count: int = 0


@dataclass
class Settings:
    java: JavaSettings = field(default_factory=JavaSettings)
    robocode: RobocodeSettings = field(default_factory=RobocodeSettings)
    opponents: OpponentSettings = field(default_factory=OpponentSettings)
    battle: BattleSettings = field(default_factory=BattleSettings)
    workers: WorkerSettings = field(default_factory=WorkerSettings)

    # resolved paths
    @property
    def robocode_home(self) -> Path:
        return resolve_path(self.robocode.home)

    @property
    def workers_dir(self) -> Path:
        return resolve_path(self.robocode.workers_dir)

    @property
    def opponent_sources(self) -> list[Path]:
        return [resolve_path(s) for s in self.opponents.sources]


def resolve_path(p: str) -> Path:
    """~ is the home folder; relative paths are relative to the repository root."""
    path = Path(os.path.expanduser(p))
    return path if path.is_absolute() else ROOT / path


def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load(config_dir: Path = CONFIG_DIR) -> Settings:
    data: dict = {}
    for name in ("default.toml", "local.toml"):
        f = config_dir / name
        if f.exists():
            with open(f, "rb") as fh:
                data = _merge(data, tomllib.load(fh))
    s = Settings()
    sections = {"java": s.java, "robocode": s.robocode, "opponents": s.opponents, "battle": s.battle,
                "workers": s.workers}
    for section, values in data.items():
        target = sections.get(section)
        if target is None:
            raise ValueError(f"unknown section [{section}] in the config")
        for key, value in values.items():
            if not hasattr(target, key):
                raise ValueError(f"unknown setting {section}.{key} in the config")
            if key == "field":
                value = tuple(value)
            setattr(target, key, value)
    return s
