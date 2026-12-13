"""Folders the project reads and writes, relative to the repository root."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "config"          # default.toml (in git) and local.toml (your machine, not in git)
MODELS_DIR = ROOT / "models"          # checkpoints (not in git)
DATA_DIR = ROOT / "data"              # benchmark results, recorded battles (not in git)
LOGS_DIR = ROOT / "logs"              # runner and training logs (not in git)
DOCS_DIR = ROOT / "docs"
