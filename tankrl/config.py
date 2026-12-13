"""Paths and default settings in one place."""
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = ROOT / "tools"            # Tank Royale server, GUI, sample bots (downloaded, not in git)
SAMPLE_BOTS_DIR = TOOLS_DIR / "sample-bots"
MODELS_DIR = ROOT / "models"          # checkpoints (not in git)
LOGS_DIR = ROOT / "logs"              # training csv + process logs (not in git)

TANK_ROYALE_VERSION = "1.6.0"
DEFAULT_PORT = 7654
BOT_NAME = "TankRL"

# Python sample bots that ship with Tank Royale, used as opponents
SAMPLE_BOTS = ("SpinBot", "Walls", "Crazy", "Fire", "RamFire", "TrackFire",
               "Corners", "Target", "VelociBot", "MyFirstBot")


@dataclass
class TrainConfig:
    rounds_per_battle: int = 5
    steps_per_update: int = 2048      # policy decisions collected before each PPO update
    lr: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    epochs: int = 6
    minibatch: int = 256
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    recent_window: int = 40           # rounds per opponent used for the rolling win rate
