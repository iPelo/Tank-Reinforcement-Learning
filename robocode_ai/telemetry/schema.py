"""Telemetry schema v1: the RCAI1 lines robots print, and their Python form.

    RCAI1|D|round|time|seq|skipped|spec|obs|actions|logp|value|info   one decision
    RCAI1|I|round|time|info                                           robot info, at the start of a round
    RCAI1|S|round|time|info                                           round summary, once, when the robot dies or the round is decided

obs is the observation vector as little-endian float32 in base64 (exact values), actions are comma separated
indices, logp and value are floats; "-" means empty. info is key=value pairs separated by ";".
The Java side is robot/src/main/java/rcai/telemetry/Telemetry.java; docs/protocol-v1.md describes both.
"""
from __future__ import annotations

import base64
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..paths import CONFIG_DIR

PREFIX = "RCAI1"
FEATURES_DIR = CONFIG_DIR / "features"


def load_feature_specs(folder: Path = FEATURES_DIR) -> dict[str, dict]:
    """The observation specs shared with the robot (config/features/*.json), by spec name: feature names and
    meanings in vector order, and the action heads with their options."""
    specs = {}
    for path in sorted(folder.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        specs[data["spec"]] = data
    return specs


FEATURE_SPECS: dict[str, dict] = load_feature_specs()

# Feature names for each observation spec. probe-v1 is the Milestone 1 test robot (rcai.Probe); the others come
# from config/features/ (aibot-v1 is rcai.AIBot).
_ENEMY = ("present", "bearing_sin", "bearing_cos", "distance", "energy", "lateral_speed", "approach_speed", "age")
SPECS: dict[str, tuple[str, ...]] = {
    "probe-v1": ("x", "y", "heading_sin", "heading_cos", "velocity", "energy", "gun_heat", "others")
    + tuple(f"enemy{k}_{name}" for k in range(3) for name in _ENEMY),
    **{name: tuple(f["name"] for f in spec["features"]) for name, spec in FEATURE_SPECS.items()},
}
# Action heads of each spec: (head name, option names), in the order of the actions field.
ACTIONS: dict[str, tuple[tuple[str, tuple[str, ...]], ...]] = {
    name: tuple((a["head"], tuple(a["options"])) for a in spec.get("actions", []))
    for name, spec in FEATURE_SPECS.items()
}


class TelemetryError(ValueError):
    pass


@dataclass(frozen=True)
class Decision:
    round: int
    time: int
    seq: int
    skipped: int
    spec: str
    obs: np.ndarray
    actions: tuple[int, ...]
    logp: float | None
    value: float | None
    info: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Note:
    """An I (robot info) or S (round summary) line."""
    kind: str
    round: int
    time: int
    info: dict[str, str]


def parse_info(text: str) -> dict[str, str]:
    out = {}
    for part in text.split(";"):
        if part:
            key, _, value = part.partition("=")
            out[key] = value
    return out


def decode_floats(text: str) -> np.ndarray:
    raw = base64.b64decode(text, validate=True)
    if len(raw) % 4:
        raise TelemetryError("observation is not a whole number of float32 values")
    return np.frombuffer(raw, dtype="<f4").copy()


def encode_floats(values) -> str:
    return base64.b64encode(np.asarray(values, dtype="<f4").tobytes()).decode("ascii")


def _num(text: str) -> float | None:
    return None if text == "-" else float(text)


def parse_line(line: str) -> Decision | Note:
    """Parses one RCAI1 line. Raises TelemetryError if it is not valid."""
    parts = line.rstrip("\r\n").split("|")
    if len(parts) < 2 or parts[0] != PREFIX:
        raise TelemetryError(f"not an {PREFIX} line: {line[:80]!r}")
    kind = parts[1]
    try:
        if kind == "D":
            if len(parts) != 12:
                raise TelemetryError(f"decision line has {len(parts)} fields, expected 12")
            _, _, rnd, time, seq, skipped, spec, obs, acts, logp, value, info = parts
            return Decision(
                round=int(rnd), time=int(time), seq=int(seq), skipped=int(skipped), spec=spec,
                obs=decode_floats(obs),
                actions=() if acts == "-" else tuple(int(a) for a in acts.split(",")),
                logp=_num(logp), value=_num(value), info=parse_info(info))
        if kind in ("I", "S"):
            if len(parts) != 5:
                raise TelemetryError(f"{kind} line has {len(parts)} fields, expected 5")
            return Note(kind=kind, round=int(parts[2]), time=int(parts[3]), info=parse_info(parts[4]))
    except TelemetryError:
        raise
    except ValueError as e:  # also bad base64 (binascii.Error is a ValueError)
        raise TelemetryError(f"bad {kind} line: {e}") from e
    raise TelemetryError(f"unknown line kind {kind!r}")


def format_decision(d: Decision) -> str:
    """The line the robot would print for d (used by tests and tools)."""
    def num(v):
        return "-" if v is None else repr(float(np.float32(v)))
    acts = ",".join(str(a) for a in d.actions) if d.actions else "-"
    info = ";".join(f"{k}={v}" for k, v in d.info.items())
    return "|".join([PREFIX, "D", str(d.round), str(d.time), str(d.seq), str(d.skipped), d.spec,
                     encode_floats(d.obs), acts, num(d.logp), num(d.value), info])


def check_sequence(decisions: list[Decision]) -> list[str]:
    """Problems in one robot's decisions of one round: gaps or repeats in seq, time going backwards."""
    problems = []
    for prev, cur in zip(decisions, decisions[1:]):
        if cur.seq != prev.seq + 1:
            problems.append(f"round {cur.round}: seq {prev.seq} -> {cur.seq}")
        if cur.time <= prev.time:
            problems.append(f"round {cur.round}: time {prev.time} -> {cur.time}")
    if decisions and decisions[0].seq != 0:
        problems.append(f"round {decisions[0].round}: first seq is {decisions[0].seq}")
    return problems
