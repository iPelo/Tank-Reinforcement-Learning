"""Runner protocol v1: battle specs sent to the Java runner and the results read back.

Commands and events are JSON objects, one per line (docs/protocol-v1.md). Turn events stay plain dicts because
there are many of them; round and battle results become dataclasses.
"""
from __future__ import annotations

import base64
import json
from dataclasses import asdict, dataclass
from dataclasses import field as _field  # BattleSpec has an attribute named field
from typing import Any

PROTOCOL = 1


class ProtocolError(RuntimeError):
    pass


@dataclass
class BattleSpec:
    robots: list[str]
    rounds: int = 6
    field: tuple[int, int] = (600, 600)
    seed: int | None = None
    gun_cooling: float = 0.1
    inactivity: int = 450
    sentry_border: int = 100
    hide_names: bool = False
    telemetry_prefix: str | None = "RCAI"
    scores: bool = False            # every robot's round score in each turn event that has telemetry
    snapshot_every: int = 0         # every n turns, every robot's state (privileged: rewards and GUI only)
    robot_output: int = 0           # forward at most this many other console lines per battle
    turn_delay_ms: int = 0          # slow down for watching
    files: dict[str, bytes] = _field(default_factory=dict)  # written under robots/ before the battle
    fresh_data: bool = False        # delete the robots' data folders first, as on a fresh install
    id: str = ""
    tag: str = ""                   # free label for the caller, not sent to the runner

    def command(self) -> dict[str, Any]:
        cmd: dict[str, Any] = {
            "cmd": "battle", "id": self.id, "robots": list(self.robots), "rounds": self.rounds,
            "field": list(self.field), "seed": self.seed, "gun_cooling": self.gun_cooling,
            "inactivity": self.inactivity, "sentry_border": self.sentry_border, "hide_names": self.hide_names,
            "telemetry_prefix": self.telemetry_prefix, "scores": self.scores,
            "snapshot_every": self.snapshot_every, "robot_output": self.robot_output,
            "turn_delay_ms": self.turn_delay_ms, "fresh_data": self.fresh_data,
        }
        if self.files:
            cmd["files"] = [{"path": p, "base64": base64.b64encode(b).decode("ascii")} for p, b in self.files.items()]
        return cmd

    def to_json(self) -> str:
        return json.dumps(self.command(), ensure_ascii=False, separators=(",", ":"))


@dataclass
class RobotRound:
    """One robot in one round (from round_ended). Scores are this round's."""
    index: int
    name: str
    place: int                  # 1 = survived longest; robots dying in the same turn share a place
    death_turn: int | None      # None = alive at the end
    energy: float
    score: float
    survival: float
    last_survivor_bonus: float
    bullet_damage: float
    bullet_kill_bonus: float
    ram_damage: float
    ram_kill_bonus: float
    skipped_turns: int
    telemetry_lines: int


@dataclass
class RoundResult:
    round: int
    turns: int
    ms: float
    robots: list[RobotRound]

    def by_name(self, name: str) -> RobotRound:
        for r in self.robots:
            if r.name == name:
                return r
        raise KeyError(name)


@dataclass
class RobotTotal:
    """One robot's battle result as Robocode reports it (integers, like the results dialog)."""
    rank: int
    name: str
    score: int
    survival: int
    last_survivor_bonus: int
    bullet_damage: int
    bullet_kill_bonus: int
    ram_damage: int
    ram_kill_bonus: int
    firsts: int
    seconds: int
    thirds: int


@dataclass
class BattleResult:
    id: str
    spec: BattleSpec
    robots: list[str] = _field(default_factory=list)          # names as Robocode resolved them
    rounds: list[RoundResult] = _field(default_factory=list)
    totals: list[RobotTotal] = _field(default_factory=list)   # sorted by rank
    aborted: bool = False
    error: str | None = None
    turns: int = 0
    ms: float = 0.0
    rounds_per_s: float = 0.0
    digest: str = ""
    telemetry: list[tuple[int, int, int, str]] = _field(default_factory=list)  # (round, turn, robot index, line)
    messages: list[str] = _field(default_factory=list)        # battle_error and system lines
    # (round, turn, robot index, text): system lines about a robot (not the routine ones) and, if the spec asked
    # for robot_output, the robots' other console lines
    console: list[tuple[int, int, int, str]] = _field(default_factory=list)
    worker: int | None = None

    @property
    def ok(self) -> bool:
        return not self.aborted and self.error is None

    def to_dict(self, telemetry: bool = False) -> dict[str, Any]:
        d = asdict(self)
        d["spec"].pop("files", None)
        if not telemetry:
            d.pop("telemetry")
        return d


def parse_event(line: str | bytes) -> dict[str, Any]:
    try:
        ev = json.loads(line)
    except json.JSONDecodeError as e:
        raise ProtocolError(f"runner sent a line that is not JSON: {line[:200]!r}") from e
    if not isinstance(ev, dict) or "type" not in ev:
        raise ProtocolError(f"runner sent a line without a type: {line[:200]!r}")
    return ev


def round_result(ev: dict[str, Any]) -> RoundResult:
    return RoundResult(round=ev["round"], turns=ev["turns"], ms=ev["ms"],
                       robots=[RobotRound(**r) for r in ev["robots"]])


def apply_finished(result: BattleResult, ev: dict[str, Any]) -> None:
    result.aborted = ev["aborted"]
    result.error = ev.get("error")
    result.turns = ev.get("turns", 0)
    result.ms = ev.get("ms", 0.0)
    result.rounds_per_s = ev.get("rounds_per_s", 0.0)
    result.digest = ev.get("digest", "")
    result.totals = [RobotTotal(**r) for r in ev.get("results", [])]
