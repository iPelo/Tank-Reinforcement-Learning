"""Benchmarks for Milestone 1.

baseline  how the robots we know do against each other: class-style 6-round melees (your robot and the
          classmates' robots), a melee with the sample robots, and 1v1 against every opponent
speed     rounds per second for 1 to N parallel workers, with telemetry on, like training will run
checks    the Milestone 1 checks: 1,000+ rounds without errors, the same seed gives the same battle,
          and a telemetry line arrives for every turn of the test robot
skeleton  Milestone 2: the AI robot (rcai.AIBot, fixed rule) plays full battles against every sample robot without
          skipped turns or errors, and plays the baseline's battles in ObiWanCleanobi's seat, with the same seeds
"""
from __future__ import annotations

import collections
import json
import math
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .config import BattleSettings
from .sim.protocol import BattleResult, BattleSpec, RobotRound, RoundResult
from .sim.pool import RunnerPool
from .stats import mean_ci, wilson
from .telemetry.schema import Decision, Note, TelemetryError, check_sequence, parse_line

PROBE = "rcai.Probe"
AIBOT = "rcai.AIBot"
SAMPLES = ["sample.Walls", "sample.SpinBot", "sample.Crazy", "sample.Tracker", "sample.RamFire", "sample.Fire",
           "sample.Corners", "sample.TrackFire", "sample.VelociRobot", "sample.SittingDuck"]
Log = Callable[[str], None]


def spec(robots: list[str], battle: BattleSettings, seed: int, tag: str, rounds: int | None = None,
         **extra: Any) -> BattleSpec:
    return BattleSpec(robots=list(robots), rounds=rounds or battle.rounds, field=tuple(battle.field), seed=seed,
                      gun_cooling=battle.gun_cooling, inactivity=battle.inactivity,
                      sentry_border=battle.sentry_border, tag=tag, **extra)


def short(name: str) -> str:
    """hansolo.ObiWanCleanobi* -> ObiWanCleanobi"""
    return name.rstrip("*").split(" ")[0].split(".")[-1]


def base_name(name: str) -> str:
    """Robocode's name for a robot in a battle, without the '*' or a ' (2)' duplicate number."""
    return name.split(" (")[0].rstrip("*")


class Progress:
    def __init__(self, total: int, log: Log, every: float = 10.0):
        self.total, self.log, self.every = total, log, every
        self.done = self.rounds = self.failed = 0
        self.t0 = self.last = time.monotonic()

    def __call__(self, r: BattleResult) -> None:
        self.done += 1
        self.rounds += len(r.rounds)
        self.failed += 0 if r.ok else 1
        now = time.monotonic()
        if now - self.last >= self.every or self.done == self.total:
            self.last = now
            rate = self.rounds / max(now - self.t0, 1e-9)
            self.log(f"  {self.done}/{self.total} battles, {self.rounds} rounds, {rate:.1f} rounds/s"
                     + (f", {self.failed} failed" if self.failed else ""))


# ---- summaries -------------------------------------------------------------------------------------------

@dataclass
class RobotStats:
    name: str
    rounds: int = 0
    places: list[int] = field(default_factory=list)
    firsts: int = 0
    battles: int = 0
    battle_wins: int = 0
    score_shares: list[float] = field(default_factory=list)
    skipped_turns: int = 0

    def row(self) -> dict[str, Any]:
        lo, hi = wilson(self.firsts, self.rounds)
        blo, bhi = wilson(self.battle_wins, self.battles)
        place = mean_ci([float(p) for p in self.places])
        share = mean_ci(self.score_shares)
        return {
            "robot": self.name, "rounds": self.rounds, "mean_place": round(place[0], 2),
            "first_place_rate": round(self.firsts / self.rounds, 3) if self.rounds else None,
            "first_place_ci95": [round(lo, 3), round(hi, 3)],
            "battles": self.battles, "battle_win_rate": round(self.battle_wins / self.battles, 3) if self.battles else None,
            "battle_win_ci95": [round(blo, 3), round(bhi, 3)],
            "mean_score_share": round(share[0], 3) if not math.isnan(share[0]) else None,
            "skipped_turns": self.skipped_turns,
        }


def melee_table(results: list[BattleResult]) -> list[dict[str, Any]]:
    stats: dict[str, RobotStats] = {}
    for res in results:
        if not res.ok:
            continue
        for rnd in res.rounds:
            for r in rnd.robots:
                s = stats.setdefault(base_name(r.name), RobotStats(base_name(r.name)))
                s.rounds += 1
                s.places.append(r.place)
                s.firsts += r.place == 1
                s.skipped_turns += r.skipped_turns
        total = sum(t.score for t in res.totals) or 1
        for t in res.totals:
            s = stats.setdefault(base_name(t.name), RobotStats(base_name(t.name)))
            s.battles += 1
            s.battle_wins += t.rank == 1
            s.score_shares.append(t.score / total)
    rows = [s.row() for s in stats.values()]
    return sorted(rows, key=lambda r: (r["mean_place"], -(r["mean_score_share"] or 0)))


def duel_table(results: list[BattleResult], me: str) -> list[dict[str, Any]]:
    by_opponent: dict[str, list[BattleResult]] = collections.defaultdict(list)
    for res in results:
        if res.ok:
            opponent = next(base_name(n) for n in res.robots if base_name(n) != base_name(me))
            by_opponent[opponent].append(res)
    rows = []
    for opponent, group in by_opponent.items():
        won = rounds = battles_won = 0
        shares = []
        for res in group:
            for rnd in res.rounds:
                rounds += 1
                mine = next(r for r in rnd.robots if base_name(r.name) == base_name(me))
                won += mine.place == 1 and any(r.death_turn is not None for r in rnd.robots if r is not mine)
            total = sum(t.score for t in res.totals) or 1
            mine_total = next(t for t in res.totals if base_name(t.name) == base_name(me))
            battles_won += mine_total.rank == 1
            shares.append(mine_total.score / total)
        lo, hi = wilson(won, rounds)
        rows.append({"opponent": opponent, "battles": len(group), "rounds": rounds,
                     "round_win_rate": round(won / rounds, 3) if rounds else None,
                     "round_win_ci95": [round(lo, 3), round(hi, 3)],
                     "battle_win_rate": round(battles_won / len(group), 3),
                     "mean_score_share": round(sum(shares) / len(shares), 3)})
    return sorted(rows, key=lambda r: r["round_win_rate"] or 0)


# ---- suites ----------------------------------------------------------------------------------------------

def baseline(pool: RunnerPool, me: str, course: list[str], battle: BattleSettings, *, melee_battles: int = 30,
             duel_battles: int = 10, seed: int = 1000, log: Log = print) -> tuple[dict[str, Any], list[BattleResult]]:
    specs = []
    class_melee = [me] + [r for r in course if base_name(r) != base_name(me)]
    sample_melee = [me] + SAMPLES
    for k in range(melee_battles):
        specs.append(spec(class_melee, battle, seed + k, "class_melee", telemetry_prefix=None))
        specs.append(spec(sample_melee, battle, seed + 500 + k, "sample_melee", telemetry_prefix=None))
    opponents = [r for r in course if base_name(r) != base_name(me)] + SAMPLES
    for i, opp in enumerate(opponents):
        for k in range(duel_battles):
            specs.append(spec([me, opp], battle, seed + 2000 + 100 * i + k, "duel", telemetry_prefix=None))
    log(f"Baseline: {len(specs)} battles on {len(pool)} workers "
        f"({melee_battles} class melees with {len(class_melee)} robots, {melee_battles} sample melees, "
        f"{duel_battles} 1v1 battles against each of {len(opponents)} opponents)")
    t0 = time.monotonic()
    results = pool.run_all(specs, on_result=Progress(len(specs), log))
    elapsed = time.monotonic() - t0
    by_tag = collections.defaultdict(list)
    for r in results:
        by_tag[r.spec.tag].append(r)
    summary = {
        "me": me,
        "class_melee_robots": [short(r) for r in class_melee],
        "class_melee": melee_table(by_tag["class_melee"]),
        "sample_melee": melee_table(by_tag["sample_melee"]),
        "duels": duel_table(by_tag["duel"], me),
        "battles": len(results), "failed": sum(not r.ok for r in results),
        "rounds": sum(len(r.rounds) for r in results), "seconds": round(elapsed, 1),
        "errors": [f"{r.id} {r.spec.tag} {r.robots}: {r.error}" for r in results if not r.ok][:20],
    }
    return summary, results


def decided_turn(rr: RoundResult, r: RobotRound) -> int:
    """The turn in which this robot died or the round was decided (the last other robot died), whichever came first.

    Robocode runs each turn as: physics (moves, bullets, deaths), then it wakes the robots, which choose their next
    move with getTime() equal to that turn. So a decision made at time t takes effect in turn t + 1, and decisions
    made at this turn or later cannot change the robot's result. (A robot that died is woken once more to handle
    its death and prints one last, useless decision. Survivors keep running for 120 turns after the round is
    decided, then Robocode halts them and ends the round 150 turns after it was decided.)"""
    others = [o.death_turn for o in rr.robots if o.index != r.index]
    decided = max(others) if others and all(t is not None for t in others) else None
    ends = [t for t in (r.death_turn, decided) if t is not None]
    return min(ends) if ends else rr.turns


def late_turns(times: list[int], end: int, interval: int = 1) -> tuple[int, int]:
    """For a robot that decides every `interval` turns (at 0, interval, 2 x interval, ...): the turns by which its
    decisions in 0..end - 1 came late or are missing, and how many came too early. `times` are the decision times
    below `end`, in order. A skipped turn delays a decision by one turn, so a robot that never misses a decision on
    its own is late by at most the number of turns Robocode skipped. With interval 1 this is the number of turns
    without a decision."""
    late = early = 0
    prev = -interval
    for t in times:
        gap = t - prev
        if gap < interval:
            early += 1
        late += max(0, gap - interval)
        prev = t
    return late + max(0, end - prev - interval), early


def telemetry_report(results: list[BattleResult], robot: str = PROBE) -> dict[str, Any]:
    """Checks every round of `robot`: every line parses, seq counts 0, 1, 2, ... without gaps or repeats, and there
    is a decision at every decision turn that could still change its result (times 0 to decided_turn - 1), except
    where Robocode skipped turns (the robot was too slow, usually because the CPU was busy). A robot decides every
    turn unless its I line says otherwise (interval=k: every k turns, as rcai.AIBot)."""
    rounds = lines = bad_lines = bad_rounds = 0
    every_turn = gaps_from_skipped = missing_total = skipped_total = 0
    problems: list[str] = []
    timed = {"decision": [0, 0.0, 0], "turn": [0, 0.0, 0]}   # per unit: count, sum of µs, max µs
    p99_max = 0
    intervals_seen: set[int] = set()

    def problem(text: str) -> None:
        if len(problems) < 20:
            problems.append(text)

    for res in results:
        if not res.ok:
            continue
        mine = {i for i, n in enumerate(res.robots) if base_name(n) == robot}
        per_round: dict[tuple[int, int], list[Decision]] = collections.defaultdict(list)
        intervals: dict[tuple[int, int], int] = {}
        for rnd, _turn, idx, line in res.telemetry:
            if idx not in mine:
                continue
            lines += 1
            try:
                item = parse_line(line)
            except TelemetryError as e:
                bad_lines += 1
                problem(f"{res.id}: {e}")
                continue
            if isinstance(item, Decision):
                per_round[(rnd, idx)].append(item)
            elif isinstance(item, Note) and item.kind == "I":
                intervals[(rnd, idx)] = int(item.info.get("interval", 1))
            elif isinstance(item, Note) and item.kind == "S" and "mean_us" in item.info:
                # times per turn if the robot says how many turns it timed (AIBot), else per decision (Probe)
                unit = "turn" if "turns" in item.info else "decision"
                n = int(item.info.get("turns" if unit == "turn" else "decisions", 0))
                acc = timed[unit]
                acc[0] += n
                acc[1] += n * float(item.info["mean_us"])
                acc[2] = max(acc[2], int(item.info.get("max_us", 0)))
                p99_max = max(p99_max, int(item.info.get("p99_us", 0)))
        for rr in res.rounds:
            for r in rr.robots:
                if r.index not in mine:
                    continue
                rounds += 1
                decisions = per_round.get((rr.round, r.index), [])
                seq_problems = check_sequence(decisions)
                for text in seq_problems:
                    problem(f"{res.id}: {text}")
                end = decided_turn(rr, r)
                interval = intervals.get((rr.round, r.index), 1)
                intervals_seen.add(interval)
                missing, early = late_turns([d.time for d in decisions if d.time < end], end, interval)
                missing_total += missing
                skipped_total += r.skipped_turns
                if early:
                    problem(f"{res.id} round {rr.round}: {early} decisions less than {interval} turns apart")
                if missing == 0 and not seq_problems and not early:
                    every_turn += 1
                elif 0 < missing <= r.skipped_turns and not seq_problems and not early:
                    gaps_from_skipped += 1
                else:
                    bad_rounds += 1
                    if missing:
                        problem(f"{res.id} round {rr.round}: decisions in turns 0..{end - 1} are {missing} turns "
                                f"late or missing (every {interval} turns), {r.skipped_turns} turns skipped")

    def mean(acc: list) -> float | None:
        return round(acc[1] / acc[0], 1) if acc[0] else None

    return {"robot": robot, "rounds": rounds, "lines": lines, "unparseable_lines": bad_lines,
            "decision_interval": sorted(intervals_seen),
            "rounds_with_a_decision_every_turn": every_turn,
            "rounds_with_gaps_only_at_skipped_turns": gaps_from_skipped,
            "rounds_with_unexplained_gaps": bad_rounds,
            "turns_without_decision": missing_total, "skipped_turns": skipped_total,
            # time the robot spent, measured by the robot itself (S lines): per decision (Probe) or per turn (AIBot)
            "decision_us_mean": mean(timed["decision"]),
            "decision_us_max": timed["decision"][2] if timed["decision"][0] else None,
            "turn_us_mean": mean(timed["turn"]),
            "turn_us_max": timed["turn"][2] if timed["turn"][0] else None,
            "turn_us_p99": p99_max if timed["turn"][0] else None,
            "problems": problems,
            "passed": rounds > 0 and bad_lines == 0 and bad_rounds == 0}


def checks(pool: RunnerPool, course: list[str], battle: BattleSettings, *, min_rounds: int = 1000,
           determinism_seeds: int = 5, seed: int = 5000, log: Log = print) -> tuple[dict[str, Any], list[BattleResult]]:
    # 1 + 2: many rounds with the probe (melees and 1v1s), telemetry on and checked line by line
    opponents = course + SAMPLES
    specs = []
    k = 0
    while sum(s.rounds for s in specs) < min_rounds:
        if k % 3 == 0:
            robots = [PROBE] + course
        elif k % 3 == 1:
            robots = [PROBE] + SAMPLES[:7]
        else:
            robots = [PROBE, opponents[(k // 3) % len(opponents)]]
        specs.append(spec(robots, battle, seed + k, "unattended", scores=True))
        k += 1
    # 3: determinism, every battle twice with the same seed. On one worker, so no turn is skipped because other
    # battles use the CPU, and with fresh data folders, so robots cannot remember the first run in the second.
    same_seed = []
    for d in range(determinism_seeds):
        for _ in range(2):
            same_seed.append(spec([PROBE] + SAMPLES[:5], battle, seed + 900 + d, f"determinism-{d}", fresh_data=True))
    for opp in opponents:
        for _ in range(2):
            same_seed.append(spec([PROBE, opp], battle, seed + 950, f"determinism-opp-{opp}", rounds=2,
                                  fresh_data=True))
    log(f"Checks: {len(specs)} battles ({sum(s.rounds for s in specs)} rounds) with telemetry on {len(pool)} "
        f"workers, then {len(same_seed)} battles for determinism on 1 worker")
    restarts0 = pool.restarts
    t0 = time.monotonic()
    results = pool.run_all(specs, on_result=Progress(len(specs), log), keep_telemetry=True)
    elapsed = time.monotonic() - t0
    det = pool.run_all(same_seed, on_result=Progress(len(same_seed), log, every=30), workers=1)
    groups = collections.defaultdict(list)
    for r in det:
        groups[r.spec.tag].append(r)

    def compare(group: list[BattleResult]) -> dict[str, Any]:
        same = len(group) == 2 and all(r.ok for r in group) and group[0].digest == group[1].digest
        skipped = sum(x.skipped_turns for r in group for rr in r.rounds for x in rr.robots)
        return {"same": same, "skipped_turns": skipped}

    probe_samples = {t: compare(g) for t, g in groups.items() if not t.startswith("determinism-opp-")}
    per_opponent = {t.removeprefix("determinism-opp-"): compare(g) for t, g in groups.items()
                    if t.startswith("determinism-opp-")}
    failed = [r for r in results if not r.ok]
    summary = {
        "unattended": {
            "battles": len(results), "rounds": sum(len(r.rounds) for r in results), "seconds": round(elapsed, 1),
            "failed_battles": len(failed), "runner_restarts": pool.restarts - restarts0,
            "errors": [f"{r.id}: {r.error}" for r in failed][:20],
            "robot_messages": sorted({m for r in results for m in r.messages})[:30],
            "passed": not failed and sum(len(r.rounds) for r in results) >= min_rounds,
        },
        "telemetry": telemetry_report(results),
        "determinism": {
            "probe_and_samples": probe_samples,
            "passed": bool(probe_samples) and all(v["same"] for v in probe_samples.values()),
            "per_opponent": dict(sorted(per_opponent.items())),
        },
    }
    return summary, results


def speed(make_pool: Callable[[int], RunnerPool], worker_counts: list[int], course: list[str],
          battle: BattleSettings, *, duel_battles: int = 48, melee_battles: int = 16, per_worker: int = 3,
          log: Log = print) -> list[dict]:
    """Rounds per second for each worker count, on two workloads with the probe and telemetry on: 1v1 against
    ObiWanCleanobi, and class-style melees. Every count runs the same first battles; with many workers there are
    more (at least `per_worker` each), so the last battles do not leave most workers idle."""
    rows = []
    me = "hansolo.ObiWanCleanobi"
    for workload in ("duel", "class_melee"):
        for w in worker_counts:
            if workload == "duel":
                specs = [spec([PROBE, me], battle, 7000 + k, workload, scores=True)
                         for k in range(max(duel_battles, per_worker * w))]
            else:
                specs = [spec([PROBE] + course, battle, 8000 + k, workload, scores=True)
                         for k in range(max(melee_battles, per_worker * w))]
            with make_pool(w) as pool:
                pool.run_all([spec([PROBE, "sample.Walls"], battle, 1, "warmup", rounds=1) for _ in range(w)])
                parsed = [0]

                def count_lines(_worker: int, ev: dict, parsed=parsed) -> None:
                    if ev["type"] == "turn" and "tel" in ev:
                        for _idx, line in ev["tel"]:
                            parse_line(line)
                            parsed[0] += 1

                t0 = time.monotonic()
                results = pool.run_all(specs, on_event=count_lines)
                sec = time.monotonic() - t0
            n_rounds = sum(len(r.rounds) for r in results)
            turns = sum(r.turns for r in results)
            skipped = sum(x.skipped_turns for r in results for rr in r.rounds for x in rr.robots)
            row = {"workload": workload, "workers": w, "battles": len(results), "rounds": n_rounds,
                   "seconds": round(sec, 2), "rounds_per_s": round(n_rounds / sec, 2),
                   "turns_per_s": round(turns / sec), "telemetry_lines": parsed[0],
                   "skipped_turns": skipped, "failed": sum(not r.ok for r in results)}
            log(f"  {workload:12s} {w:2d} workers: {row['rounds_per_s']:7.2f} rounds/s, "
                f"{row['turns_per_s']:6d} turns/s, {skipped} skipped turns")
            rows.append(row)
    return rows


_BANNER = re.compile(r"^(=+|Round \d+ of \d+)$")   # Robocode's round header in every robot's console


def robot_console(results: list[BattleResult], robot: str) -> list[str]:
    """Console lines of `robot` that are not telemetry: system messages about it (other than skipped turns and the
    routine ones) and anything else it printed, such as a stack trace. A robot that only prints telemetry has none."""
    out = []
    for res in results:
        mine = {i for i, n in enumerate(res.robots) if base_name(n) == robot}
        for rnd, turn, idx, text in res.console:
            if idx in mine and not _BANNER.match(text.strip()):
                out.append(f"{res.id} round {rnd} turn {turn}: {text}")
    return out


class SummaryLines:
    """Collects the S lines (round summaries with the robot's own timing) of every battle as the events arrive, so
    the timing covers battles whose telemetry is not kept."""

    def __init__(self) -> None:
        self.lines: list[tuple[int, int, int, str]] = []
        self.lock = threading.Lock()

    def __call__(self, _worker: int, ev: dict) -> None:
        if ev["type"] == "turn" and "tel" in ev:
            found = [(ev["round"], ev["turn"], idx, line) for idx, line in ev["tel"] if line.startswith("RCAI1|S|")]
            if found:
                with self.lock:
                    self.lines.extend(found)


def _row(rows: list[dict[str, Any]], key: str, name: str) -> dict[str, Any] | None:
    return next((r for r in rows if r[key] == name), None)


def skeleton(pool: RunnerPool, robot: str, reference: str, course: list[str], battle: BattleSettings, *,
             melee_battles: int = 30, duel_battles: int = 10, sample_battles: int = 10, check_workers: int | None = None,
             seed: int = 1000, log: Log = print) -> tuple[dict[str, Any], list[BattleResult]]:
    """Milestone 2. First the check: `robot` plays `sample_battles` 1v1 battles against each sample robot and as many
    melees with all of them, on `check_workers` workers (fewer than all, so a busy CPU does not skip turns), with its
    telemetry and console checked. Then the comparison: the baseline's battles (class melees, sample melees, 1v1
    against every opponent) once with `robot` and once with `reference` in the same seat and with the same seeds,
    plus `robot` against `reference` 1v1. The seeds are the baseline's, so the reference rows repeat it.
    Robot names may end in '*' (robots without a .properties file); the summary uses them without it."""
    others = [r for r in course if base_name(r) != base_name(reference)]
    reference_seat = reference
    robot, reference = base_name(robot), base_name(reference)
    check_specs = []
    for i, opp in enumerate(SAMPLES):
        for k in range(sample_battles):
            check_specs.append(spec([robot, opp], battle, seed + 5000 + 100 * i + k, f"check_duel:{short(opp)}",
                                    robot_output=1000))
    for k in range(sample_battles):
        check_specs.append(spec([robot] + SAMPLES, battle, seed + 6000 + k, "check_melee", robot_output=1000))
    workers = check_workers or max(1, len(pool) // 2)
    # one short battle per runner first, so the check does not time Robocode's own start-up (JIT, first battle)
    pool.run_all([spec([robot, "sample.Walls"], battle, 1, "warmup", rounds=1) for _ in range(len(pool))])
    log(f"Skeleton check: {len(check_specs)} battles of {robot} against the sample robots on {workers} workers")
    t0 = time.monotonic()
    checked = pool.run_all(check_specs, on_result=Progress(len(check_specs), log), keep_telemetry=True,
                           workers=workers)
    check_seconds = time.monotonic() - t0

    # the comparison: the baseline's battles and seeds, with each robot in the same seat
    specs = []
    for who in (robot, reference_seat):
        for k in range(melee_battles):
            specs.append(spec([who] + others, battle, seed + k, f"class_melee:{base_name(who)}"))
            specs.append(spec([who] + SAMPLES, battle, seed + 500 + k, f"sample_melee:{base_name(who)}"))
        for i, opp in enumerate(others + SAMPLES):
            for k in range(duel_battles):
                specs.append(spec([who, opp], battle, seed + 2000 + 100 * i + k, f"duel:{base_name(who)}"))
    for k in range(2 * duel_battles):
        specs.append(spec([robot, reference_seat], battle, seed + 4000 + k, "head_to_head"))
    log(f"Skeleton comparison: {len(specs)} battles on {len(pool)} workers ({robot} and {reference} in the same "
        f"seat: {melee_battles} class melees, {melee_battles} sample melees, {duel_battles} 1v1 battles against "
        f"each of {len(others) + len(SAMPLES)} opponents; {2 * duel_battles} battles against each other)")
    summaries = SummaryLines()
    t0 = time.monotonic()
    compared = pool.run_all(specs, on_result=Progress(len(specs), log), on_event=summaries)
    compare_seconds = time.monotonic() - t0
    by_tag = collections.defaultdict(list)
    for r in compared:
        by_tag[r.spec.tag].append(r)

    # the check's verdict
    per_sample = []
    for opp in SAMPLES:
        group = [r for r in checked if r.spec.tag == f"check_duel:{short(opp)}"]
        rows = duel_table(group, robot)
        row = rows[0] if rows else {}
        per_sample.append({"opponent": short(opp), "battles": len(group), "failed": sum(not r.ok for r in group),
                           "rounds": row.get("rounds", 0), "round_win_rate": row.get("round_win_rate"),
                           "skipped_turns": _skipped(group, robot), "console_lines": len(robot_console(group, robot))})
    melee_group = [r for r in checked if r.spec.tag == "check_melee"]
    melee_row = _row(melee_table(melee_group), "robot", base_name(robot)) or {}
    telemetry = telemetry_report(checked, robot)
    console = robot_console(checked, robot)
    failed = [r for r in checked if not r.ok]
    skipped = _skipped(checked, robot)
    check = {
        "robot": robot, "battles": len(checked), "rounds": sum(len(r.rounds) for r in checked),
        "seconds": round(check_seconds, 1), "workers": workers, "failed_battles": len(failed),
        "errors": [f"{r.id} {r.spec.tag}: {r.error}" for r in failed][:20],
        "skipped_turns": skipped, "console": console[:30], "console_lines": len(console),
        "per_sample": per_sample,
        "sample_melee": {"rounds": melee_row.get("rounds", 0), "mean_place": melee_row.get("mean_place"),
                         "first_place_rate": melee_row.get("first_place_rate"),
                         "skipped_turns": _skipped(melee_group, robot)},
        "telemetry": telemetry,
        "passed": not failed and skipped == 0 and not console and telemetry["passed"],
    }

    # timing over every battle the robot played
    timing_results = [BattleResult(id="summaries", spec=BattleSpec(robots=[robot]), robots=[robot],
                                   telemetry=summaries.lines)]
    all_timing = telemetry_report(checked + timing_results, robot)

    def melee_pair(kind: str) -> dict[str, Any]:
        mine = melee_table(by_tag[f"{kind}:{robot}"])
        ref = melee_table(by_tag[f"{kind}:{reference}"])
        return {"robot": _row(mine, "robot", base_name(robot)), "reference": _row(ref, "robot", base_name(reference)),
                "table": mine}

    duels_mine = duel_table(by_tag[f"duel:{robot}"], robot)
    duels_ref = {r["opponent"]: r for r in duel_table(by_tag[f"duel:{reference}"], reference)}
    duels = [{"opponent": r["opponent"], "rounds": r["rounds"],
              "robot_round_win_rate": r["round_win_rate"], "robot_ci95": r["round_win_ci95"],
              "robot_score_share": r["mean_score_share"],
              "reference_round_win_rate": duels_ref.get(r["opponent"], {}).get("round_win_rate"),
              "reference_ci95": duels_ref.get(r["opponent"], {}).get("round_win_ci95"),
              "reference_score_share": duels_ref.get(r["opponent"], {}).get("mean_score_share")}
             for r in duels_mine]
    h2h = duel_table(by_tag["head_to_head"], robot)
    summary = {
        "robot": robot, "reference": reference,
        "check": check,
        # the check's battles (fewer workers) and every battle of the robot (the comparison runs on all workers)
        "timing": {"turn_us_mean": all_timing["turn_us_mean"], "turn_us_max": all_timing["turn_us_max"],
                   "turn_us_p99": all_timing["turn_us_p99"],
                   "rounds": sum(len(r.rounds) for r in checked + compared
                                 if any(base_name(n) == robot for n in r.robots)),
                   "skipped_turns": _skipped(checked, robot) + _skipped(compared, robot),
                   "reference_skipped_turns": _skipped(compared, reference),
                   "reference_rounds": sum(len(r.rounds) for r in compared
                                           if any(base_name(n) == reference for n in r.robots))},
        "class_melee": melee_pair("class_melee"),
        "sample_melee": melee_pair("sample_melee"),
        "duels": duels,
        "head_to_head": h2h[0] if h2h else None,
        "battles": len(compared), "failed": sum(not r.ok for r in compared), "seconds": round(compare_seconds, 1),
        "errors": [f"{r.id} {r.spec.tag} {r.robots}: {r.error}" for r in compared if not r.ok][:20],
    }
    return summary, checked + compared


def _skipped(results: list[BattleResult], robot: str) -> int:
    return sum(x.skipped_turns for r in results for rr in r.rounds for x in rr.robots if base_name(x.name) == robot)


def write_report(out_dir: Path, name: str, summary: Any, results: list[BattleResult] | None = None) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{name}.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    if results is not None:
        with open(out_dir / f"{name}-battles.jsonl", "w") as f:
            for r in results:
                f.write(json.dumps(r.to_dict(), ensure_ascii=False) + "\n")
    return out_dir / f"{name}.json"


# ---- Markdown summary ------------------------------------------------------------------------------------

def _table(rows: list[dict[str, Any]], columns: list[tuple[str, str]]) -> str:
    def cell(v: Any) -> str:
        if isinstance(v, float):
            return f"{v:.3g}" if abs(v) < 1000 else f"{v:.0f}"
        if isinstance(v, list) and len(v) == 2:
            return f"{cell(v[0])} to {cell(v[1])}"
        return "" if v is None else str(v)
    head = "| " + " | ".join(title for _, title in columns) + " |"
    sep = "|" + "|".join("---" for _ in columns) + "|"
    body = ["| " + " | ".join(cell(r.get(key)) for key, _ in columns) + " |" for r in rows]
    return "\n".join([head, sep, *body])


def _short_names(rows: list[dict[str, Any]], key: str) -> list[dict[str, Any]]:
    """Class names only in the Markdown tables (the JSON keeps package.Class): shorter, and the package names of
    classmates' robots stay out of documents that may be shared."""
    return [{**r, key: short(r[key])} for r in rows]


def markdown(summary: dict[str, Any]) -> str:
    env = summary.get("environment", {})
    cores = (f"{env['performance_cores']} performance + {env.get('efficiency_cores', '?')} efficiency cores"
             if env.get("performance_cores") else f"{env.get('cpus')} CPUs")
    out = ["# Benchmark results", "",
           f"Machine: {env.get('cpu') or env.get('machine')} ({cores}), {env.get('platform')}",
           f"Robocode {env.get('robocode')} on Java {env.get('java')}, CPU constant {env.get('cpu_constant_ns')} ns, "
           f"{env.get('workers')} workers", ""]
    if "checks" in summary:
        c = summary["checks"]
        u, t, d = c["unattended"], c["telemetry"], c["determinism"]
        out += ["## Checks", "",
                f"- Unattended: {u['rounds']} rounds in {u['battles']} battles, {u['failed_battles']} failed, "
                f"{u['runner_restarts']} runner restarts: {'passed' if u['passed'] else 'FAILED'}",
                f"- Telemetry: {t['lines']} lines from {t['rounds']} rounds of {t['robot']}. "
                f"{t['rounds_with_a_decision_every_turn']} rounds have a decision for every turn until the robot "
                f"died or the round was decided, {t['rounds_with_gaps_only_at_skipped_turns']} miss only turns "
                f"Robocode skipped ({t['skipped_turns']} skipped turns), {t['rounds_with_unexplained_gaps']} have "
                f"other gaps, {t['unparseable_lines']} lines did not parse: {'passed' if t['passed'] else 'FAILED'}",
                f"- Decision time of the probe, measured inside the robot: {t['decision_us_mean']} µs on average, "
                f"{t['decision_us_max']} µs at most (Robocode allows {env.get('cpu_constant_ns')} ns per turn)",
                f"- Determinism (probe and sample robots, same seed twice, one worker): "
                f"{sum(v['same'] for v in d['probe_and_samples'].values())} of {len(d['probe_and_samples'])} "
                f"identical: {'passed' if d['passed'] else 'FAILED'}",
                "- Same seed twice, 1v1 against the probe (identical? skipped turns): "
                + ", ".join(f"{short(k)} {'yes' if v['same'] else 'no'}"
                            + (f" ({v['skipped_turns']} skipped)" if v["skipped_turns"] else "")
                            for k, v in d["per_opponent"].items()),
                ""]
    if "baseline" in summary:
        b = summary["baseline"]
        cols = [("robot", "Robot"), ("rounds", "Rounds"), ("mean_place", "Mean place"),
                ("first_place_rate", "1st place rate"), ("first_place_ci95", "95% CI"),
                ("battle_win_rate", "Battle wins"), ("mean_score_share", "Score share"),
                ("skipped_turns", "Skipped turns")]
        out += ["## Baseline", "",
                f"{b['battles']} battles, {b['rounds']} rounds in {b['seconds']} s, {b['failed']} failed.", "",
                f"### Class melee ({len(b['class_melee_robots'])} robots, 6 rounds per battle)", "",
                _table(_short_names(b["class_melee"], "robot"), cols), "",
                "### Melee with the sample robots", "", _table(_short_names(b["sample_melee"], "robot"), cols), "",
                f"### 1v1: {short(b['me'])} against each opponent", "",
                _table(_short_names(b["duels"], "opponent"), [("opponent", "Opponent"), ("rounds", "Rounds"), ("round_win_rate", "Rounds won"),
                                    ("round_win_ci95", "95% CI"), ("battle_win_rate", "Battles won"),
                                    ("mean_score_share", "Score share")]), ""]
    if "skeleton" in summary:
        out += skeleton_markdown(summary["skeleton"], env)
    if "speed" in summary:
        out += ["## Speed", "", "Rounds per second with the probe robot and telemetry parsed in Python.", "",
                _table(summary["speed"], [("workload", "Workload"), ("workers", "Workers"), ("rounds", "Rounds"),
                                          ("seconds", "Seconds"), ("rounds_per_s", "Rounds/s"),
                                          ("turns_per_s", "Turns/s"), ("skipped_turns", "Skipped turns"),
                                          ("failed", "Failed")]), ""]
    return "\n".join(out)


def skeleton_markdown(k: dict[str, Any], env: dict[str, Any]) -> list[str]:
    robot, ref = short(k["robot"]), short(k["reference"])
    c, t, tm = k["check"], k["check"]["telemetry"], k["timing"]
    out = ["## Robot skeleton (Milestone 2)", "",
           f"### Check: {robot} against every sample robot", "",
           f"- {c['battles']} battles ({c['rounds']} rounds) on {c['workers']} workers: {c['failed_battles']} failed, "
           f"{c['skipped_turns']} skipped turns of {robot}, {c['console_lines']} console lines other than telemetry: "
           f"{'passed' if c['passed'] else 'FAILED'}",
           f"- Telemetry: {t['lines']} lines from {t['rounds']} rounds, a decision every "
           f"{', '.join(str(i) for i in t['decision_interval'])} turns. {t['rounds_with_a_decision_every_turn']} rounds "
           f"have every decision until {robot} died or the round was decided, "
           f"{t['rounds_with_gaps_only_at_skipped_turns']} are late only where Robocode skipped turns, "
           f"{t['rounds_with_unexplained_gaps']} have other gaps, {t['unparseable_lines']} lines did not parse: "
           f"{'passed' if t['passed'] else 'FAILED'}",
           f"- Time per turn in these battles, measured inside the robot: {t['turn_us_mean']} µs on average, 99 % of "
           f"a round's turns under {t['turn_us_p99']} µs in the worst round, {t['turn_us_max']} µs at most. "
           f"Robocode allows {env.get('cpu_constant_ns')} ns per turn.",
           f"- Over every battle of this benchmark ({tm['rounds']} rounds, most on {env.get('workers')} workers): "
           f"{tm['turn_us_mean']} µs on average, 99 % under {tm['turn_us_p99']} µs in the worst round, "
           f"{tm['turn_us_max']} µs at most; {tm['skipped_turns']} skipped turns of {robot}. {ref} in the same "
           f"battles: {tm['reference_skipped_turns']} skipped turns in {tm['reference_rounds']} rounds.",
           "", _table(c["per_sample"], [("opponent", "Opponent"), ("rounds", "Rounds"),
                                        ("round_win_rate", "Rounds won"), ("skipped_turns", "Skipped turns"),
                                        ("console_lines", "Console lines")]), ""]
    if c["console"]:
        out += ["Console lines:", "", "```", *c["console"][:10], "```", ""]
    cols = [("lineup", "Lineup"), ("robot", "Robot"), ("rounds", "Rounds"), ("mean_place", "Mean place"),
            ("first_place_rate", "1st place rate"), ("first_place_ci95", "95% CI"),
            ("battle_win_rate", "Battle wins"), ("mean_score_share", "Score share"), ("skipped_turns", "Skipped turns")]
    rows = []
    for key, title in (("class_melee", "Class melee"), ("sample_melee", "Sample melee")):
        for who in ("robot", "reference"):
            r = k[key][who]
            if r:
                rows.append({**r, "lineup": title, "robot": short(r["robot"])})
    out += [f"### {robot} in {ref}'s seat", "",
            f"The baseline's battles with the same seeds, once with {robot} and once with {ref} "
            f"({k['battles']} battles, {k['failed']} failed, {k['seconds']} s).", "",
            _table(rows, cols), "",
            f"Class melee with {robot}:", "",
            _table(_short_names(k["class_melee"]["table"], "robot"), cols[1:]), "",
            f"1v1 against each opponent (share of rounds won, 95% CI, and score share):", "",
            _table(_short_names(k["duels"], "opponent"),
                   [("opponent", "Opponent"), ("rounds", "Rounds"), ("robot_round_win_rate", f"{robot} won"),
                    ("robot_ci95", "95% CI"), ("reference_round_win_rate", f"{ref} won"), ("reference_ci95", "95% CI"),
                    ("robot_score_share", f"{robot} score"), ("reference_score_share", f"{ref} score")]), ""]
    h = k.get("head_to_head")
    if h:
        out += [f"{robot} against {ref} 1v1: {h['rounds']} rounds, {robot} won {h['round_win_rate']} of them "
                f"(95% CI {h['round_win_ci95'][0]} to {h['round_win_ci95'][1]}), score share {h['mean_score_share']}.",
                ""]
    return out
