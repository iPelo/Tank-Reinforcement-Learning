"""Benchmarks for Milestone 1.

baseline  how the robots we know do against each other: class-style 6-round melees (your robot and the
          classmates' robots), a melee with the sample robots, and 1v1 against every opponent
speed     rounds per second for 1 to N parallel workers, with telemetry on, like training will run
checks    the Milestone 1 checks: 1,000+ rounds without errors, the same seed gives the same battle,
          and a telemetry line arrives for every turn of the test robot
"""
from __future__ import annotations

import collections
import json
import math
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


def telemetry_report(results: list[BattleResult], robot: str = PROBE) -> dict[str, Any]:
    """Checks every round of `robot`: every line parses, seq counts 0, 1, 2, ... without gaps or repeats, and there
    is a decision for every turn that could still change its result (times 0 to decided_turn - 1), except for
    turns that Robocode reports as skipped (the robot was too slow, usually because the CPU was busy)."""
    rounds = lines = bad_lines = bad_rounds = 0
    every_turn = gaps_from_skipped = missing_total = skipped_total = 0
    problems: list[str] = []
    timed_decisions = 0
    time_sum_us = 0.0
    time_max_us = 0

    def problem(text: str) -> None:
        if len(problems) < 20:
            problems.append(text)

    for res in results:
        if not res.ok:
            continue
        mine = {i for i, n in enumerate(res.robots) if base_name(n) == robot}
        per_round: dict[tuple[int, int], list[Decision]] = collections.defaultdict(list)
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
            elif isinstance(item, Note) and item.kind == "S" and "mean_us" in item.info:
                n = int(item.info.get("decisions", 0))
                timed_decisions += n
                time_sum_us += n * float(item.info["mean_us"])
                time_max_us = max(time_max_us, int(item.info.get("max_us", 0)))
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
                missing = end - sum(1 for d in decisions if d.time < end)
                missing_total += missing
                skipped_total += r.skipped_turns
                if missing == 0 and not seq_problems:
                    every_turn += 1
                elif 0 < missing <= r.skipped_turns and not seq_problems:
                    gaps_from_skipped += 1
                else:
                    bad_rounds += 1
                    if missing:
                        problem(f"{res.id} round {rr.round}: {missing} of turns 0..{end - 1} have no decision, "
                                f"{r.skipped_turns} turns skipped")
    return {"robot": robot, "rounds": rounds, "lines": lines, "unparseable_lines": bad_lines,
            "rounds_with_a_decision_every_turn": every_turn,
            "rounds_with_gaps_only_at_skipped_turns": gaps_from_skipped,
            "rounds_with_unexplained_gaps": bad_rounds,
            "turns_without_decision": missing_total, "skipped_turns": skipped_total,
            # time the robot spent per decision, measured by the robot itself (S lines)
            "decision_us_mean": round(time_sum_us / timed_decisions, 1) if timed_decisions else None,
            "decision_us_max": time_max_us if timed_decisions else None,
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
    if "speed" in summary:
        out += ["## Speed", "", "Rounds per second with the probe robot and telemetry parsed in Python.", "",
                _table(summary["speed"], [("workload", "Workload"), ("workers", "Workers"), ("rounds", "Rounds"),
                                          ("seconds", "Seconds"), ("rounds_per_s", "Rounds/s"),
                                          ("turns_per_s", "Turns/s"), ("skipped_turns", "Skipped turns"),
                                          ("failed", "Failed")]), ""]
    return "\n".join(out)
