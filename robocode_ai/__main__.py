"""Command line: python -m robocode_ai <command>

  setup      build the Java parts, install Robocode for training, copy the robots, make worker copies
  robots     list the robots the training install can load
  battle     run one battle and print the results
"""
from __future__ import annotations

import argparse
import sys
import time

from . import config
from .paths import LOGS_DIR
from .sim.install import (Layout, build_java, default_workers, import_opponents, install_own_robots,
                          install_robocode, make_worker_homes)
from .sim.java import JavaNotFound, find_java
from .sim.protocol import BattleSpec
from .sim.runner import Runner, RunnerError
from .telemetry.schema import Decision, parse_line

SAMPLE_PACKAGES = ("sample.", "sampleex.", "samplesentry.", "sampleteam.")


def log(msg: str) -> None:
    print(msg, flush=True)


def context(args):
    s = config.load()
    if getattr(args, "min_java", None):
        s.java.min_version = args.min_java
    java = find_java(s.java.min_version, s.java.home)
    return s, java, Layout.from_settings(s)


def course_robots(robots: list[dict]) -> list[str]:
    """Robots from the course: everything that is not a sample robot, not ours and not a team."""
    return sorted(r["name"] for r in robots
                  if not r["name"].startswith(SAMPLE_PACKAGES) and not r["name"].startswith("rcai.") and not r["team"])


def list_robots(s, java, layout) -> list[dict]:
    with Runner(layout.home, java, layout.runner_jar, name="list", log_file=LOGS_DIR / "runner-list.log",
                max_heap=s.java.max_heap) as r:
        return r.list_robots()


# ---- commands --------------------------------------------------------------------------------------------

def cmd_setup(args) -> int:
    s, java, layout = context(args)
    log(f"Java: {java}")
    if not args.skip_build:
        build_java(java, layout.root, log)
    log("Robocode installed." if install_robocode(java, s, layout, log) else f"Robocode is already in {layout.home}.")
    own = install_own_robots(layout)
    log(f"Our robots: {', '.join(own)}")
    copied = import_opponents(s.opponent_sources, s.opponents.skip, layout, log)
    log(f"Opponent folders copied: {len(copied)}" + (f" ({', '.join(sorted(copied))})" if copied else
        " (none: set [opponents] sources in config/local.toml)"))
    log("Starting Robocode once (it measures the CPU speed and indexes the robots)...")
    runner = Runner(layout.home, java, layout.runner_jar, name="setup", log_file=LOGS_DIR / "runner-setup.log",
                    max_heap=s.java.max_heap)
    ready = runner.start()
    robots = runner.list_robots()
    tail = runner.stderr_tail()
    runner.close()
    loaded_packages = {r["name"].split(".")[0] for r in robots}
    log(f"Robocode {ready['robocode']} on Java {ready['java']}: {len(robots)} robots, "
        f"CPU constant {ready['cpu_constant_ns']} ns per turn")
    for name in sorted(copied):
        if name not in loaded_packages and not name.endswith(".jar"):
            log(f"  warning: no robot from folder {name}/ can be loaded")
    for line in tail.splitlines():
        if line.startswith("Got an error with"):
            log("  " + line)
    n = args.workers or s.workers.count or default_workers()
    homes = make_worker_homes(layout, n)
    log(f"{len(homes)} worker copies in {layout.workers_dir}")
    log("Setup done. Try: python -m robocode_ai battle rcai.Probe sample.Walls")
    return 0


def cmd_robots(args) -> int:
    s, java, layout = context(args)
    robots = list_robots(s, java, layout)
    groups = {"ours": [], "course": [], "samples": []}
    for r in robots:
        key = "ours" if r["name"].startswith("rcai.") else "samples" if r["name"].startswith(SAMPLE_PACKAGES) else "course"
        groups[key].append(r["name"] + ("  (team)" if r["team"] else ""))
    for key, names in groups.items():
        log(f"{key} ({len(names)}):")
        for n in sorted(names):
            log(f"  {n}")
    return 0


def cmd_battle(args) -> int:
    s, java, layout = context(args)
    b = s.battle
    spec = BattleSpec(robots=args.robots, rounds=args.rounds or b.rounds, field=tuple(b.field), seed=args.seed,
                      gun_cooling=b.gun_cooling, inactivity=b.inactivity, sentry_border=b.sentry_border,
                      robot_output=20 if args.verbose else 0)
    with Runner(layout.home, java, layout.runner_jar, name="battle", log_file=LOGS_DIR / "runner-battle.log",
                max_heap=s.java.max_heap, verbose=args.verbose) as r:
        t0 = time.monotonic()
        res = r.run(spec, keep_telemetry=True)
        sec = time.monotonic() - t0
    if not res.ok:
        log(f"Battle failed: {res.error}")
        return 1
    log(f"{len(res.rounds)} rounds, {res.turns} turns in {sec:.1f} s ({len(res.rounds) / sec:.1f} rounds/s)")
    log(f"{'#':>2}  {'robot':32s} {'score':>6} {'1st':>4} {'surv':>5} {'bullet':>6} {'ram':>4}")
    for t in res.totals:
        log(f"{t.rank:>2}  {t.name:32s} {t.score:6d} {t.firsts:4d} {t.survival:5d} {t.bullet_damage:6d} {t.ram_damage:4d}")
    decisions = [parse_line(line) for _rnd, _turn, _idx, line in res.telemetry]
    decisions = [d for d in decisions if isinstance(d, Decision)]
    if decisions:
        log(f"Telemetry: {len(decisions)} decision lines, {decisions[0].obs.size} observation values each "
            f"(spec {decisions[0].spec})")
    for m in res.messages[:10]:
        log(f"  {m}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m robocode_ai", description="RobocodeAI command line")
    p.add_argument("--min-java", type=int, help="accept an older JDK than config java.min_version (testing)")
    sub = p.add_subparsers(dest="command", required=True)
    sp = sub.add_parser("setup", help="build, install Robocode for training, copy robots, make worker copies")
    sp.add_argument("--workers", type=int, help="number of worker copies (default: one per performance core)")
    sp.add_argument("--skip-build", action="store_true", help="do not run Gradle")
    sub.add_parser("robots", help="list the robots the training install can load")
    bp = sub.add_parser("battle", help="run one battle and print the results")
    bp.add_argument("robots", nargs="+", help="robot names, e.g. rcai.Probe sample.Walls hansolo.ObiWanCleanobi")
    bp.add_argument("--rounds", type=int)
    bp.add_argument("--seed", type=int, help="same seed, same battle (for robots that do not depend on timing)")
    bp.add_argument("--verbose", action="store_true", help="show Robocode's log and robot output")
    args = p.parse_args(argv)
    handler = {"setup": cmd_setup, "robots": cmd_robots, "battle": cmd_battle}
    try:
        return handler[args.command](args)
    except (JavaNotFound, RunnerError, FileNotFoundError, RuntimeError, ValueError) as e:
        log(f"error: {e}")
        return 2
    except KeyboardInterrupt:
        log("stopped")
        return 130


if __name__ == "__main__":
    sys.exit(main())
