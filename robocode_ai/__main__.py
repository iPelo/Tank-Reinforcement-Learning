"""Command line: python -m robocode_ai <command>

  setup      build the Java parts, install Robocode for training, copy the robots, make worker copies
  robots     list the robots the training install can load
  battle     run one battle and print the results
  benchmark  benchmarks: checks, baseline, speed or all (Milestone 1), skeleton (Milestone 2);
             results in data/benchmarks/
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

from . import benchmark, config
from .paths import DATA_DIR, LOGS_DIR
from .sim.install import (Layout, build_java, default_workers, import_opponents, install_own_robots,
                          install_robocode, make_worker_homes)
from .sim.java import JavaNotFound, find_java
from .sim.pool import RunnerPool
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


def machine_info(ready: dict) -> dict:
    info = {"platform": platform.platform(), "machine": platform.machine(), "cpus": os.cpu_count(),
            "python": platform.python_version(), "java": ready.get("java"), "java_home": ready.get("java_home"),
            "robocode": ready.get("robocode"), "cpu_constant_ns": ready.get("cpu_constant_ns")}
    if platform.system() == "Darwin":
        for key, name in (("machdep.cpu.brand_string", "cpu"), ("hw.perflevel0.physicalcpu", "performance_cores"),
                          ("hw.perflevel1.physicalcpu", "efficiency_cores"), ("hw.memsize", "memory_bytes")):
            try:
                info[name] = subprocess.run(["sysctl", "-n", key], capture_output=True, text=True).stdout.strip()
            except OSError:
                pass
    return info


def worker_counts(max_workers: int) -> list[int]:
    counts = [c for c in (1, 2, 4, 6, 8, 10, 12, 14, 16, 20, 24) if c <= max_workers]
    return counts if counts and counts[-1] == max_workers else counts + [max_workers]


def cmd_benchmark(args) -> int:
    s, java, layout = context(args)
    robots = list_robots(s, java, layout)
    course = course_robots(robots)
    me = next((r for r in course if r.rstrip("*") == args.me.rstrip("*")), None)
    if me is None:
        log(f"{args.me} is not in the training install; course robots: {', '.join(course) or 'none'}")
        return 1
    if args.suite == "skeleton" and not any(r["name"].rstrip("*") == args.robot.rstrip("*") for r in robots):
        log(f"{args.robot} is not in the training install: run `python -m robocode_ai setup`")
        return 1
    n = args.workers or s.workers.count or default_workers()
    max_workers = args.max_workers or os.cpu_count() or n
    need = max(n, max_workers if args.suite in ("speed", "all") else n)
    if len(layout.worker_homes()) < need:
        log(f"Making {need} worker copies...")
        make_worker_homes(layout, need)
    homes = layout.worker_homes()
    out = args.out or DATA_DIR / "benchmarks" / time.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    log(f"Results go to {out}")

    def make_pool(w: int) -> RunnerPool:
        return RunnerPool(homes[:w], java, layout.runner_jar, log_dir=LOGS_DIR, max_heap=s.java.max_heap)

    with make_pool(1) as probe_pool:
        env = machine_info(probe_pool.runners[0].ready)
    env.update({"workers": n, "course_robots": course, "me": me})
    benchmark.write_report(out, "environment", env)
    summary: dict = {"environment": env}
    if args.suite in ("checks", "all"):
        with make_pool(n) as pool:
            res, _battles = benchmark.checks(pool, course, s.battle, min_rounds=args.min_rounds, log=log)
        benchmark.write_report(out, "checks", res)
        summary["checks"] = res
        log(json.dumps({k: v.get("passed") for k, v in res.items()}))
    if args.suite in ("baseline", "all"):
        with make_pool(n) as pool:
            res, battles = benchmark.baseline(pool, me, course, s.battle, melee_battles=args.melee_battles,
                                              duel_battles=args.duel_battles, log=log)
        benchmark.write_report(out, "baseline", res, battles)
        summary["baseline"] = res
    if args.suite == "skeleton":
        with make_pool(n) as pool:
            res, battles = benchmark.skeleton(pool, args.robot.rstrip("*"), me, course, s.battle,
                                              melee_battles=args.melee_battles, duel_battles=args.duel_battles,
                                              sample_battles=args.sample_battles, check_workers=args.check_workers,
                                              log=log)
        benchmark.write_report(out, "skeleton", res, battles)
        summary["skeleton"] = res
        c = res["check"]
        log(f"Check {'passed' if c['passed'] else 'FAILED'}: {c['failed_battles']} failed battles, "
            f"{c['skipped_turns']} skipped turns, {c['console_lines']} console lines, telemetry "
            f"{'passed' if c['telemetry']['passed'] else 'FAILED'}")
    if args.suite in ("speed", "all"):
        rows = benchmark.speed(make_pool, worker_counts(max_workers), course, s.battle, log=log)
        benchmark.write_report(out, "speed", rows)
        summary["speed"] = rows
    (out / "summary.md").write_text(benchmark.markdown(summary))
    log(f"Summary: {out / 'summary.md'}")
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
    mp = sub.add_parser("benchmark", help="benchmarks (results in data/benchmarks/)")
    mp.add_argument("suite", choices=["baseline", "speed", "checks", "all", "skeleton"],
                    help="all = checks, baseline and speed (Milestone 1); skeleton = Milestone 2")
    mp.add_argument("--workers", type=int, help="parallel workers (default: one per performance core)")
    mp.add_argument("--max-workers", type=int, help="largest worker count in the speed test (default: all cores)")
    mp.add_argument("--me", default="hansolo.ObiWanCleanobi",
                    help="the robot the baseline is about (in skeleton: the robot to compare with)")
    mp.add_argument("--robot", default=benchmark.AIBOT, help="skeleton: our robot to check and compare")
    mp.add_argument("--sample-battles", type=int, default=10,
                    help="skeleton: 1v1 battles against each sample robot, and melees with all of them")
    mp.add_argument("--check-workers", type=int,
                    help="skeleton: workers for the check (default: half of --workers, so no turn is skipped)")
    mp.add_argument("--melee-battles", type=int, default=30)
    mp.add_argument("--duel-battles", type=int, default=10, help="1v1 battles against each opponent")
    mp.add_argument("--min-rounds", type=int, default=1000, help="rounds in the unattended check")
    mp.add_argument("--out", type=Path)
    args = p.parse_args(argv)
    handler = {"setup": cmd_setup, "robots": cmd_robots, "battle": cmd_battle, "benchmark": cmd_benchmark}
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
