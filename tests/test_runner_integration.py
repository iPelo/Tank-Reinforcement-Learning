"""Real battles through the runner. Skipped until `python -m robocode_ai setup` has made a Robocode install."""
import pytest

from robocode_ai import config
from robocode_ai.benchmark import telemetry_report
from robocode_ai.sim import install
from robocode_ai.sim.java import JavaNotFound, find_java
from robocode_ai.sim.protocol import PROTOCOL, BattleSpec
from robocode_ai.sim.runner import Runner

ROBOTS = ["rcai.Probe", "sample.Walls", "sample.SpinBot", "sample.Crazy"]


@pytest.fixture(scope="module")
def runner():
    s = config.load()
    layout = install.Layout.from_settings(s)
    if not (layout.home / "libs").is_dir() or not layout.runner_jar.is_file():
        pytest.skip("no Robocode install yet: run `python -m robocode_ai setup`")
    try:
        java = find_java(s.java.min_version, s.java.home)
    except JavaNotFound as e:
        pytest.skip(str(e))
    with Runner(layout.home, java, layout.runner_jar, name="test") as r:
        yield r


def test_runner_starts_and_lists_robots(runner):
    assert runner.ready["protocol"] == PROTOCOL
    assert runner.ready["robocode"] == "1.13.0"
    names = {r["name"].rstrip("*") for r in runner.list_robots()}
    assert {"rcai.Probe", "sample.Walls"} <= names


def test_battle_with_telemetry_and_same_seed_twice(runner):
    first = runner.run(BattleSpec(robots=ROBOTS, rounds=2, seed=42), keep_telemetry=True)
    assert first.ok, first.error
    assert len(first.rounds) == 2
    assert sorted(t.rank for t in first.totals) == [1, 2, 3, 4]
    report = telemetry_report([first])
    assert report["passed"], report
    again = runner.run(BattleSpec(robots=ROBOTS, rounds=2, seed=42))
    assert again.digest == first.digest


def test_unknown_robot_fails_the_battle_but_not_the_runner(runner):
    bad = runner.run(BattleSpec(robots=["nobody.Here", "sample.Walls"], rounds=1))
    assert not bad.ok and "nobody.Here" in bad.error
    assert runner.run(BattleSpec(robots=["sample.Walls", "sample.SpinBot"], rounds=1, seed=1)).ok


def test_aibot_plays_with_telemetry_every_four_turns(runner):
    from robocode_ai.benchmark import robot_console
    from robocode_ai.telemetry.schema import SPECS, Decision, parse_line
    robots = ["rcai.AIBot", "sample.Walls", "sample.SpinBot", "sample.Crazy"]
    res = runner.run(BattleSpec(robots=robots, rounds=2, seed=7, robot_output=100), keep_telemetry=True)
    assert res.ok, res.error
    report = telemetry_report([res], robot="rcai.AIBot")
    assert report["passed"] and report["decision_interval"] == [4], report
    assert report["turn_us_mean"] is not None
    decisions = [d for d in (parse_line(line) for *_x, line in res.telemetry) if isinstance(d, Decision)]
    assert decisions and all(len(d.obs) == len(SPECS["aibot-v1"]) and len(d.actions) == 5 for d in decisions)
    assert robot_console([res], "rcai.AIBot") == []
