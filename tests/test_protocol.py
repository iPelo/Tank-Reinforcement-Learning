import base64
import json

import pytest

from robocode_ai.sim.protocol import (BattleResult, BattleSpec, ProtocolError, apply_finished, parse_event,
                                      round_result)


def test_battle_command_has_the_course_settings_by_default():
    cmd = BattleSpec(robots=["rcai.Probe", "sample.Walls"]).command()
    assert cmd["cmd"] == "battle"
    assert cmd["rounds"] == 6
    assert cmd["field"] == [600, 600]
    assert cmd["gun_cooling"] == 0.1
    assert cmd["inactivity"] == 450
    assert cmd["sentry_border"] == 100
    assert cmd["telemetry_prefix"] == "RCAI"
    assert cmd["fresh_data"] is False
    assert "files" not in cmd


def test_tag_stays_in_python_and_files_go_as_base64():
    spec = BattleSpec(robots=["a.A", "b.B"], seed=7, tag="mine", files={"rcai/Probe.data/w.bin": b"\x00\x01hi"})
    cmd = json.loads(spec.to_json())
    assert "tag" not in cmd
    assert cmd["seed"] == 7
    assert cmd["files"] == [{"path": "rcai/Probe.data/w.bin", "base64": base64.b64encode(b"\x00\x01hi").decode()}]


def test_to_json_is_one_line():
    line = BattleSpec(robots=["Siggi.Glühwein", "sample.Walls"]).to_json()
    assert "\n" not in line
    assert "Glühwein" in line  # sent as UTF-8, not escaped


@pytest.mark.parametrize("line", ["not json", "[1, 2]", '{"no_type": 1}'])
def test_bad_runner_lines_raise(line):
    with pytest.raises(ProtocolError):
        parse_event(line)


def test_events_parse_from_bytes():
    assert parse_event(b'{"type":"pong"}\n') == {"type": "pong"}


def _robot(index, name, place, death_turn):
    return {"index": index, "name": name, "place": place, "death_turn": death_turn, "energy": 0.0, "score": 10.0,
            "survival": 50.0, "last_survivor_bonus": 0.0, "bullet_damage": 1.0, "bullet_kill_bonus": 0.0,
            "ram_damage": 0.0, "ram_kill_bonus": 0.0, "skipped_turns": 0, "telemetry_lines": 3}


def test_round_and_battle_results():
    rr = round_result({"type": "round_ended", "round": 0, "turns": 900, "ms": 120.5,
                       "robots": [_robot(0, "rcai.Probe*", 1, None), _robot(1, "sample.Walls", 2, 750)]})
    assert rr.turns == 900
    assert rr.by_name("sample.Walls").death_turn == 750
    assert rr.robots[0].death_turn is None

    res = BattleResult(id="b1", spec=BattleSpec(robots=["rcai.Probe", "sample.Walls"]))
    total = {"rank": 1, "name": "rcai.Probe*", "score": 120, "survival": 50, "last_survivor_bonus": 10,
             "bullet_damage": 50, "bullet_kill_bonus": 10, "ram_damage": 0, "ram_kill_bonus": 0, "firsts": 1,
             "seconds": 0, "thirds": 0}
    apply_finished(res, {"type": "battle_finished", "id": "b1", "aborted": False, "turns": 900, "ms": 200.0,
                         "rounds_per_s": 5.0, "digest": "abc", "results": [total]})
    assert res.ok
    assert res.totals[0].name == "rcai.Probe*"
    assert "telemetry" not in res.to_dict()


def test_a_failed_battle_is_not_ok():
    res = BattleResult(id="b2", spec=BattleSpec(robots=["x.Missing", "sample.Walls"]))
    apply_finished(res, {"type": "battle_finished", "id": "b2", "aborted": True, "rounds": 0, "turns": 0,
                         "error": "no robot x.Missing", "results": []})
    assert not res.ok
    assert res.error == "no robot x.Missing"
