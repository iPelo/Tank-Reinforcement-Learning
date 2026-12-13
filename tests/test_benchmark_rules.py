"""The telemetry rule from Robocode's turn order: in each turn Robocode first moves everything and removes the dead,
then wakes the robots, which decide with getTime() equal to that turn. A decision at time t acts in turn t + 1."""
import numpy as np

from robocode_ai.benchmark import decided_turn, telemetry_report
from robocode_ai.sim.protocol import BattleResult, BattleSpec, RobotRound, RoundResult
from robocode_ai.telemetry.schema import Decision, format_decision


def _robot(index, death_turn, skipped=0):
    return RobotRound(index=index, name=f"r.R{index}", place=0, death_turn=death_turn, energy=0, score=0, survival=0,
                      last_survivor_bonus=0, bullet_damage=0, bullet_kill_bonus=0, ram_damage=0, ram_kill_bonus=0,
                      skipped_turns=skipped, telemetry_lines=0)


def test_decided_turn():
    # the probe died first
    assert decided_turn(RoundResult(0, 500, 1, [_robot(0, 100), _robot(1, None), _robot(2, 300)]), _robot(0, 100)) == 100
    # the probe won: the round was decided when the last other robot died
    rr = RoundResult(0, 1045, 1, [_robot(0, None), _robot(1, 895), _robot(2, 400)])
    assert decided_turn(rr, rr.robots[0]) == 895
    # the probe died after the round was decided (hit by a bullet still in the air)
    rr = RoundResult(0, 1045, 1, [_robot(0, 906), _robot(1, 895)])
    assert decided_turn(rr, rr.robots[0]) == 895


def _battle(times, death_turn, skipped=0, others_death=None):
    spec = BattleSpec(robots=["rcai.Probe", "sample.Walls"])
    res = BattleResult(id="b", spec=spec, robots=["rcai.Probe*", "sample.Walls"])
    obs = np.zeros(32, np.float32)
    for seq, t in enumerate(times):
        line = format_decision(Decision(round=0, time=t, seq=seq, skipped=0, spec="probe-v1", obs=obs, actions=(0,),
                                        logp=None, value=None))
        res.telemetry.append((0, t, 0, line))
    res.rounds = [RoundResult(0, 2000, 1.0, [_robot(0, death_turn, skipped), _robot(1, others_death)])]
    return res


def test_a_decision_for_every_turn_before_death_passes():
    # died in turn 10: decisions at 0..9 count, the one at 10 is printed while handling the death
    rep = telemetry_report([_battle(range(11), death_turn=10)])
    assert rep["passed"] and rep["rounds_with_a_decision_every_turn"] == 1
    # Robocode sometimes wakes a dead robot one turn late: no decision at 10, a useless one at 11
    rep = telemetry_report([_battle([*range(10), 11], death_turn=10)])
    assert rep["passed"] and rep["rounds_with_a_decision_every_turn"] == 1


def test_gaps_pass_only_when_robocode_reported_skipped_turns():
    times = [t for t in range(11) if t != 4]
    assert telemetry_report([_battle(times, death_turn=10, skipped=1)])["rounds_with_gaps_only_at_skipped_turns"] == 1
    rep = telemetry_report([_battle(times, death_turn=10, skipped=0)])
    assert not rep["passed"] and rep["rounds_with_unexplained_gaps"] == 1


def test_a_winner_needs_decisions_until_the_round_was_decided():
    # won when the other robot died in turn 50; halted 120 turns later, so no decisions after 170
    rep = telemetry_report([_battle(range(171), death_turn=None, others_death=50)])
    assert rep["passed"]
    rep = telemetry_report([_battle(range(40), death_turn=None, others_death=50)])
    assert not rep["passed"]


def test_unparseable_lines_fail():
    res = _battle(range(11), death_turn=10)
    res.telemetry.append((0, 5, 0, "RCAI1|D|broken"))
    rep = telemetry_report([res])
    assert not rep["passed"] and rep["unparseable_lines"] == 1


def test_late_turns_for_a_robot_that_decides_every_k_turns():
    from robocode_ai.benchmark import late_turns
    assert late_turns([0, 4, 8, 12], 16, 4) == (0, 0)
    assert late_turns([0, 4, 8, 12], 14, 4) == (0, 0)       # decided in turn 14: no decision due at 16
    assert late_turns([0, 4, 9, 13], 16, 4) == (1, 0)       # one skipped turn delayed the third
    assert late_turns([0, 4, 12], 16, 4) == (4, 0)          # one decision missing
    assert late_turns([0, 4, 8], 16, 4) == (4, 0)           # the last one (12) missing
    assert late_turns([0, 2, 6], 8, 4) == (0, 1)            # too early
    assert late_turns([], 10, 4) == (10, 0)
    assert late_turns(list(range(10)), 10, 1) == (0, 0)     # every turn, as the probe


def _aibot_battle(times, death_turn, skipped=0, interval=4):
    from robocode_ai.telemetry.schema import format_decision
    spec = BattleSpec(robots=["rcai.AIBot", "sample.Walls"])
    res = BattleResult(id="b", spec=spec, robots=["rcai.AIBot*", "sample.Walls"])
    res.telemetry.append((0, 0, 0, f"RCAI1|I|0|0|robot=AIBot;spec=aibot-v1;obs=59;interval={interval}"))
    obs = np.zeros(59, np.float32)
    for seq, t in enumerate(times):
        line = format_decision(Decision(round=0, time=t, seq=seq, skipped=0, spec="aibot-v1", obs=obs,
                                        actions=(0, 1, 0, 2, 2), logp=None, value=None))
        res.telemetry.append((0, t, 0, line))
    res.telemetry.append((0, death_turn, 0, f"RCAI1|S|0|{death_turn}|event=death;decisions={len(times)};"
                                             f"turns={death_turn};skipped={skipped};max_us=900;mean_us=12.5;p99_us=150"))
    res.rounds = [RoundResult(0, 2000, 1.0, [_robot(0, death_turn, skipped), _robot(1, None)])]
    return res


def test_telemetry_report_follows_the_decision_interval_from_the_info_line():
    rep = telemetry_report([_aibot_battle(range(0, 41, 4), death_turn=40)], robot="rcai.AIBot")
    assert rep["passed"] and rep["rounds_with_a_decision_every_turn"] == 1 and rep["decision_interval"] == [4]
    assert rep["turn_us_mean"] == 12.5 and rep["turn_us_max"] == 900 and rep["turn_us_p99"] == 150
    assert rep["decision_us_mean"] is None
    late = [0, 4, 9, 13, 17, 21, 25, 29, 33, 37]
    assert telemetry_report([_aibot_battle(late, 40, skipped=1)], "rcai.AIBot")["rounds_with_gaps_only_at_skipped_turns"] == 1
    assert not telemetry_report([_aibot_battle(late, 40, skipped=0)], "rcai.AIBot")["passed"]
    # read as every turn, the same lines fail
    assert not telemetry_report([_aibot_battle(range(0, 41, 4), 40, interval=1)], "rcai.AIBot")["passed"]


def test_robot_console_ignores_robocodes_round_header():
    from robocode_ai.benchmark import robot_console
    res = _aibot_battle([0], death_turn=1)
    res.console = [(0, 0, 0, "========================="), (0, 0, 0, "Round 1 of 6"), (0, 0, 1, "hello from Walls"),
                   (0, 5, 0, "java.lang.NullPointerException")]
    assert robot_console([res], "rcai.AIBot") == ["b round 0 turn 5: java.lang.NullPointerException"]
