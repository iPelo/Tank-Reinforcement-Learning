import numpy as np
import pytest

from robocode_ai.telemetry.schema import (SPECS, Decision, Note, TelemetryError, check_sequence, decode_floats,
                                          encode_floats, format_decision, parse_line)


def _decision(seq, time=None, **kw):
    values = dict(round=2, time=seq if time is None else time, seq=seq, skipped=0, spec="probe-v1",
                  obs=np.arange(32, dtype=np.float32) / 7, actions=(1, 0, 3), logp=-1.25, value=0.5,
                  info={"target": "sample.Walls"})
    values.update(kw)
    return Decision(**values)


def test_floats_round_trip_exactly():
    x = np.array([0.1, -3.5e-8, 1e30, np.float32(1) / 3], dtype=np.float32)
    assert np.array_equal(decode_floats(encode_floats(x)), x)


def test_decision_line_round_trip():
    d = _decision(5)
    back = parse_line(format_decision(d))
    assert isinstance(back, Decision)
    assert (back.round, back.time, back.seq, back.spec, back.actions) == (2, 5, 5, "probe-v1", (1, 0, 3))
    assert np.array_equal(back.obs, d.obs)
    assert back.logp == -1.25 and back.value == 0.5
    assert back.info == {"target": "sample.Walls"}
    assert len(back.obs) == len(SPECS["probe-v1"])


def test_empty_fields_are_dashes():
    line = "RCAI1|D|0|3|3|0|probe-v1|" + encode_floats([1.0]) + "|-|-|-|"
    d = parse_line(line)
    assert d.actions == () and d.logp is None and d.value is None and d.info == {}


def test_info_and_summary_lines():
    note = parse_line("RCAI1|S|1|877|event=death;decisions=877;skipped=0\n")
    assert isinstance(note, Note)
    assert note.kind == "S" and note.time == 877 and note.info["event"] == "death"
    assert parse_line("RCAI1|I|0|1|robot=Probe;spec=probe-v1").info["spec"] == "probe-v1"


@pytest.mark.parametrize("line", [
    "hello",                                        # not telemetry
    "RCAI2|D|0|0|0|0|x|AAAAAA==|-|-|-|",            # other version
    "RCAI1|D|0|0|0|0|x|AAAAAA==|-|-|-",             # a field missing
    "RCAI1|D|0|zero|0|0|x|AAAAAA==|-|-|-|",          # not a number
    "RCAI1|D|0|0|0|0|x|not base64!|-|-|-|",          # bad observation
    "RCAI1|D|0|0|0|0|x|AAA=|-|-|-|",                 # not whole float32 values
    "RCAI1|X|0|0|",                                 # unknown kind
])
def test_bad_lines_raise(line):
    with pytest.raises(TelemetryError):
        parse_line(line)


def test_check_sequence():
    good = [_decision(i) for i in range(4)]
    assert check_sequence(good) == []
    assert check_sequence([]) == []
    gap = [_decision(0), _decision(1), _decision(3)]
    assert any("seq 1 -> 3" in p for p in check_sequence(gap))
    late_start = [_decision(1), _decision(2)]
    assert any("first seq is 1" in p for p in check_sequence(late_start))
    same_time = [_decision(0, time=4), _decision(1, time=4)]
    assert any("time 4 -> 4" in p for p in check_sequence(same_time))


def test_aibot_spec_is_loaded_from_the_shared_json():
    from robocode_ai.telemetry.schema import ACTIONS, FEATURE_SPECS
    names = SPECS["aibot-v1"]
    assert len(names) == 59 and len(set(names)) == 59
    assert names[:2] == ("x", "y") and names[-1] == "wave_eta"
    assert [n for n in names if n.startswith("enemy0_")][0] == "enemy0_present"
    assert [len(options) for _head, options in ACTIONS["aibot-v1"]] == [6, 3, 4, 4, 6]
    assert FEATURE_SPECS["aibot-v1"]["decision_interval"] == 4
    assert all(f["meaning"] for f in FEATURE_SPECS["aibot-v1"]["features"])
