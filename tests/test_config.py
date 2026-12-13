import pytest

from robocode_ai import config
from robocode_ai.paths import CONFIG_DIR, ROOT


def test_default_config_has_the_course_settings():
    s = config.load(CONFIG_DIR)
    assert s.battle.rounds == 6
    assert s.battle.field == (600, 600)
    assert s.battle.gun_cooling == 0.1
    assert s.robocode.version == "1.13.0"


def test_local_overrides_default(tmp_path):
    (tmp_path / "default.toml").write_text('[battle]\nrounds = 6\n[java]\nmin_version = 27\n')
    (tmp_path / "local.toml").write_text('[battle]\nrounds = 10\nfield = [800, 600]\n')
    s = config.load(tmp_path)
    assert s.battle.rounds == 10
    assert s.battle.field == (800, 600)
    assert s.java.min_version == 27


@pytest.mark.parametrize("text", ['[battle]\nround = 6\n', '[battles]\nrounds = 6\n'])
def test_typos_are_errors(tmp_path, text):
    (tmp_path / "default.toml").write_text(text)
    with pytest.raises(ValueError):
        config.load(tmp_path)


def test_paths(monkeypatch, tmp_path):
    assert config.resolve_path(".robocode") == ROOT / ".robocode"
    monkeypatch.setenv("HOME", str(tmp_path))
    assert config.resolve_path("~/robots") == tmp_path / "robots"
