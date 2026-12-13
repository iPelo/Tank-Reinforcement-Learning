from pathlib import Path

import pytest

from robocode_ai.sim.java import Java, java_env, jvm_options, parse_version


@pytest.mark.parametrize("text, expected", [
    ('openjdk version "27.0.1" 2026-10-20\nOpenJDK Runtime Environment Homebrew', ("27.0.1", 27)),
    ('openjdk version "21.0.9" 2025-10-21 LTS', ("21.0.9", 21)),
    ('java version "1.8.0_392"', ("1.8.0_392", 8)),
    ('openjdk version "25-ea" 2025-09-16', ("25-ea", 25)),
])
def test_parse_version(text, expected):
    assert parse_version(text) == expected


def test_parse_version_rejects_other_output():
    with pytest.raises(ValueError):
        parse_version("command not found")


def _java(major):
    return Java(home=Path("/jdk"), exe=Path("/jdk/bin/java"), version=str(major), major=major)


@pytest.mark.parametrize("major, allow", [(11, False), (17, True), (21, True), (23, True), (24, False), (27, False)])
def test_security_manager_option_only_for_java_12_to_23(major, allow):
    opts = jvm_options(_java(major))
    assert ("-Djava.security.manager=allow" in opts) == allow
    assert "-Djava.awt.headless=true" in opts
    assert "-Dfile.encoding=UTF-8" in opts


def test_java_env_drops_an_inherited_security_manager_option(monkeypatch):
    monkeypatch.setenv("_JAVA_OPTIONS", "-Djava.security.manager=allow")
    assert "_JAVA_OPTIONS" not in java_env()
    monkeypatch.setenv("_JAVA_OPTIONS", "-Xss2m")
    assert java_env()["_JAVA_OPTIONS"] == "-Xss2m"
