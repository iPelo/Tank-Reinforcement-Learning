"""One battle runner: a Java process that hosts Robocode battles for us, one at a time (protocol v1)."""
from __future__ import annotations

import collections
import itertools
import json
import os
import queue
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable

from .java import Java, java_env, jvm_options
from .protocol import PROTOCOL, BattleResult, BattleSpec, ProtocolError, apply_finished, parse_event, round_result

_EOF = object()
# Robocode's routine console messages; anything else from SYSTEM is kept with the battle result.
_ROUTINE = re.compile(r"wins the round|has died|Bonus for killing|Ram bonus for killing|is the winner")


class RunnerError(RuntimeError):
    pass


class Runner:
    """Starts `java ... robocodeai.runner.Main --home <home>` and talks to it over stdin/stdout.

    Use as a context manager, or call start() and close(). Not thread-safe: one thread per runner.
    """

    def __init__(self, home: Path, java: Java, runner_jar: Path, *, name: str = "runner",
                 log_file: Path | None = None, max_heap: str = "512m", verbose: bool = False):
        # Absolute, because the Java process runs with the Robocode home as its working directory.
        self.home = Path(home).resolve()
        self.java = java
        self.runner_jar = Path(runner_jar).resolve()
        self.name = name
        self.log_file = log_file
        self.max_heap = max_heap
        self.verbose = verbose
        self.proc: subprocess.Popen | None = None
        self.ready: dict[str, Any] | None = None
        self._events: queue.Queue = queue.Queue()
        self._stderr_tail: collections.deque[str] = collections.deque(maxlen=40)
        self._ids = itertools.count(1)
        self._log = None

    # ---- process ---------------------------------------------------------------------------------

    def command_line(self) -> list[str]:
        classpath = os.pathsep.join([str(self.home / "libs" / "*"), str(self.runner_jar)])
        cmd = [str(self.java.exe), *jvm_options(self.java, self.max_heap), "-cp", classpath,
               "robocodeai.runner.Main", "--home", str(self.home)]
        if self.verbose:
            cmd.append("--verbose")
        return cmd

    def start(self, timeout: float = 180.0) -> dict[str, Any]:
        if not self.runner_jar.is_file():
            raise RunnerError(f"{self.runner_jar} is missing: run `python -m robocode_ai setup` first")
        if not (self.home / "libs").is_dir():
            raise RunnerError(f"no Robocode install in {self.home}: run `python -m robocode_ai setup` first")
        if self.log_file:
            Path(self.log_file).parent.mkdir(parents=True, exist_ok=True)
            self._log = open(self.log_file, "ab")
        self.proc = subprocess.Popen(self.command_line(), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE, cwd=self.home, env=java_env())
        threading.Thread(target=self._read_stdout, name=f"{self.name}-out", daemon=True).start()
        threading.Thread(target=self._read_stderr, name=f"{self.name}-err", daemon=True).start()
        ev = self._next(timeout)
        if ev is None or ev.get("type") != "ready":
            self.kill()
            raise RunnerError(f"{self.name} did not start ({ev}):\n{self.stderr_tail()}")
        if ev.get("protocol") != PROTOCOL:
            self.kill()
            raise RunnerError(f"{self.name} speaks protocol {ev.get('protocol')}, expected {PROTOCOL}: rebuild it")
        self.ready = ev
        return ev

    @property
    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def close(self, timeout: float = 15.0) -> None:
        if self.proc is None:
            return
        if self.alive:
            try:
                self.send({"cmd": "quit"})
                self.proc.wait(timeout)
            except (RunnerError, subprocess.TimeoutExpired):
                self.kill()
        self._cleanup()

    def kill(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.kill()
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                pass
        self._cleanup()

    def _cleanup(self) -> None:
        if self._log is not None:
            try:
                self._log.close()
            except OSError:
                pass
            self._log = None

    def __enter__(self) -> "Runner":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def stderr_tail(self) -> str:
        return "\n".join(self._stderr_tail)

    def _read_stdout(self) -> None:
        assert self.proc and self.proc.stdout
        for raw in self.proc.stdout:
            try:
                ev = parse_event(raw)
            except ProtocolError as e:
                ev = {"type": "protocol_error", "text": str(e)}
            self._events.put(ev)
        self._events.put(_EOF)

    def _read_stderr(self) -> None:
        assert self.proc and self.proc.stderr
        for raw in self.proc.stderr:
            line = raw.decode("utf-8", "replace").rstrip()
            if not line.startswith("Picked up "):  # JVM notes about JAVA_TOOL_OPTIONS
                self._stderr_tail.append(line)
            log = self._log
            if log is not None:
                try:
                    log.write(raw)
                    log.flush()
                except (OSError, ValueError):
                    pass

    def _next(self, timeout: float) -> dict[str, Any] | None:
        """The next event, or None when the process has ended. Raises TimeoutError."""
        try:
            ev = self._events.get(timeout=timeout)
        except queue.Empty:
            raise TimeoutError(f"{self.name}: nothing from the runner for {timeout:.0f} s") from None
        return None if ev is _EOF else ev

    def send(self, cmd: dict[str, Any]) -> None:
        if not self.alive:
            raise RunnerError(f"{self.name} is not running:\n{self.stderr_tail()}")
        data = (json.dumps(cmd, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        try:
            assert self.proc and self.proc.stdin
            self.proc.stdin.write(data)
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError) as e:
            raise RunnerError(f"{self.name} stopped reading commands: {e}\n{self.stderr_tail()}") from e

    # ---- commands --------------------------------------------------------------------------------

    def list_robots(self, timeout: float = 180.0) -> list[dict[str, Any]]:
        """Every robot Robocode found in the robots folder: name (as Robocode shows it), class, version, ..."""
        self.send({"cmd": "list"})
        while True:
            ev = self._next(timeout)
            if ev is None:
                raise RunnerError(f"{self.name} exited:\n{self.stderr_tail()}")
            if ev["type"] == "robots":
                return ev["robots"]
            if ev["type"] in ("error", "protocol_error"):
                raise RunnerError(ev.get("text", str(ev)))

    def run(self, spec: BattleSpec, *, on_event: Callable[[dict[str, Any]], None] | None = None,
            keep_telemetry: bool = False, idle_timeout: float = 180.0) -> BattleResult:
        """Runs one battle and returns its result. A battle that sends nothing for idle_timeout seconds is
        aborted; if the runner does not react to that either, it is killed and RunnerError is raised."""
        if not spec.id:
            spec.id = f"{self.name}-{next(self._ids)}"
        result = BattleResult(id=spec.id, spec=spec)
        self.send(spec.command())
        aborted_at: float | None = None
        while True:
            try:
                ev = self._next(idle_timeout if aborted_at is None else 30.0)
            except TimeoutError:
                if aborted_at is None:
                    self.send({"cmd": "abort"})
                    aborted_at = time.monotonic()
                    continue
                self.kill()
                raise RunnerError(f"battle {spec.id} hung and did not stop when asked") from None
            if ev is None:
                raise RunnerError(f"{self.name} exited during battle {spec.id}:\n{self.stderr_tail()}")
            if on_event is not None:
                on_event(ev)
            kind = ev["type"]
            if kind == "turn":
                if keep_telemetry and "tel" in ev:
                    rnd, turn = ev["round"], ev["turn"]
                    result.telemetry.extend((rnd, turn, idx, line) for idx, line in ev["tel"])
            elif kind == "round_ended":
                result.rounds.append(round_result(ev))
            elif kind == "battle_started":
                result.robots = ev["robots"]
            elif kind == "battle_error":
                result.messages.append(ev["text"])
            elif kind == "system":
                if not _ROUTINE.search(ev["text"]) and len(result.messages) < 200:
                    result.messages.append(ev["text"])
                    result.console.append((ev["round"], ev["turn"], ev["robot"], ev["text"]))
            elif kind == "robot_output":
                result.console.append((ev["round"], ev["turn"], ev["robot"], ev["text"]))
            elif kind == "battle_finished" and ev.get("id") == spec.id:
                apply_finished(result, ev)
                if aborted_at is not None and result.error is None:
                    result.error = f"aborted after {idle_timeout:.0f} s without any event"
                return result
            elif kind in ("error", "protocol_error", "fatal"):
                raise RunnerError(f"{self.name}: {ev.get('text')}")
