"""Start the Tank Royale server and opponent bots as background processes (stopped on exit)."""
from __future__ import annotations

import atexit
import os
import signal
import socket
import subprocess
import sys
import time

from ..config import DEFAULT_PORT, LOGS_DIR, SAMPLE_BOTS_DIR
from .tools import SERVER_JAR

_procs: list[subprocess.Popen] = []


def stop_all() -> None:
    for p in _procs:
        if p.poll() is None:
            p.terminate()
    for p in _procs:
        try:
            p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            p.kill()


atexit.register(stop_all)
signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))


def _port_open(port: int) -> bool:
    try:
        socket.create_connection(("localhost", port), timeout=1).close()
        return True
    except OSError:
        return False


def start_server(port: int = DEFAULT_PORT) -> None:
    if _port_open(port):
        print(f"server already running on port {port}")
        return
    if not SERVER_JAR.exists():
        sys.exit("Tank Royale not installed. Run: python -m tankrl setup")
    print("starting Tank Royale server...")
    log = open(LOGS_DIR / "server.log", "w")
    _procs.append(subprocess.Popen(["java", "-jar", str(SERVER_JAR), "-p", str(port), "-t", "-1"],
                                   stdout=log, stderr=subprocess.STDOUT))
    for _ in range(120):
        if _port_open(port):
            return
        time.sleep(0.5)
    sys.exit("server did not start. Is Java 11+ installed? (java -version)")


def start_sample_bot(name: str, port: int = DEFAULT_PORT) -> None:
    bot_dir = SAMPLE_BOTS_DIR / name
    if not bot_dir.exists():
        sys.exit(f"unknown sample bot {name!r} (looked in {SAMPLE_BOTS_DIR})")
    env = dict(os.environ, SERVER_URL=f"ws://localhost:{port}")
    log = open(LOGS_DIR / f"{name}.log", "w")
    _procs.append(subprocess.Popen([sys.executable, f"{name}.py"], cwd=bot_dir, env=env,
                                   stdout=log, stderr=subprocess.STDOUT))


def start_arena(opponents, port: int = DEFAULT_PORT) -> None:
    LOGS_DIR.mkdir(exist_ok=True)
    start_server(port)
    for name in opponents:
        start_sample_bot(name, port)
