"""Several battle runners in parallel, one Robocode copy each."""
from __future__ import annotations

import queue
import threading
from pathlib import Path
from typing import Any, Callable, Iterable

from .java import Java
from .protocol import BattleResult, BattleSpec
from .runner import Runner, RunnerError


class RunnerPool:
    """Runs battles on len(homes) runners at once. A runner that crashes or hangs is replaced and its battle
    is tried again (`retries` times) before it is reported as failed."""

    def __init__(self, homes: list[Path], java: Java, runner_jar: Path, *, log_dir: Path | None = None,
                 max_heap: str = "512m", verbose: bool = False):
        self.homes = [Path(h) for h in homes]
        self.java = java
        self.runner_jar = Path(runner_jar)
        self.log_dir = log_dir
        self.max_heap = max_heap
        self.verbose = verbose
        self.runners: list[Runner | None] = [None] * len(self.homes)
        self.restarts = 0
        self.lock = threading.Lock()

    def __len__(self) -> int:
        return len(self.homes)

    def _new_runner(self, i: int) -> Runner:
        log = self.log_dir / f"runner-w{i}.log" if self.log_dir else None
        r = Runner(self.homes[i], self.java, self.runner_jar, name=f"w{i}", log_file=log,
                   max_heap=self.max_heap, verbose=self.verbose)
        r.start()
        return r

    def _runner(self, i: int) -> Runner:
        r = self.runners[i]
        if r is None or not r.alive:
            if r is not None:
                r.kill()
            r = self.runners[i] = self._new_runner(i)
        return r

    def start(self) -> list[dict[str, Any]]:
        """Starts every runner (in parallel) and returns their ready events."""
        errors: list[str] = []

        def boot(i: int) -> None:
            try:
                self._runner(i)
            except RunnerError as e:
                errors.append(str(e))

        threads = [threading.Thread(target=boot, args=(i,)) for i in range(len(self.homes))]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        if errors:
            self.close()
            raise RunnerError("runners did not start:\n" + "\n".join(errors))
        return [r.ready for r in self.runners if r is not None and r.ready is not None]

    def run_all(self, specs: Iterable[BattleSpec], *,
                on_result: Callable[[BattleResult], None] | None = None,
                on_event: Callable[[int, dict[str, Any]], None] | None = None,
                keep_telemetry: bool = False, retries: int = 1,
                idle_timeout: float = 180.0, workers: int | None = None) -> list[BattleResult]:
        """Runs the battles on the runners (all of them, or the first `workers`) and returns the results in the
        order of `specs`. on_result is called (under a lock) as each battle finishes; on_event gets (worker, event)."""
        specs = list(specs)
        todo: queue.Queue = queue.Queue()
        for k, spec in enumerate(specs):
            todo.put((k, spec))
        results: list[BattleResult | None] = [None] * len(specs)

        def work(i: int) -> None:
            listener = (lambda ev: on_event(i, ev)) if on_event else None
            while True:
                try:
                    k, spec = todo.get_nowait()
                except queue.Empty:
                    return
                attempt = 0
                while True:
                    try:
                        res = self._runner(i).run(spec, on_event=listener, keep_telemetry=keep_telemetry,
                                                  idle_timeout=idle_timeout)
                        break
                    except (RunnerError, OSError) as e:
                        old = self.runners[i]
                        if old is not None:
                            old.kill()
                        self.runners[i] = None
                        with self.lock:
                            self.restarts += 1
                        attempt += 1
                        if attempt > retries:
                            res = BattleResult(id=spec.id or f"w{i}-failed", spec=spec, aborted=True, error=str(e))
                            break
                res.worker = i
                results[k] = res
                if on_result is not None:
                    with self.lock:
                        on_result(res)

        n = len(self.homes) if workers is None else max(1, min(workers, len(self.homes)))
        threads = [threading.Thread(target=work, args=(i,), name=f"pool-w{i}") for i in range(n)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        return [r for r in results if r is not None]

    def close(self) -> None:
        threads = []
        for r in self.runners:
            if r is not None:
                t = threading.Thread(target=r.close)
                t.start()
                threads.append(t)
        for t in threads:
            t.join()
        self.runners = [None] * len(self.homes)

    def __enter__(self) -> "RunnerPool":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.close()
