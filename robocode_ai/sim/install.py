"""The training setup: build the Java parts, install Robocode, copy our robots and the opponents into it,
and make one copy per battle worker."""
from __future__ import annotations

import hashlib
import os
import shutil
import stat
import subprocess
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from ..config import Settings, resolve_path
from ..paths import ROOT
from .java import Java, java_env

ROBOT_PACKAGE = "rcai"   # our robots; not "robocode...", which Robocode would look for in its own libraries
Log = Callable[[str], None]


@dataclass
class Layout:
    root: Path
    home: Path          # the training Robocode install
    workers_dir: Path   # one Robocode copy per worker: libs linked, config and robots copied

    @classmethod
    def from_settings(cls, s: Settings) -> "Layout":
        return cls(root=ROOT, home=s.robocode_home, workers_dir=s.workers_dir)

    @property
    def runner_jar(self) -> Path:
        return self.root / "runner" / "build" / "libs" / "runner.jar"

    @property
    def robot_classes(self) -> Path:
        return self.root / "robot" / "build" / "classes" / "java" / "main"

    def worker_home(self, i: int) -> Path:
        return self.workers_dir / f"w{i}"

    def worker_homes(self) -> list[Path]:
        if not self.workers_dir.is_dir():
            return []
        homes = [p for p in self.workers_dir.iterdir() if p.name.startswith("w") and p.name[1:].isdigit()]
        return sorted(homes, key=lambda p: int(p.name[1:]))


def build_java(java: Java, root: Path, log: Log = print) -> None:
    """./gradlew :runner:jar :robot:classes with JAVA_HOME set to the battle JDK."""
    gradlew = root / ("gradlew.bat" if os.name == "nt" else "gradlew")
    env = java_env()
    env["JAVA_HOME"] = str(java.home)
    log(f"Building the runner and robots with Gradle ({java})...")
    r = subprocess.run([str(gradlew), "--quiet", ":runner:jar", ":robot:classes"], cwd=root, env=env,
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"Gradle build failed:\n{r.stdout[-4000:]}\n{r.stderr[-4000:]}")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def get_installer(s: Settings, cache_dir: Path, log: Log = print) -> Path:
    """The configured installer jar, or a verified download of it."""
    if s.robocode.installer:
        path = resolve_path(s.robocode.installer)
        if not path.is_file():
            raise FileNotFoundError(f"robocode.installer {path} does not exist")
        return path
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"robocode-{s.robocode.version}-setup.jar"
    if not path.is_file() or (s.robocode.installer_sha256 and sha256(path) != s.robocode.installer_sha256):
        log(f"Downloading Robocode {s.robocode.version} from {s.robocode.installer_url} ...")
        tmp = path.with_suffix(".part")
        with urllib.request.urlopen(s.robocode.installer_url, timeout=300) as resp, open(tmp, "wb") as out:
            shutil.copyfileobj(resp, out)
        if s.robocode.installer_sha256 and sha256(tmp) != s.robocode.installer_sha256:
            tmp.unlink()
            raise RuntimeError("the downloaded Robocode installer has the wrong SHA-256, not using it")
        tmp.replace(path)
    return path


def install_robocode(java: Java, s: Settings, layout: Layout, log: Log = print) -> bool:
    """Runs the Robocode installer silently into the training home. False if it was already there."""
    if (layout.home / "libs" / "robocode.jar").is_file():
        return False
    installer = get_installer(s, layout.root / ".robocode-download", log)
    log(f"Installing Robocode into {layout.home} ...")
    layout.home.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run([str(java.exe), "-jar", str(installer), str(layout.home), "silent"], capture_output=True,
                       text=True, env=java_env())
    if r.returncode != 0 or not (layout.home / "libs" / "robocode.jar").is_file():
        raise RuntimeError(f"Robocode installation failed:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
    return True


def _make_writable(path: Path) -> None:
    for p in [path, *path.rglob("*")]:
        try:
            mode = p.stat().st_mode
            p.chmod(mode | stat.S_IWUSR | stat.S_IRUSR | (stat.S_IXUSR if p.is_dir() else 0))
        except OSError:
            pass


def install_own_robots(layout: Layout) -> list[str]:
    """Copies our compiled robots (package rcai) into the training install. Returns the class files copied."""
    src = layout.robot_classes / ROBOT_PACKAGE
    if not src.is_dir():
        raise FileNotFoundError(f"{src} is missing: build the robot first")
    dst = layout.home / "robots" / ROBOT_PACKAGE
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    return sorted(p.name for p in dst.glob("*.class"))


def import_opponents(sources: list[Path], skip: list[str], layout: Layout, log: Log = print) -> dict[str, Path]:
    """Copies every robot package folder (and robot jar) from the source robots folders into the training
    install. Later sources win. Returns {folder name: source}."""
    robots = layout.home / "robots"
    copied: dict[str, Path] = {}
    for src in sources:
        if not src.is_dir():
            log(f"  skipping {src}: not a folder")
            continue
        for entry in sorted(src.iterdir()):
            if entry.name in skip or entry.name.startswith("."):
                continue
            if entry.is_dir():
                dst = robots / entry.name
                if dst.exists():
                    shutil.rmtree(dst)
                shutil.copytree(entry, dst, ignore=shutil.ignore_patterns(".DS_Store"))
            elif entry.suffix == ".jar":
                dst = robots / entry.name
                shutil.copy2(entry, dst)
            else:
                continue
            _make_writable(dst)
            copied[entry.name] = src
    (robots / "robot.database").unlink(missing_ok=True)  # Robocode rebuilds its cache on the next start
    return copied


def make_worker_homes(layout: Layout, count: int) -> list[Path]:
    """Fresh copies of config/ and robots/ for each worker, with libs/ linked to the main install."""
    layout.workers_dir.mkdir(parents=True, exist_ok=True)
    homes = []
    for i in range(count):
        w = layout.worker_home(i)
        if w.exists():
            shutil.rmtree(w)
        w.mkdir(parents=True)
        os.symlink(os.path.relpath(layout.home / "libs", w), w / "libs")
        shutil.copytree(layout.home / "config", w / "config")
        shutil.copytree(layout.home / "robots", w / "robots", symlinks=True)
        homes.append(w)
    for old in layout.worker_homes():
        if int(old.name[1:]) >= count:
            shutil.rmtree(old)
    return homes


def default_workers() -> int:
    """One worker per performance core (Apple Silicon), else per core, leaving one for Python."""
    perf = None
    try:
        r = subprocess.run(["sysctl", "-n", "hw.perflevel0.physicalcpu"], capture_output=True, text=True, timeout=5)
        if r.returncode == 0 and r.stdout.strip().isdigit():
            perf = int(r.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        pass
    if perf:
        return perf
    return max(1, (os.cpu_count() or 2) - 1)
