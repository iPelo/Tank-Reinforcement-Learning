"""Find a JDK that can run the battles, and the JVM options Robocode needs."""
from __future__ import annotations

import glob
import os
import platform
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path


class JavaNotFound(RuntimeError):
    pass


@dataclass(frozen=True)
class Java:
    home: Path       # JAVA_HOME
    exe: Path        # the java command
    version: str     # e.g. "27.0.1"
    major: int       # e.g. 27

    def __str__(self) -> str:
        return f"Java {self.version} ({self.home})"


_VERSION = re.compile(r'version "([^"]+)"')


def parse_version(text: str) -> tuple[str, int]:
    """Reads `java -version` output. Returns (version, major), e.g. ("27.0.1", 27) or ("1.8.0_392", 8)."""
    m = _VERSION.search(text)
    if not m:
        raise ValueError("no version in: " + text.strip()[:200])
    version = m.group(1)
    parts = re.split(r"[._+-]", version)
    major = int(parts[1]) if parts[0] == "1" and len(parts) > 1 else int(parts[0])
    return version, major


def probe(home: Path) -> Java | None:
    """Asks the JDK in `home` for its version. None if there is no working java there."""
    exe = home / "bin" / ("java.exe" if os.name == "nt" else "java")
    if not exe.is_file():
        return None
    try:
        r = subprocess.run([str(exe), "-version"], capture_output=True, text=True, timeout=30)
        version, major = parse_version(r.stderr + r.stdout)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    return Java(home=home, exe=exe, version=version, major=major)


def candidate_homes(configured: str = "") -> list[Path]:
    """Places to look for a JDK, most specific first."""
    homes: list[str] = []
    for value in (configured, os.environ.get("ROBOCODE_AI_JAVA_HOME", "")):
        if value:
            homes.append(os.path.expanduser(value))
    if platform.system() == "Darwin":
        for prefix in ("/opt/homebrew", "/usr/local"):
            homes.append(f"{prefix}/opt/openjdk/libexec/openjdk.jdk/Contents/Home")
            homes += sorted(glob.glob(f"{prefix}/opt/openjdk@*/libexec/openjdk.jdk/Contents/Home"))
        for root in ("/Library/Java/JavaVirtualMachines", os.path.expanduser("~/Library/Java/JavaVirtualMachines")):
            homes += sorted(glob.glob(f"{root}/*/Contents/Home"))
    else:
        homes += sorted(glob.glob("/usr/lib/jvm/*"))
    if os.environ.get("JAVA_HOME"):
        homes.append(os.environ["JAVA_HOME"])
    on_path = shutil.which("java")
    if on_path:
        homes.append(str(Path(on_path).resolve().parent.parent))
    seen: set[str] = set()
    out = []
    for h in homes:
        key = str(Path(h).resolve()) if Path(h).exists() else h
        if key not in seen:
            seen.add(key)
            out.append(Path(h))
    return out


def find_java(min_version: int, configured: str = "") -> Java:
    """The newest JDK with at least `min_version`; a configured one is used if it is new enough."""
    found = [j for j in (probe(h) for h in candidate_homes(configured)) if j is not None]
    if configured:
        mine = probe(Path(os.path.expanduser(configured)))
        if mine and mine.major >= min_version:
            return mine
    good = [j for j in found if j.major >= min_version]
    if good:
        return max(good, key=lambda j: j.major)
    seen = ", ".join(sorted({f"{j.major}" for j in found})) or "none"
    hint = "brew install openjdk" if platform.system() == "Darwin" else "install a JDK and set ROBOCODE_AI_JAVA_HOME"
    raise JavaNotFound(f"Need Java {min_version} or newer for the battles (found: {seen}). Try: {hint}")


def jvm_options(java: Java, max_heap: str = "512m") -> list[str]:
    """The options robocode.sh uses, for running Robocode without a window."""
    opts = [
        f"-Xmx{max_heap}",
        "-XX:+IgnoreUnrecognizedVMOptions",
        "--add-opens=java.base/sun.net.www.protocol.jar=ALL-UNNAMED",
        "--add-opens=java.base/java.lang.reflect=ALL-UNNAMED",
        "--add-opens=java.desktop/javax.swing.text=ALL-UNNAMED",
        "--add-opens=java.desktop/sun.awt=ALL-UNNAMED",
        "-Djava.awt.headless=true",
        "-Dfile.encoding=UTF-8",
    ]
    # Like set_java_options.sh: Java 12 to 23 must allow the security manager; Java 24+ has none (Robocode
    # checks robot classes when it loads them instead), and setting the option there stops the JVM.
    if 12 <= java.major <= 23:
        opts.append("-Djava.security.manager=allow")
    return opts


def java_env() -> dict[str, str]:
    """Environment for a Robocode JVM: UTF-8 file names (robot names like Siggi.Glühwein) and no inherited
    security manager option, which would stop Java 24+."""
    env = dict(os.environ)
    if "security.manager" in env.get("_JAVA_OPTIONS", ""):
        env.pop("_JAVA_OPTIONS")
    if platform.system() == "Linux":
        locale = env.get("LC_ALL") or env.get("LC_CTYPE") or env.get("LANG") or ""
        if "UTF-8" not in locale.upper().replace("UTF8", "UTF-8"):
            env["LC_ALL"] = "C.UTF-8"
    return env
