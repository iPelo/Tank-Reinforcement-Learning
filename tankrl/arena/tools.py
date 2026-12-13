"""Download the Tank Royale server, GUI and Python sample bots into tools/."""
import io
import urllib.request
import zipfile

from ..config import SAMPLE_BOTS_DIR, TANK_ROYALE_VERSION, TOOLS_DIR

BASE_URL = f"https://github.com/robocode-dev/tank-royale/releases/download/v{TANK_ROYALE_VERSION}/"
SERVER_JAR = TOOLS_DIR / f"robocode-tankroyale-server-{TANK_ROYALE_VERSION}.jar"
GUI_JAR = TOOLS_DIR / f"robocode-tankroyale-gui-{TANK_ROYALE_VERSION}.jar"


def _fetch(name: str) -> bytes:
    print("downloading", name)
    with urllib.request.urlopen(BASE_URL + name) as r:
        return r.read()


def install() -> None:
    TOOLS_DIR.mkdir(exist_ok=True)
    for jar in (SERVER_JAR, GUI_JAR):
        if not jar.exists():
            jar.write_bytes(_fetch(jar.name))
    if not SAMPLE_BOTS_DIR.exists():
        data = _fetch(f"sample-bots-python-{TANK_ROYALE_VERSION}.zip")
        zipfile.ZipFile(io.BytesIO(data)).extractall(SAMPLE_BOTS_DIR)
    print("tools ready in", TOOLS_DIR)
