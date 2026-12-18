"""Repository-relative paths shared by the Isaac task and replay tools."""
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[2]
ENVIRONMENTS = PACKAGE / "assets"
CONFIG = PACKAGE / "env_cfg/peg_insertion.json"
from robots.split_aloha.paths import ROOT as ROBOT, CONFIGS as ROBOT_CONFIG, ASSETS as ROBOT_ASSETS, USD as ROBOT_USD, PIPER_XML as ROBOT_XML


def recorded_path(value):
    """Resolve a saved path against the current checkout after relocation."""
    path = Path(value)
    for marker in ("robots/", "assets/", "data/"):
        if marker in str(path):
            local = PACKAGE / marker / str(path).split(marker, 1)[1]
            if local.exists():
                return local
    return path if path.is_absolute() else PACKAGE / path
