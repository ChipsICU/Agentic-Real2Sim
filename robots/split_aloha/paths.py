"""Resources owned by the standalone Split Aloha robot."""
from pathlib import Path
ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
CONFIGS = ROOT / "configs"
USD = ASSETS / "SplitAlohaPhysics.usdc"
PIPER = ASSETS / "piper"
PIPER_XML = PIPER / "agilex_piper/piper.xml"
