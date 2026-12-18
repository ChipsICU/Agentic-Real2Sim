"""All resource paths are relative to this portable package, never the cwd."""
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ASSETS = HERE / 'assets'
CONFIGS = HERE / 'configs'
OUTPUT = HERE.parents[1] / 'data/validation/robots/split_aloha'
