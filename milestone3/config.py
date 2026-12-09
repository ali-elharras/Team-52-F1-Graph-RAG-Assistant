"""Paths and secrets. Secrets come from secrets.env (never committed) or environment variables."""
import os
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
DATA_RAW = ROOT / "data" / "raw"
ARTIFACTS = APP_DIR / "artifacts"
LOG_DIR = APP_DIR / "logs"


def load_secrets():
    values = {}
    path = APP_DIR / "secrets.env"
    if path.is_file():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                key, value = line.split("=", 1)
                values[key.strip()] = value.strip()
    for key in ("NEO4J_URI", "NEO4J_USERNAME", "NEO4J_PASSWORD", "NEO4J_DATABASE", "GROQ_API_KEY"):
        if os.environ.get(key):
            values[key] = os.environ[key]
    return values
