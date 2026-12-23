from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
SAMPLE_DIR = DATA_DIR / "sample"
DB_URL = os.environ.get("SUPPLYIQ_DB", f"sqlite:///{(DATA_DIR / 'supplyiq.db').as_posix()}")
