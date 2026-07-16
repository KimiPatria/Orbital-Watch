"""Shared bootstrap for training scripts: puts backend/ on sys.path so
training imports the *same* feature/astro code the live pipeline serves
with — that shared module is the train/serve parity guarantee."""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND = REPO_ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

TRAINING_DATA_DIR = REPO_ROOT / "data" / "training"
TRAINING_DATA_DIR.mkdir(parents=True, exist_ok=True)

ARTIFACT_DIR = BACKEND / "ml_artifacts"
