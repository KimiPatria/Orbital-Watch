"""Training-side tests may import torch (the backend suite must not).
Run from the repo root:  backend/.venv/Scripts/python.exe -m pytest training/tests -q
"""
import pathlib
import sys

_TRAINING = pathlib.Path(__file__).resolve().parents[1]
for p in (_TRAINING, _TRAINING.parent / "backend"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
