"""Frozen engineering constants and JSON utilities shared by the mainline."""

import json

import numpy as np

CP_GRID = np.linspace(0.025, 0.975, 24)
SPAR_THICKNESS = .085
SPAR_AREA = .0305


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)
