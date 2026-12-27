"""Result export/import helpers (NPZ and JSON)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def save_result_npz(path, **arrays) -> Path:
    """Save named arrays to a compressed ``.npz`` archive."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, **arrays)
    return p


def load_result_npz(path) -> dict:
    """Load an ``.npz`` archive into a plain dict of NumPy arrays."""
    with np.load(path, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def _to_jsonable(obj):
    if isinstance(obj, np.ndarray):
        return _to_jsonable(obj.tolist())
    if isinstance(obj, (np.floating, np.integer, np.bool_)):
        return obj.item()
    if isinstance(obj, (complex, np.complexfloating)):
        return {"real": float(np.real(obj)), "imag": float(np.imag(obj))}
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    return obj


def save_result_json(path, data: dict, indent: int = 2) -> Path:
    """Save a dict (including NumPy scalars/arrays) as formatted JSON."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(_to_jsonable(data), indent=indent) + "\n")
    return p


def load_result_json(path) -> dict:
    """Load JSON metadata/results from disk."""
    return json.loads(Path(path).read_text())
