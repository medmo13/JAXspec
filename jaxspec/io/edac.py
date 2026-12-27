"""Minimal EDAC text scan/cluster loaders for cross-code validation (Sprint 2)."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def read_edac_scan(path):
    """Read whitespace-separated EDAC output table (skipping ``#`` comments).

    Returns a 2D float64 array with columns as written by EDAC (typically theta, phi, E, I).
    """
    rows = []
    for line in Path(path).read_text().splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        rows.append([float(tok) for tok in s.split()])
    return np.asarray(rows, dtype=np.float64)


def read_edac_cluster(path):
    """Read a minimal EDAC cluster file lines ``x y z species_id [emitter_flag]``."""
    pos, species = [], []
    for line in Path(path).read_text().splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        f = s.split()
        if len(f) >= 4:
            pos.append([float(f[0]), float(f[1]), float(f[2])])
            species.append(int(f[3]))
    return {"pos": np.asarray(pos, dtype=np.float64), "species": np.asarray(species, dtype=int)}
