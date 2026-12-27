"""I/O utilities: ASE clusters, MsSpec/Phagen readers, EDAC loaders, and NPZ/JSON export."""

from . import ase_io, edac, export, msspec
from .ase_io import from_ase
from .edac import read_edac_cluster, read_edac_scan
from .export import load_result_json, load_result_npz, save_result_json, save_result_npz
from .msspec import (
    load_case,
    load_dump,
    read_clu,
    read_log_geometry,
    read_log_mfp,
    read_rad,
    read_spec,
    read_tl,
)

__all__ = [
    "ase_io",
    "edac",
    "export",
    "from_ase",
    "load_case",
    "load_dump",
    "load_result_json",
    "load_result_npz",
    "msspec",
    "read_clu",
    "read_edac_cluster",
    "read_edac_scan",
    "read_log_geometry",
    "read_log_mfp",
    "read_rad",
    "read_spec",
    "read_tl",
    "save_result_json",
    "save_result_npz",
]
