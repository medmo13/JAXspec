"""Numerical linear algebra backends: dense LU (CPU/GPU) and matrix-free RTR-GMRES (CPU/GPU)."""

from . import dense_op, gmres, lu_cpu, lu_gpu, registry, rtr_op
from .lu_cpu import JaxPED
from .registry import (
    SOLVERS,
    UnifiedPED,
    check_env,
    get_cpu_device,
    make_rtr_model,
    make_solver,
    require_gpu_device,
)

__all__ = [
    "JaxPED",
    "SOLVERS",
    "UnifiedPED",
    "check_env",
    "dense_op",
    "get_cpu_device",
    "gmres",
    "lu_cpu",
    "lu_gpu",
    "make_rtr_model",
    "make_solver",
    "registry",
    "require_gpu_device",
    "rtr_op",
]
