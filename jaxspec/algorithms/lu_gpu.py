"""GPU complex64 LU with factors kept on the card (jaxspec/algorithms/gpu/dmsgpu.cu).

Build the shared library (gitignored via *.so):
  make gpu-lib  # auto-detects active GPU compute capability (or pass GPU_ARCH=XX)
"""

from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np

_lib = None


def lib_path() -> Path:
    return Path(__file__).resolve().parent / "gpu" / "libdmsgpu.so"


def _load():
    global _lib
    if _lib is None:
        path = lib_path()
        if not path.exists():
            raise RuntimeError(f"{path} not found: build it with nvcc (see jaxspec/algorithms/gpu/dmsgpu.cu)")
        _lib = ctypes.CDLL(str(path))
        _lib.dms_gpu_error.restype = ctypes.c_char_p
        _lib.dms_gpu_factor.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int64)]
        _lib.dms_gpu_solve.argtypes = [
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        _lib.dms_gpu_free.argtypes = [ctypes.c_int64]
    return _lib


def _check(rc: int):
    if rc:
        raise RuntimeError("GPU LU: " + _load().dms_gpu_error().decode())


def factor(A) -> np.int64:
    lib = _load()
    # Avoid extra copy if caller already holds a C-contiguous complex64 ndarray
    if not (isinstance(A, np.ndarray) and A.dtype == np.complex64 and A.flags.c_contiguous):
        A = np.ascontiguousarray(A, dtype=np.complex64)
    h = ctypes.c_int64()
    _check(lib.dms_gpu_factor(A.ctypes.data, A.shape[0], ctypes.byref(h)))
    return np.int64(h.value)


def solve(h, B, trans: int) -> np.ndarray:
    lib = _load()
    Bt = np.ascontiguousarray(np.asarray(B, dtype=np.complex64).T)
    X = np.empty_like(Bt)
    _check(lib.dms_gpu_solve(int(h), int(trans), Bt.ctypes.data, Bt.shape[0], X.ctypes.data))
    return np.ascontiguousarray(X.T)


def free(h):
    _load().dms_gpu_free(int(h))
    return None


def free_all():
    _load().dms_gpu_free_all()


def alive():
    return _load().dms_gpu_alive()
