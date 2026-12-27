"""Unified solver registry (``lu``, ``gpu_lu``, ``gmres``, ``gmres_gpu``) and environment diagnostics."""

from __future__ import annotations

import os
import sys
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from . import lu_gpu
from .lu_cpu import JaxPED

jax.config.update("jax_enable_x64", True)

SOLVERS = ("lu", "gpu_lu", "gmres", "gmres_gpu")


def get_cpu_device():
    """Return the primary CPU JAX device."""
    return jax.devices("cpu")[0]


def require_gpu_device():
    """Return the primary CUDA JAX device, or raise RuntimeError (never silently fall back to CPU)."""
    try:
        gpus = jax.devices("gpu")
    except RuntimeError:
        gpus = []
    if not gpus:
        raise RuntimeError(
            "No CUDA JAX device available for GPU solver. "
            "Install jax[cuda12] in your virtual environment and verify jax.devices('gpu')."
        )
    return gpus[0]


def check_env(verbose: bool = True) -> dict:
    """Inspect Python, JAX, devices, ``libdmsgpu.so``, and key threading/VRAM env vars."""
    devs = jax.devices()
    try:
        gpu_devs = jax.devices("gpu")
    except RuntimeError:
        gpu_devs = []
    so = lu_gpu.lib_path()
    info = {
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "jax_version": jax.__version__,
        "devices": [str(d) for d in devs],
        "gpu_devices": [f"{d} ({d.device_kind})" for d in gpu_devs],
        "libdmsgpu_path": str(so),
        "libdmsgpu_exists": so.exists(),
        "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
        "XLA_PYTHON_CLIENT_PREALLOCATE": os.environ.get("XLA_PYTHON_CLIENT_PREALLOCATE"),
    }
    if verbose:
        print("=== JAXspec Environment ===")
        for k, v in info.items():
            print(f"  {k}: {v}")
    return info


def _require_gpu_lu_lib():
    so_path = lu_gpu.lib_path()
    if not so_path.exists():
        raise RuntimeError(f"{so_path} not found. Build it with:\n  make gpu-lib")
    return so_path


def _validate_solver(solver: str) -> str:
    if solver not in SOLVERS:
        raise ValueError(f"Unknown solver {solver!r}; expected one of {SOLVERS}")
    return solver


def _radial_dict_from_setup(setup) -> dict[int, complex]:
    rad = {}
    if setup.li - 1 >= 0 and setup.initl == 2:
        rad[setup.li - 1] = complex(setup.rad[0])
    rad[setup.li + 1] = complex(setup.rad[1])
    return rad


def make_rtr_model(
    n_atoms: int,
    iem: int,
    lmax: int,
    kdir,
    eps_sets,
    li: int,
    radial,
    solver: str = "gmres",
    damping: str = "complex",
    tol: float = 1e-10,
    restart: int = 60,
    maxiter: int = 20,
    rc=None,
    z_surf=None,
    clip_depth: bool = False,
    rad_convention: str = "phagen",
    chunk_size: int | None = None,
):
    """Construct a ``PEDModel`` explicitly placed on CPU (``gmres``) or GPU (``gmres_gpu``)."""
    from ..observables.ped import PEDModel

    _validate_solver(solver)
    if solver == "gmres":
        dev = get_cpu_device()
    elif solver == "gmres_gpu":
        dev = require_gpu_device()
    else:
        raise ValueError(f"make_rtr_model expects 'gmres' or 'gmres_gpu', got {solver!r}")
    with jax.default_device(dev):
        model = PEDModel(
            n_atoms=n_atoms,
            iem=iem,
            lmax=lmax,
            kdir=kdir,
            eps_sets=eps_sets,
            li=li,
            radial=radial,
            damping=damping,
            tol=tol,
            restart=restart,
            maxiter=maxiter,
            rc=rc,
            z_surf=z_surf,
            clip_depth=clip_depth,
            rad_convention=rad_convention,
            chunk_size=chunk_size,
        )
    return model, dev


class UnifiedPED:
    """Single API wrapping all 4 JAXspec solvers: ``lu``, ``gpu_lu``, ``gmres``, ``gmres_gpu``.

    Supports Debye-Waller (``setup.U``, ``setup.surface``, ``setup.rsj``) across all 4 solvers.
    """

    def __init__(
        self,
        setup,
        solver: str = "lu",
        damping: str = "complex",
        mixed: bool = False,
        n_refine: int = 1,
        pair_chunk: int = 128,
        tol: float = 1e-11,
        restart: int = 60,
        maxiter: int = 20,
        rc=None,
        clip_depth: bool = False,
        chunk_size: int | None = None,
    ):
        self.setup = setup
        self.solver = _validate_solver(solver)
        self.damping = damping
        self.mixed = bool(mixed)
        self.n_refine = int(n_refine)
        self.is_rtr = self.solver in ("gmres", "gmres_gpu")
        self.last_info: dict | None = None
        self.backend: Any

        if not self.is_rtr:
            self.device = get_cpu_device()
            if self.solver == "gpu_lu":
                _require_gpu_lu_lib()
                precision = "gpu"
            else:
                precision = "mixed" if self.mixed else "double"
            with jax.default_device(self.device):
                self.backend = JaxPED(
                    setup,
                    mode="adjoint",
                    pair_chunk=pair_chunk,
                    precision=precision,
                    n_refine=self.n_refine,
                    damping=self.damping,
                )
            self.n = self.backend.n
            self._intens_fn = self.backend.intensities
            self._jit_forward = jax.jit(lambda p: self.backend.intensities(p)[0])
        else:
            lmax_arr = np.asarray(setup.lmax, dtype=int)
            if not np.all(lmax_arr == lmax_arr[0]):
                raise ValueError(
                    f"Solver {self.solver!r} requires uniform lmax across atoms "
                    f"(got min={lmax_arr.min()}, max={lmax_arr.max()})."
                )
            if setup.initl != 2 and setup.li - 1 >= 0:
                raise NotImplementedError(
                    f"Solver {self.solver!r} supports both lf = li +/- 1 channels (initl=2); "
                    f"got initl={setup.initl}."
                )
            lmax = int(lmax_arr[0])
            rad = _radial_dict_from_setup(setup)
            self.backend, self.device = make_rtr_model(
                n_atoms=len(setup.pos),
                iem=0,
                lmax=lmax,
                kdir=setup.dirs,
                eps_sets=setup.pols,
                li=setup.li,
                radial=rad,
                solver=self.solver,
                damping=self.damping,
                tol=tol,
                restart=restart,
                maxiter=maxiter,
                rc=rc,
                z_surf=float(setup.z_top),
                clip_depth=clip_depth,
                rad_convention=getattr(setup, "rad_convention", "phagen"),
                chunk_size=chunk_size,
            )
            self.n = len(setup.pos) * (lmax + 1) ** 2
            gamma = float(setup.gamma)
            use_dw = setup.U is not None
            surface = (
                None
                if setup.surface is None
                else jax.device_put(jnp.asarray(setup.surface, dtype=float), self.device)
            )
            rsj = float(setup.rsj)

            def _rtr_intensity(p, x0=None, M=None, return_direct: bool = False):
                k = p["q"] + 1j * p["kappa"]
                tl = p["t_re"] + 1j * p["t_im"]
                U = p["U"] if (use_dw or "U" in p) else None
                gam = p.get("gamma", gamma)
                kd = p.get("dirs", None)
                return self.backend.intensity(
                    p["pos"],
                    tl,
                    k,
                    z_surf=float(setup.z_top),
                    kdir=kd,
                    gamma=gam,
                    U=U,
                    surface=surface,
                    rsj=rsj,
                    x0=x0,
                    M=M,
                    return_direct=return_direct,
                )

            self._rtr_intensity = _rtr_intensity
            self._intens_fn = lambda p: _rtr_intensity(p, return_direct=True)
            self._jit_forward = jax.jit(lambda p: _rtr_intensity(p))

    def params(self):
        s = self.setup
        lmax_max = int(np.max(s.lmax))
        tp = np.zeros((len(s.pos), lmax_max + 1), dtype=np.complex128)
        for j in range(len(s.pos)):
            tp[j, : len(s.t[j])] = s.t[j]
        p = dict(
            pos=np.asarray(s.pos, dtype=np.float64),
            q=np.asarray(np.real(s.k), dtype=np.float64),
            kappa=np.asarray(np.imag(s.k), dtype=np.float64),
            t_re=np.asarray(tp.real, dtype=np.float64),
            t_im=np.asarray(tp.imag, dtype=np.float64),
            U=np.asarray(s.U if s.U is not None else np.zeros(len(s.pos)), dtype=np.float64),
        )
        return jax.tree.map(lambda x: jax.device_put(jnp.asarray(x), self.device), p)

    def intensity(self, p, x0=None, M=None):
        with jax.default_device(self.device):
            if self.is_rtr:
                return self._rtr_intensity(p, x0=x0, M=M)
            return self._intens_fn(p)[0]

    def intensity_and_direct(self, p, x0=None, M=None):
        """Return ``(I, I0)`` across all 4 solvers (``lu``, ``gpu_lu``, ``gmres``, ``gmres_gpu``)."""
        with jax.default_device(self.device):
            if self.is_rtr:
                return self._rtr_intensity(p, x0=x0, M=M, return_direct=True)
            return self._intens_fn(p)

    def forward(self, p=None):
        p = self.params() if p is None else jax.tree.map(lambda x: jax.device_put(x, self.device), p)
        with jax.default_device(self.device):
            I = self._jit_forward(p)
            jax.block_until_ready(I)
        return np.asarray(I)

    def forward_with_info(self, p=None, x0=None, M=None):
        """Evaluate forward intensity and return ``(I_np, info)`` with GMRES iteration count & residual."""
        p = self.params() if p is None else jax.tree.map(lambda x: jax.device_put(x, self.device), p)
        if not self.is_rtr:
            I = self.forward(p)
            info = {"solver": self.solver, "iters": 1, "max_rel_res": 0.0, "converged": True}
            self.last_info = info
            return I, info
        with jax.default_device(self.device):
            k = p["q"] + 1j * p["kappa"]
            tl = p["t_re"] + 1j * p["t_im"]
            X, info = self.backend.solve_X_with_info(p["pos"], tl, k, x0=x0, M=M)
            U = p["U"] if self.setup.U is not None else None
            surface = None if self.setup.surface is None else jnp.asarray(self.setup.surface, dtype=float)
            I = self.backend.intensity(
                p["pos"],
                tl,
                k,
                X=X,
                z_surf=float(self.setup.z_top),
                gamma=float(self.setup.gamma),
                U=U,
                surface=surface,
                rsj=float(self.setup.rsj),
            )
            jax.block_until_ready(I)
        info["solver"] = self.solver
        self.last_info = info
        return np.asarray(I), info

    def value_and_grad(self, loss, argnames=("pos",)):
        def f(sub, rest):
            p = dict(rest, **sub)
            I = self.intensity(p)
            return loss(I, p)

        with jax.default_device(self.device):
            vg = jax.jit(jax.value_and_grad(f))

        def run(p):
            p_dev = jax.tree.map(lambda x: jax.device_put(x, self.device), p)
            sub = {k: p_dev[k] for k in argnames}
            rest = {k: v for k, v in p_dev.items() if k not in argnames}
            with jax.default_device(self.device):
                val, grad = vg(sub, rest)
                jax.block_until_ready((val, grad))
            return val, grad

        return run


def make_solver(setup, solver: str = "lu", **kwargs) -> UnifiedPED:
    """Convenience factory returning a ``UnifiedPED`` for ``solver``."""
    return UnifiedPED(setup, solver=solver, **kwargs)
