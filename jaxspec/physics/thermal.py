"""Thermal vibrations and Debye-Waller (DW) utilities (solver-agnostic).

Includes:
- ``debye_uj``: 1D Debye mean-square displacement (MsSpec ``uj_sq.f`` convention, Angstrom^2).
- ``free_atoms``: MsSpec surface-atom rule (``I_FREE`` in ``check_vib.f``).
- ``dw_factor_jax``: Anisotropic far-field Debye-Waller damping factor shared by LU and RTR-GMRES.
- ``thermal_tl``: Pendry's thermally averaged single-site t-matrix t_l(T).
"""

from __future__ import annotations

from functools import cache

import jax.numpy as jnp
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import eval_legendre

ATOMIC_MASS = {
    "H": 1.008,
    "He": 4.0026,
    "Li": 6.94,
    "Be": 9.0122,
    "B": 10.81,
    "C": 12.011,
    "N": 14.007,
    "O": 15.999,
    "F": 18.998,
    "Ne": 20.180,
    "Na": 22.990,
    "Mg": 24.305,
    "Al": 26.9815,
    "Si": 28.0855,
    "P": 30.9738,
    "S": 32.06,
    "Cl": 35.45,
    "Ar": 39.948,
    "K": 39.0983,
    "Ca": 40.078,
    "Sc": 44.9559,
    "Ti": 47.867,
    "V": 50.9415,
    "Cr": 51.9961,
    "Mn": 54.938,
    "Fe": 55.845,
    "Co": 58.9332,
    "Ni": 58.6934,
    "Cu": 63.546,
    "Zn": 65.38,
    "Ga": 69.723,
    "Ge": 72.630,
    "As": 74.9216,
    "Se": 78.971,
    "Br": 79.904,
    "Kr": 83.798,
    "Rb": 85.4678,
    "Sr": 87.62,
    "Y": 88.9058,
    "Zr": 91.224,
    "Nb": 92.9064,
    "Mo": 95.95,
    "Ru": 101.07,
    "Rh": 102.9055,
    "Pd": 106.42,
    "Ag": 107.8682,
    "Cd": 112.414,
    "In": 114.818,
    "Sn": 118.710,
    "Sb": 121.760,
    "Te": 127.60,
    "I": 126.9045,
    "Xe": 131.293,
    "Cs": 132.905,
    "Ba": 137.327,
    "La": 138.905,
    "Ce": 140.116,
    "Pr": 140.908,
    "Nd": 144.242,
    "Sm": 150.36,
    "Eu": 151.964,
    "Gd": 157.25,
    "Tb": 158.925,
    "Dy": 162.500,
    "Ho": 164.930,
    "Er": 167.259,
    "Tm": 168.934,
    "Yb": 173.045,
    "Lu": 174.967,
    "Hf": 178.49,
    "Ta": 180.948,
    "W": 183.84,
    "Re": 186.207,
    "Os": 190.23,
    "Ir": 192.217,
    "Pt": 195.084,
    "Au": 196.9666,
    "Hg": 200.592,
    "Tl": 204.38,
    "Pb": 207.2,
    "Bi": 208.9804,
    "Th": 232.0377,
    "U": 238.0289,
}


@cache
def _thermal_quad_tables(L: int, nq: int):
    mu, w = leggauss(nq)
    P = np.stack([eval_legendre(l, mu) for l in range(L + 1)], 0)
    return mu, w, P


def debye_uj(mass: float, td: float, temp: float) -> float:
    """1D mean square displacement of MsSpec uj_sq.f (Angstrom^2, A0 = 1)."""
    coef, rz2 = 36.381551, 1.644934
    a = td / temp if temp > 0 else np.inf
    x1 = 0.0
    if temp > 0.01:
        for n in range(1, 21):
            x1 += np.exp(-n * a) * (a + 1.0 / n) / n
    p1 = 1.0 + 4.0 * (rz2 - x1) / (a * a) if np.isfinite(a) else 1.0
    return coef / (mass * td) * p1


def free_atoms(pos, small: float = 1e-4) -> np.ndarray:
    """I_FREE of check_vib.f: no other atom above (z > z_a) with dz^2 < 4 and dxy^2 < 1 (Angstrom)."""
    pos = np.asarray(pos, float)
    out = np.ones(len(pos), bool)
    for j in range(len(pos)):
        d = pos - pos[j]
        up = d[:, 2] >= small
        hit = up & (d[:, 2] ** 2 < 4.0 + small) & (d[:, 0] ** 2 + d[:, 1] ** 2 < 1.0 + small)
        out[j] = not np.any(hit)
    return out


def dw_factor_jax(d, pos, iem: int, k2, U, surface=None, rsj: float = 1.2):
    """Far-field MsSpec Debye-Waller factor DW[nd, N] (absorber column = 1).

    d: (nd, 3) unit detection directions.
    pos: (N, 3) atomic positions (Angstrom).
    k2: |k|^2 = q^2 + kappa^2 (1/Angstrom^2).
    U: (N,) mean-square displacement (Angstrom^2).
    surface: optional (N,) bool/float mask for surface atoms (anisotropic factor ``rsj``).
    """
    N = pos.shape[0]
    if surface is None:
        sf = jnp.zeros(N, dtype=pos.dtype)
    else:
        sf = jnp.asarray(surface, dtype=pos.dtype)
    rel = pos - pos[iem]
    # Avoid 0/0 gradient at the emitter atom
    r2 = jnp.sum(rel * rel, axis=1)
    safe_r = jnp.sqrt(jnp.where(jnp.arange(N) == iem, 1.0, r2))
    u = rel / safe_r[:, None]
    u = u.at[iem].set(0.0)
    c = d @ u.T
    dz = d[:, 2:3]
    quad = (1.0 - c) + sf[None, :] * (rsj - 1.0) * 0.5 * (dz - u[None, :, 2]) ** 2
    dw = jnp.exp(-k2 * U[None, :] * quad)
    return dw.at[:, iem].set(1.0)


def thermal_tl(tl, k, s2, nq: int = 96):
    """Pendry's thermally averaged t-matrix t_l(T).

    tl: [..., L+1] complex, k: real or complex (1/Angstrom; uses |k|^2), s2: [...] per-component MSD (Angstrom^2).
    """
    L = tl.shape[-1] - 1
    mu, w, P = _thermal_quad_tables(L, int(nq))
    P_j = jnp.asarray(P)
    lfac = jnp.arange(L + 1) * 2 + 1.0
    f = jnp.einsum("...l,lq->...q", tl * lfac, P_j)
    k2 = jnp.abs(k) ** 2
    damp = jnp.exp(-jnp.asarray(s2)[..., None] * k2 * (1.0 - jnp.asarray(mu)))
    return 0.5 * jnp.einsum("...q,q,lq->...l", f * damp, jnp.asarray(w), P_j)
