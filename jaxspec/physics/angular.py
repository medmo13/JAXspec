"""Angular algebra: spherical harmonics, Gaunt coefficients, Wigner 3j symbols, and rotations.

Basis order inside one atom (MsSpec convention):
    l = 0..lmax,  m = -l..l,  linear index L = l*l + l + m.
Spherical harmonics use the Condon-Shortley phase (Y_{l,-m} = (-1)^m conj(Y_lm)),
matching scipy's sph_harm_y.
"""
from __future__ import annotations

from fractions import Fraction
from functools import lru_cache
from math import factorial, pi, sqrt

import numpy as np
from scipy.special import sph_harm_y, sph_harm_y_all


def lm_arrays(lmax: int):
    """Arrays (l, m) of every basis function in MsSpec order."""
    l = np.concatenate([np.full(2 * k + 1, k) for k in range(lmax + 1)])
    m = np.concatenate([np.arange(-k, k + 1) for k in range(lmax + 1)])
    return l, m


def lm_index(l, m):
    """Linear index L = l*l + l + m (works for scalars and arrays)."""
    return l * l + l + m


def nbasis(lmax: int) -> int:
    """Number of (l, m) channels up to lmax: (lmax + 1)^2."""
    return (lmax + 1) ** 2


def angles(v):
    """Polar and azimuthal angles of vectors v (..., 3); also returns |v|.
    Uses arctan2(rho, z) to stay accurate near the polar axis."""
    v = np.asarray(v, dtype=float)
    r = np.linalg.norm(v, axis=-1)
    rho = np.hypot(v[..., 0], v[..., 1])
    return np.arctan2(rho, v[..., 2]), np.arctan2(v[..., 1], v[..., 0]), r


def ylm(lmax: int, v):
    """Y_l^m(v^) for all l <= lmax, shape (..., (lmax+1)^2), MsSpec order."""
    th, ph, _ = angles(np.asarray(v, float))
    Y = sph_harm_y_all(lmax, lmax, th, ph)
    l, m = lm_arrays(lmax)
    out = Y[l, m]
    return np.moveaxis(out, 0, -1)


def ylm_scalar(l: int, m: int, v):
    """Single spherical harmonic Y_l^m(v^)."""
    th, ph, _ = angles(np.asarray(v, float))
    return sph_harm_y(l, m, th, ph)


@lru_cache(maxsize=None)
def _theta_table(Lmax: int, nx: int):
    """Theta parts Y_l^m(arccos x, 0) (real) on Gauss-Legendre nodes."""
    x, w = np.polynomial.legendre.leggauss(nx)
    Y = sph_harm_y_all(Lmax, Lmax, np.arccos(x), np.zeros_like(x))
    return Y.real, x, w


@lru_cache(maxsize=None)
def gaunt_table(lmax_row: int, lmax_col: int, Lmax: int | None = None):
    """c[a, b, L] = integral Y_a Y_{L, m_b - m_a} conj(Y_b) dOmega.

    Dense float array (n_row, n_col, Lmax+1); entries outside selection rules are zero.
    """
    if Lmax is None:
        Lmax = lmax_row + lmax_col
    nx = (lmax_row + lmax_col + Lmax) // 2 + 2
    T, _x, w = _theta_table(max(lmax_row, lmax_col, Lmax), nx)
    la, ma = lm_arrays(lmax_row)
    lb, mb = lm_arrays(lmax_col)
    L = np.arange(Lmax + 1)
    A = la[:, None, None]
    MA = ma[:, None, None]
    B = lb[None, :, None]
    MB = mb[None, :, None]
    LL = L[None, None, :]
    M = MB - MA
    ok = (np.abs(M) <= LL) & ((A + B + LL) % 2 == 0) & (LL >= np.abs(A - B)) & (LL <= A + B)
    c = np.zeros(ok.shape)
    ia, ib, iL = np.nonzero(ok)
    Ma = ma[ia]
    Mb = mb[ib]
    vals = T[la[ia], Ma] * T[L[iL], Mb - Ma] * T[lb[ib], Mb]
    c[ia, ib, iL] = 2 * np.pi * (vals @ w)
    c[np.abs(c) < 1e-14] = 0.0
    return c


@lru_cache(maxsize=None)
def _w3j_exact(j1: int, j2: int, j3: int, m1: int, m2: int, m3: int):
    """Wigner 3j as (sign*S, Q) with value = S * sqrt(Q), exact rationals."""
    if m1 + m2 + m3 != 0 or j3 < abs(j1 - j2) or j3 > j1 + j2:
        return Fraction(0), Fraction(0)
    if abs(m1) > j1 or abs(m2) > j2 or abs(m3) > j3:
        return Fraction(0), Fraction(0)
    f = factorial
    Q = Fraction(f(j1 + j2 - j3) * f(j1 - j2 + j3) * f(-j1 + j2 + j3), f(j1 + j2 + j3 + 1))
    Q *= f(j1 + m1) * f(j1 - m1) * f(j2 + m2) * f(j2 - m2) * f(j3 + m3) * f(j3 - m3)
    S = Fraction(0)
    kmin = max(0, j2 - j3 - m1, j1 - j3 + m2)
    kmax = min(j1 + j2 - j3, j1 - m1, j2 + m2)
    for k in range(kmin, kmax + 1):
        S += Fraction(
            (-1) ** k,
            f(k)
            * f(j1 + j2 - j3 - k)
            * f(j1 - m1 - k)
            * f(j2 + m2 - k)
            * f(j3 - j2 + m1 + k)
            * f(j3 - j1 - m2 + k),
        )
    S *= (-1) ** (j1 - j2 - m3)
    return S, Q


def w3j(j1: int, j2: int, j3: int, m1: int, m2: int, m3: int) -> float:
    """Exact Wigner 3j symbol (via rational arithmetic)."""
    S, Q = _w3j_exact(j1, j2, j3, m1, m2, m3)
    return float(S) * sqrt(Q) if S != 0 else 0.0


@lru_cache(maxsize=None)
def gaunt(l1: int, m1: int, l2: int, m2: int, l3: int, m3: int) -> float:
    """Gaunt integral: int Y_{l1 m1} Y_{l2 m2} Y_{l3 m3} dOmega (real)."""
    if (l1 + l2 + l3) % 2 or m1 + m2 + m3 != 0:
        return 0.0
    S0, Q0 = _w3j_exact(l1, l2, l3, 0, 0, 0)
    S1, Q1 = _w3j_exact(l1, l2, l3, m1, m2, m3)
    if S0 == 0 or S1 == 0:
        return 0.0
    pref = Fraction((2 * l1 + 1) * (2 * l2 + 1) * (2 * l3 + 1))
    return float(S0 * S1) * sqrt(float(pref * Q0 * Q1)) / sqrt(4 * pi)


@lru_cache(maxsize=None)
def propagator_gaunt_table(lmax: int):
    """Sparse table for G: (rows L, cols L', Lpp, coef) with
    coef = 4 pi i * i^l'' * int Y_L' Y*_L Y*_L'' (m'' = m' - m)."""
    ls, ms = lm_arrays(lmax)
    rows, cols, lpp_idx, coef = [], [], [], []
    for L in range(len(ls)):
        l, m = int(ls[L]), int(ms[L])
        for Lp in range(len(ls)):
            lp, mp = int(ls[Lp]), int(ms[Lp])
            mpp = mp - m
            for lpp in range(abs(l - lp), l + lp + 1, 2):
                if abs(mpp) > lpp:
                    continue
                g = (-1) ** (m + mpp) * gaunt(lp, mp, l, -m, lpp, -mpp)
                if g == 0.0:
                    continue
                rows.append(L)
                cols.append(Lp)
                lpp_idx.append(lpp * lpp + lpp + mpp)
                coef.append(4 * pi * 1j * (1j) ** lpp * g)
    return (np.array(rows), np.array(cols), np.array(lpp_idx), np.array(coef))


def wigner_quad(lmax: int, Q: np.ndarray) -> np.ndarray:
    """W(Q)_{m m'} = int Y*_lm(v) Y_lm'(Q^-1 v) dOmega per l, padded [l, 2lmax+1, 2lmax+1]."""
    n = 2 * lmax + 2
    x, w = np.polynomial.legendre.leggauss(n)
    phi = np.arange(2 * n) * np.pi / n
    X, P = np.meshgrid(x, phi, indexing="ij")
    Wt = (w[:, None] * np.ones_like(P)) * (np.pi / n)
    s = np.sqrt(1 - X**2)
    v = np.stack([s * np.cos(P), s * np.sin(P), X], -1)
    vq = v @ np.asarray(Q)
    Y = ylm(lmax, v)
    Yq = ylm(lmax, vq)
    W = np.zeros((lmax + 1, 2 * lmax + 1, 2 * lmax + 1), complex)
    for l in range(lmax + 1):
        idx = np.arange(l * l, (l + 1) ** 2)
        blk = np.einsum("ab,abm,abn->mn", Wt, np.conj(Y[..., idx]), Yq[..., idx])
        W[l, lmax - l : lmax + l + 1, lmax - l : lmax + l + 1] = blk
    return W
