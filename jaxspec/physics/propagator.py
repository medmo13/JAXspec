"""Outgoing spherical-wave propagator fields, Hankel functions, and JAX spherical harmonics.

Includes:
- ``hankel`` / ``hankel1``: NumPy spherical Hankel functions (real and complex arguments).
- ``fields``: NumPy propagator fields Phi_{lm}(R) = exp(-kappa r) h_l(q r) Y_l^m(R^) with
  singularity-free Cartesian ladder gradients (regular on the polar axis).
- ``ylm_jax`` / ``hankel_jax`` / ``hankel1_jax``: Differentiable JAX implementations.
"""

from __future__ import annotations

import math
from functools import cache

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import spherical_jn, spherical_yn

from .angular import lm_arrays, lm_index, ylm

jax.config.update("jax_enable_x64", True)


def hankel(lmax: int, x):
    """h_l(x) = j_l(x) + i y_l(x), l = 0..lmax, real x, shape (..., lmax+1)."""
    x = np.asarray(x, float)[..., None]
    l = np.arange(lmax + 1)
    return spherical_jn(l, x) + 1j * spherical_yn(l, x)


def hankel1(lmax: int, z) -> np.ndarray:
    """h_l^(1)(z), l = 0..lmax, complex z (upward recursion is stable for h)."""
    z = np.asarray(z, dtype=complex)
    out = np.zeros(z.shape + (lmax + 1,), dtype=complex)
    e = np.exp(1j * z)
    out[..., 0] = -1j * e / z
    if lmax >= 1:
        out[..., 1] = -(z + 1j) * e / z**2
    for l in range(1, lmax):
        out[..., l + 1] = (2 * l + 1) / z * out[..., l] - out[..., l - 1]
    return out


def _coefficients(Lmax: int):
    """Cartesian ladder coefficients and target indices for l <= Lmax."""
    l, m = lm_arrays(Lmax)
    l = l.astype(float)
    mf = m.astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        ap = np.sqrt(((l + 1) ** 2 - mf**2) / ((2 * l + 1) * (2 * l + 3)))
        am = np.sqrt(np.clip(l**2 - mf**2, 0, None) / ((2 * l - 1) * (2 * l + 1)))
        bp = -np.sqrt((l + mf + 1) * (l + mf + 2) / ((2 * l + 1) * (2 * l + 3)))
        bm = np.sqrt(np.clip((l - mf) * (l - mf - 1), 0, None) / ((2 * l - 1) * (2 * l + 1)))
        cp = np.sqrt((l - mf + 1) * (l - mf + 2) / ((2 * l + 1) * (2 * l + 3)))
        cm = -np.sqrt(np.clip((l + mf) * (l + mf - 1), 0, None) / ((2 * l - 1) * (2 * l + 1)))
    li = l.astype(int)
    lo = li >= 1
    am = np.where(lo & (np.abs(m) <= li - 1), am, 0.0)
    bm = np.where(lo & (np.abs(m + 1) <= li - 1), bm, 0.0)
    cm = np.where(lo & (np.abs(m - 1) <= li - 1), cm, 0.0)
    am = np.nan_to_num(am)
    bm = np.nan_to_num(bm)
    cm = np.nan_to_num(cm)

    def target(dl, dm):
        lt = li + dl
        mt = m + dm
        ok = (lt >= 0) & (np.abs(mt) <= lt)
        return np.where(ok, lm_index(np.maximum(lt, 0), np.where(ok, mt, 0)), 0), ok

    i_z_p, _ = target(1, 0)
    i_z_m, ok_zm = target(-1, 0)
    i_b_p, _ = target(1, 1)
    i_b_m, ok_bm = target(-1, 1)
    i_c_p, _ = target(1, -1)
    i_c_m, ok_cm = target(-1, -1)
    am = np.where(ok_zm, am, 0.0)
    bm = np.where(ok_bm, bm, 0.0)
    cm = np.where(ok_cm, cm, 0.0)
    return dict(
        ap=ap,
        am=am,
        bp=bp,
        bm=bm,
        cp=cp,
        cm=cm,
        l=li,
        izp=i_z_p,
        izm=i_z_m,
        ibp=i_b_p,
        ibm=i_b_m,
        icp=i_c_p,
        icm=i_c_m,
    )


_COEF = {}


def fields(
    Lmax: int, R, q: float, kappa: float, grad: bool = False, dk: bool = False, damping: str = "complex"
):
    """Outgoing spherical-wave propagator fields Phi_{lm}(R) for l <= Lmax at pair vectors R (P, 3).

    - ``damping='complex'`` (default, exact): Phi_{lm}(R) = h_l^(1)(k_tilde r) Y_l^m(R^), k_tilde = q + i kappa,
      with exact holomorphic Cartesian ladder gradient (regular on the polar axis):
          F_+ = -k_tilde h_{l+1}^(1)(k_tilde r),   F_- = +k_tilde h_{l-1}^(1)(k_tilde r).
    - ``damping='msspec'``: Phi_{lm}(R) = exp(-kappa r) h_l^(1)(q r) Y_l^m(R^).
    """
    R = np.asarray(R, float)
    r = np.linalg.norm(R, axis=-1)
    Lg = Lmax + 1
    Y = ylm(Lg, R)
    l, _m = lm_arrays(Lmax)
    n = len(l)
    if damping == "complex":
        kt = complex(q, kappa)
        H = hankel1(Lg, kt * r)
        f = H[:, l]
        Phi = f * Y[:, :n]
        out = [Phi]
        if grad:
            if Lmax not in _COEF:
                _COEF[Lmax] = _coefficients(Lmax)
            c = _COEF[Lmax]
            Fp = -kt * H[:, l + 1]
            Fm = kt * H[:, np.maximum(l - 1, 0)]
            dz = c["ap"] * Fp * Y[:, c["izp"]] + c["am"] * Fm * Y[:, c["izm"]]
            dplus = c["bp"] * Fp * Y[:, c["ibp"]] + c["bm"] * Fm * Y[:, c["ibm"]]
            dminus = c["cp"] * Fp * Y[:, c["icp"]] + c["cm"] * Fm * Y[:, c["icm"]]
            dx = 0.5 * (dplus + dminus)
            dy = -0.5j * (dplus - dminus)
            out.append(np.stack([dx, dy, dz]))
        if dk:
            z = kt * r
            hp = np.where(
                l[None, :] >= 1,
                H[:, np.maximum(l - 1, 0)] - (l + 1)[None, :] / z[:, None] * H[:, l],
                -H[:, 1:2],
            )
            dq = r[:, None] * hp * Y[:, :n]
            dkap = 1j * dq
            out.append((dq, dkap))
        return out[0] if len(out) == 1 else tuple(out)
    if damping != "msspec":
        raise ValueError(f"Unknown damping={damping!r}; expected 'complex' or 'msspec'")
    H = hankel(Lg, q * r)
    att = np.exp(-kappa * r)
    f = att[:, None] * H[:, l]
    Phi = f * Y[:, :n]
    out = [Phi]
    if grad:
        if Lmax not in _COEF:
            _COEF[Lmax] = _coefficients(Lmax)
        c = _COEF[Lmax]
        Fp = -q * att[:, None] * H[:, l + 1] - kappa * f
        Hm = H[:, np.maximum(l - 1, 0)]
        Fm = q * att[:, None] * Hm - kappa * f
        dz = c["ap"] * Fp * Y[:, c["izp"]] + c["am"] * Fm * Y[:, c["izm"]]
        dplus = c["bp"] * Fp * Y[:, c["ibp"]] + c["bm"] * Fm * Y[:, c["ibm"]]
        dminus = c["cp"] * Fp * Y[:, c["icp"]] + c["cm"] * Fm * Y[:, c["icm"]]
        dx = 0.5 * (dplus + dminus)
        dy = -0.5j * (dplus - dminus)
        out.append(np.stack([dx, dy, dz]))
    if dk:
        x = q * r
        hp = np.where(
            l[None, :] >= 1,
            H[:, np.maximum(l - 1, 0)] - (l + 1)[None, :] / x[:, None] * H[:, l],
            -H[:, 1:2],
        )
        dq = (r * att)[:, None] * hp * Y[:, :n]
        dkap = -r[:, None] * Phi
        out.append((dq, dkap))
    return out[0] if len(out) == 1 else tuple(out)


@cache
def _ylm_tables(lmax: int):
    m = np.arange(lmax + 1)
    logk = np.array(
        [
            0.5 * math.log((2 * k + 1) / (4 * math.pi))
            + 0.5 * math.lgamma(2 * k + 1)
            - k * math.log(2.0)
            - math.lgamma(k + 1)
            for k in m
        ]
    )
    a = np.zeros((lmax + 1, lmax + 1))
    b = np.zeros((lmax + 1, lmax + 1))
    for l in range(lmax + 1):
        for k in range(l):
            a[l, k] = math.sqrt((4 * l * l - 1) / (l * l - k * k))
            b[l, k] = math.sqrt(max((l - 1) ** 2 - k * k, 0) / (4 * (l - 1) ** 2 - 1)) if l >= 2 else 0.0
    L = np.concatenate([np.full(2 * l + 1, l) for l in range(lmax + 1)])
    M = np.concatenate([np.arange(-l, l + 1) for l in range(lmax + 1)])
    sign = np.where(M < 0, (-1.0) ** np.abs(M), 1.0)
    return np.exp(logk), a, b, L, np.abs(M), M < 0, sign


def ylm_jax(lmax: int, v):
    """Differentiable Y_l^m(v^) in JAX (regular on the polar axis, Condon-Shortley phase)."""
    K, a, b, L, absM, neg, sign = _ylm_tables(lmax)
    r = jnp.sqrt(jnp.sum(v * v, axis=-1) + 1e-30)
    u = v / r[..., None]
    x = u[..., 2][..., None]
    s = (u[..., 0] + 1j * u[..., 1])[..., None]
    ms = jnp.concatenate([jnp.ones_like(s), jnp.broadcast_to(-s, s.shape[:-1] + (lmax,))], axis=-1)
    Ymm = K * jnp.cumprod(ms, axis=-1)
    mvec = np.arange(lmax + 1)
    rows = []
    prev2 = jnp.zeros_like(Ymm)
    prev1 = jnp.zeros_like(Ymm)
    for l in range(lmax + 1):
        rec = a[l] * (x * prev1 - b[l] * prev2)
        cur = jnp.where(mvec == l, Ymm, jnp.where(mvec < l, rec, 0.0))
        rows.append(cur)
        prev2, prev1 = prev1, cur
    Yp = jnp.stack(rows, axis=-2)
    out = Yp[..., L, absM]
    return jnp.where(neg, sign * jnp.conj(out), out)


def hankel_jax(lmax: int, x):
    """Differentiable h_l^(1)(x), l = 0..lmax, upward recurrence (supports real or complex x)."""
    e = jnp.exp(1j * x)
    hs = [-1j * e / x]
    if lmax >= 1:
        hs.append(-(x + 1j) * e / (x * x))
    for l in range(1, lmax):
        hs.append((2 * l + 1) / x * hs[l] - hs[l - 1])
    return jnp.stack(hs, axis=-1)


hankel1_jax = hankel_jax
