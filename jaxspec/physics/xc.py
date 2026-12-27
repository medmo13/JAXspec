"""Energy-dependent exchange-correlation for the photoelectron (Rydberg units).

Real Hedin-Lundqvist self-energy of the homogeneous electron gas in the
single plasmon-pole approximation (Hedin and Lundqvist 1969), evaluated at the
local density (local density approximation for Sigma):
    Sigma(rs, x) = -E_F [ (3/2) w^2 (1 + (1-x^2)/(2x) ln|(1+x)/(1-x)|)
                          + (3/4) w^4 / x ( int_{x-1}^{x+1} f2
                                           + int_0^{x+1} f3 + int_0^{1/(x+1)} f1 ) ]
with E_F = k_F^2, k_F = (9 pi / 4)^{1/3} / rs, w^2 = (omega_p / E_F)^2 = 4 a rs / (3 pi),
a = (4 / (9 pi))^{1/3}, x = p / k_F, p^2 = k_F^2 + E - E_Fermi (local momentum).
The first term alone is the Dirac-Hara exchange.
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import quad
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

A = (4.0 / (9.0 * np.pi)) ** (1.0 / 3.0)
OT = 1.0 / 3.0
ETA2 = 1e-6  # small broadening of the plasmon-pole denominators


def _f1(y, xk, wp2, e):
    yi = 1.0 / y
    yi2 = yi * yi
    wq = np.sqrt(wp2 + OT * yi2 + (0.5 * yi2) ** 2)
    t1 = 0.5 * (xk + yi) ** 2 - e + wq
    t2 = 0.5 * (xk - yi) ** 2 - e + wq
    return 0.5 * np.log((t1 * t1 + ETA2) / (t2 * t2 + ETA2)) * yi / wq


def _f2(q, xk, wp2, e):
    wq = np.sqrt(wp2 + OT * q * q + (0.5 * q * q) ** 2)
    t1 = 0.5 - e - wq
    t2 = 0.5 * (xk - q) ** 2 - e - wq
    t3 = t2 + 2.0 * wq
    t4 = 0.5 - e + wq
    return (
        0.5 * np.log((t1 * t1 + ETA2) * (t3 * t3 + ETA2) / ((t2 * t2 + ETA2) * (t4 * t4 + ETA2))) / (wq * q)
    )


def _f3(q, xk, wp2, e):
    wq = np.sqrt(wp2 + OT * q * q + (0.5 * q * q) ** 2)
    t1 = 0.5 * (xk + q) ** 2 - e + wq
    t2 = 0.5 * (xk - q) ** 2 - e + wq
    return 0.5 * np.log((t1 * t1 + ETA2) / (t2 * t2 + ETA2)) / (wq * q)


def _wq(q, wp2):
    return np.sqrt(wp2 + OT * q * q + (0.5 * q * q) ** 2)


def _breakpoints(tfuns, a, b, n=4000):
    """Zeros of the denominators t(q) on [a, b]: the integrands have narrow
    log peaks there (width ~ eta), which the adaptive rule must be told about."""
    q = np.linspace(a, b, n + 1)[1:-1]
    pts = []
    for t in tfuns:
        v = t(q)
        for k in np.nonzero(np.sign(v[:-1]) * np.sign(v[1:]) < 0)[0]:
            pts.append(brentq(t, q[k], q[k + 1], xtol=1e-14))
    return sorted(pts)


def sigma_hl(rs: float, ekin: float, part: str = "hl") -> float:
    """Re Sigma (Ry) at density rs for kinetic energy ekin = E - E_Fermi (Ry).
    part = 'hl' (full) or 'dh' (Dirac-Hara exchange only)."""
    ef = 1.0 / (A * rs) ** 2
    xk = np.sqrt(1.0 + ekin / ef) if ekin > 0 else 1.0
    wp2 = 4.0 * A * rs / (3.0 * np.pi)
    e = 0.5 * xk * xk
    flg = np.log((xk + 1.0 + ETA2) / (xk - 1.0 + ETA2))
    vedx = 1.5 * wp2 * (1.0 + (1.0 - xk * xk) / xk * 0.5 * flg)
    if part == "dh":
        return -ef * vedx
    args = (xk, wp2, e)
    w = lambda q: _wq(q, wp2)
    t2 = [
        lambda q: 0.5 - e - w(q),
        lambda q: 0.5 * (xk - q) ** 2 - e - w(q),
        lambda q: 0.5 * (xk - q) ** 2 - e + w(q),
        lambda q: 0.5 - e + w(q),
    ]
    t3 = [lambda q: 0.5 * (xk + q) ** 2 - e + w(q), lambda q: 0.5 * (xk - q) ** 2 - e + w(q)]
    t1 = [lambda y: 0.5 * (xk + 1 / y) ** 2 - e + w(1 / y), lambda y: 0.5 * (xk - 1 / y) ** 2 - e + w(1 / y)]
    a2, b2 = xk - 1.0, xk + 1.0
    i2 = quad(
        _f2,
        a2,
        b2,
        args=args,
        points=_breakpoints(t2, a2, b2) or None,
        limit=800,
        epsabs=1e-13,
        epsrel=1e-11,
    )[0]
    i3 = quad(
        _f3,
        1e-300,
        b2,
        args=args,
        points=_breakpoints(t3, 1e-12, b2) or None,
        limit=800,
        epsabs=1e-13,
        epsrel=1e-11,
    )[0]
    b1 = 1.0 / (xk + 1.0)
    i1 = quad(
        _f1,
        1e-300,
        b1,
        args=args,
        points=_breakpoints(t1, 1e-12, b1) or None,
        limit=800,
        epsabs=1e-13,
        epsrel=1e-11,
    )[0]
    vsex = 0.75 * wp2**2 / xk * i2
    vch = 0.75 * wp2**2 / xk * (i3 + i1)
    return -ef * (vedx + vsex + vch)


def fermi_level(vc_int: float, rs_int: float) -> float:
    """E_Fermi = V_c,int + k_F (k_F - 2.16 / pi)  (Ry)."""
    kf = 1.0 / (A * rs_int)
    return vc_int + kf * (kf - 2.16 / np.pi)


def _vbh_F(z):
    return (1.0 + z**3) * np.log(1.0 + 1.0 / z) + 0.5 * z - z**2 - 1.0 / 3.0


def vbh_xc(rs):
    """Static paramagnetic von Barth-Hedin XC potential (Ry) matching EDAC ``edac.cpp:3085``.

    Accepts scalar or array ``rs`` (bohr). Returns 0 for non-positive or ultra-dilute
    ``rs`` corresponding to ``rho < 1e-10`` bohr^-3 (``rs > 1336.5`` bohr).
    """
    is_scalar = np.ndim(rs) == 0
    rs_arr = np.asarray(rs, dtype=float)
    out = np.zeros_like(rs_arr, dtype=float)
    mask = (rs_arr > 0.0) & (rs_arr <= (3.0 / (4.0 * np.pi * 1e-10)) ** (1.0 / 3.0))
    if np.any(mask):
        r = rs_arr[mask]
        a = 2.0 ** (-OT)
        gamma = 4.0 * a / (3.0 * (1.0 - a))
        cF, cP, rF, rP = 0.0254, 0.0504, 75.0, 30.0
        eps_Fc = -cF * _vbh_F(r / rF)
        eps_Pc = -cP * _vbh_F(r / rP)
        vc = gamma * (eps_Fc - eps_Pc)
        eps0x = 3.0 / (2.0 * np.pi * A)
        mu_Px = -(4.0 / 3.0) * eps0x / r
        mu_Pc = -cP * np.log(1.0 + rP / r)
        # edac.cpp returns (AA + BB) / 2 in Hartree -> (AA + BB) in Rydberg.
        out[mask] = (mu_Px + vc) + (mu_Pc - vc)
    return float(out) if is_scalar else out


class SigmaTable:
    """Re Sigma(rs) at one energy, cubic spline in ln rs (for radial grids)."""

    def __init__(self, E: float, e_fermi: float, rs_min=1e-3, rs_max=20.0, n=600, part="hl"):
        self.lr = np.linspace(np.log(rs_min), np.log(rs_max), n)
        vals = np.array([sigma_hl(np.exp(l), E - e_fermi, part) for l in self.lr])
        self.spl = CubicSpline(self.lr, vals)
        self.rs_min, self.rs_max = rs_min, rs_max

    def __call__(self, rs):
        return self.spl(np.log(np.clip(rs, self.rs_min, self.rs_max)))
