"""Free-atom Kohn-Sham LDA solver: spherical, non-spin-polarized, VWN5.

Radial equation for P(r) = r R(r), Hartree atomic units:
    -1/2 P'' + [l(l+1)/(2 r^2) + V(r)] P = eps P
On the log grid x = ln r, with y = P / sqrt(r):
    -y'' + [(l+1/2)^2 + 2 r^2 V] y = 2 eps r^2 y
Second-order central differences give a symmetric tridiagonal pencil (A, B)
with B = diag(2 r^2). With z = sqrt(B) y it becomes a standard symmetric
tridiagonal eigenproblem, solved by scipy.linalg.eigh_tridiagonal.

All grid errors are even powers of h (central differences, trapezoid rule),
so Richardson extrapolation over h, h/2, h/4 removes the h^2 and h^4 terms.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import eigh_tridiagonal

L_LETTERS = "spdf"
CORES = {
    "He": "1s2",
    "Ne": "1s2 2s2 2p6",
    "Ar": "1s2 2s2 2p6 3s2 3p6",
    "Kr": "1s2 2s2 2p6 3s2 3p6 3d10 4s2 4p6",
    "Xe": "1s2 2s2 2p6 3s2 3p6 3d10 4s2 4p6 4d10 5s2 5p6",
}


def parse_config(config: str) -> list[tuple[int, int, float]]:
    """'[Ar] 3d10 4s1' -> [(1,0,2), (2,0,2), ..., (3,2,10), (4,0,1)]."""
    s = config
    m = re.match(r"\s*\[(\w+)\]\s*(.*)", s)
    if m:
        s = CORES[m.group(1)] + " " + m.group(2)
    occ = {}
    for tok in s.split():
        mm = re.fullmatch(r"(\d+)([spdf])([\d.]+)", tok)
        if not mm:
            raise ValueError(f"bad orbital token {tok!r}")
        n, l, f = int(mm.group(1)), L_LETTERS.index(mm.group(2)), float(mm.group(3))
        if l >= n:
            raise ValueError(f"l >= n in {tok!r}")
        occ[(n, l)] = occ.get((n, l), 0.0) + f
    return [(n, l, f) for (n, l), f in sorted(occ.items())]


# ---------------------------------------------------------------- VWN5 LDA
_A, _X0, _B, _C = 0.0310907, -0.10498, 3.72744, 12.9352  # paramagnetic VWN5
_Q = np.sqrt(4 * _C - _B**2)
_XX0 = _X0**2 + _B * _X0 + _C


def lda_xc(rho: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (eps_xc, v_xc) per electron for density rho (Slater X + VWN5 C)."""
    rho = np.maximum(rho, 1e-60)
    ex = -0.75 * (3.0 * rho / np.pi) ** (1.0 / 3.0)
    vx = 4.0 / 3.0 * ex
    rs = (3.0 / (4.0 * np.pi * rho)) ** (1.0 / 3.0)
    x = np.sqrt(rs)
    X = x * x + _B * x + _C
    at = np.arctan(_Q / (2 * x + _B))
    ec = _A * (
        np.log(x * x / X)
        + 2 * _B / _Q * at
        - _B * _X0 / _XX0 * (np.log((x - _X0) ** 2 / X) + 2 * (_B + 2 * _X0) / _Q * at)
    )
    dat = -2 * _Q / (_Q**2 + (2 * x + _B) ** 2)  # d atan / dx
    dec = _A * (
        2 / x
        - (2 * x + _B) / X
        + 2 * _B / _Q * dat
        - _B * _X0 / _XX0 * (2 / (x - _X0) - (2 * x + _B) / X + 2 * (_B + 2 * _X0) / _Q * dat)
    )
    vc = ec - x / 6.0 * dec  # v = e - (rs/3) de/drs, rs d/drs = (x/2) d/dx
    return ex + ec, vx + vc


# ---------------------------------------------------------------- grid
@dataclass
class LogGrid:
    """Uniform grid in x = ln r with Dirichlet ends at r_min and r_max.

    Only interior points are stored; the end values are zero.
    """

    Z: float
    n_int: int  # number of intervals between r_min and r_max
    r_max: float = 60.0
    r_min_scaled: float = 1e-12  # r_min * Z ; wall error ~ 2 Z^2 * this
    x: np.ndarray = field(init=False)
    r: np.ndarray = field(init=False)
    h: float = field(init=False)

    def __post_init__(self):
        x0 = np.log(self.r_min_scaled / self.Z)
        x1 = np.log(self.r_max)
        self.h = (x1 - x0) / self.n_int
        self.x = x0 + self.h * np.arange(1, self.n_int)
        self.r = np.exp(self.x)

    def integrate(self, f):
        """Trapezoid on the interior points (end values are zero)."""
        return self.h * np.sum(f)

    def cumulative(self, f):
        """int_{x0}^{x_i} f dx, trapezoid, f = 0 at x0."""
        c = np.cumsum(f) - 0.5 * f
        return self.h * c

    def cumulative_from_end(self, f):
        """int_{x_i}^{x1} f dx, trapezoid, f = 0 at x1."""
        c = np.cumsum(f[::-1])[::-1] - 0.5 * f
        return self.h * c


# ---------------------------------------------------------------- solver
def thomas_fermi_potential(Z: float, r: np.ndarray) -> np.ndarray:
    """Start potential: Thomas-Fermi (Esposito fit), tail at least -1/r."""
    b = 0.8853 * Z ** (-1.0 / 3.0)
    t = r / b
    phi = 1.0 / (
        1
        + 0.02747 * t**0.5
        + 1.243 * t
        - 0.1486 * t**1.5
        + 0.2302 * t**2
        + 0.007298 * t**2.5
        + 0.006944 * t**3
    )
    return np.minimum(-Z * phi / r, -1.0 / r)


@dataclass
class AtomResult:
    Z: float
    config: str
    n_int: int
    h: float
    iterations: int
    residual: float
    eig: dict  # '1s' -> eps
    energies: dict  # Etot, Ekin, Ecoul, Eenuc, Exc
    r: np.ndarray
    V: np.ndarray  # converged Kohn-Sham potential
    n_x: np.ndarray  # radial density per unit x: 4 pi r^3 rho
    orbitals: dict  # '1s' -> P(r)


def _orbital_label(n, l):
    return f"{n}{L_LETTERS[l]}"


def _solve_orbitals(grid: LogGrid, V: np.ndarray, orbs):
    """Return {(n,l): (eps, z)} with z normalized so that r^2 y^2 = z^2 / h."""
    r, h = grid.r, grid.h
    out = {}
    by_l = {}
    for n, l, _f in orbs:
        by_l.setdefault(l, []).append(n)
    for l, ns in by_l.items():
        kmax = max(ns) - l
        d = (2.0 / h**2 + (l + 0.5) ** 2 + 2.0 * r**2 * V) / (2.0 * r**2)
        e = -1.0 / (2.0 * h**2 * r[:-1] * r[1:])
        w, z = eigh_tridiagonal(d, e, select="i", select_range=(0, kmax - 1), tol=1e-14)
        for n in ns:
            k = n - l - 1
            zk = z[:, k]
            # fix sign: P > 0 near the nucleus
            i0 = np.argmax(np.abs(zk) > 1e-8 * np.abs(zk).max())
            out[(n, l)] = (w[k], zk * np.sign(zk[i0]))
    return out


def _density_and_potential(grid: LogGrid, Z, orbs, sol):
    r, h = grid.r, grid.h
    n_x = np.zeros_like(r)
    for n, l, f in orbs:
        n_x += f * sol[(n, l)][1] ** 2 / h
    rho = n_x / (4.0 * np.pi * r**3)
    q = grid.cumulative(n_x)  # electrons inside r
    outer = grid.cumulative_from_end(n_x / r)
    VH = q / r + outer
    exc, vxc = lda_xc(rho)
    return n_x, rho, VH, exc, vxc


def solve_atom(
    Z: float,
    config: str,
    n_int: int = 2000,
    r_max: float = 60.0,
    tol: float = 1e-11,
    maxiter: int = 2000,
    mix: float = 0.3,
    anderson: int = 6,
    V0: np.ndarray | None = None,
    verbose: bool = False,
) -> AtomResult:
    orbs = parse_config(config)
    nelec = sum(f for _, _, f in orbs)
    if abs(nelec - Z) > 1e-12:
        raise ValueError(f"config has {nelec} electrons, Z = {Z}")
    grid = LogGrid(Z, n_int, r_max)
    r = grid.r
    Vin = thomas_fermi_potential(Z, r) if V0 is None else V0.copy()

    # Anderson (Pulay) mixing on the residual R = Vout - Vin, weighted by r
    hist_v, hist_r = [], []
    res = np.inf
    for it in range(1, maxiter + 1):
        sol = _solve_orbitals(grid, Vin, orbs)
        n_x, rho, VH, exc, vxc = _density_and_potential(grid, Z, orbs, sol)
        Vout = -Z / r + VH + vxc
        R = r * (Vout - Vin)
        res = np.max(np.abs(R))
        if verbose and (it % 20 == 0 or res < tol):
            print(f"  it {it:4d}  max|r dV| = {res:.3e}")
        if res < tol:
            break
        hist_v.append(r * Vin)
        hist_r.append(R)
        if len(hist_v) > anderson:
            hist_v.pop(0)
            hist_r.pop(0)
        u_in, u_res = hist_v[-1], hist_r[-1]
        if len(hist_v) > 1:
            dR = np.array([hist_r[-1] - hr for hr in hist_r[:-1]])
            dU = np.array([hist_v[-1] - hv for hv in hist_v[:-1]])
            G = dR @ dR.T
            tr = np.trace(G)
            if tr > 0.0:
                G += 1e-12 * tr * np.eye(len(G))
                c = np.linalg.solve(G, dR @ u_res)
                u_in = u_in - c @ dU
                u_res = u_res - c @ dR
        Vin = (u_in + mix * u_res) / r
    else:
        raise RuntimeError(f"Z={Z} SCF not converged: residual {res:.3e}")

    # energies from the last (Vin -> orbitals -> density) step
    sum_eps = sum(f * sol[(n, l)][0] for n, l, f in orbs)
    Eenuc = -Z * grid.integrate(n_x / r)
    Ecoul = 0.5 * grid.integrate(n_x * VH)
    Exc = grid.integrate(n_x * exc)
    Ekin = sum_eps - grid.integrate(n_x * Vin)
    Etot = Ekin + Ecoul + Eenuc + Exc
    eig = {_orbital_label(n, l): sol[(n, l)][0] for n, l, _ in orbs}
    P = {_orbital_label(n, l): sol[(n, l)][1] / np.sqrt(grid.h * r) for n, l, _ in orbs}  # P^2 = z^2/(h r)
    return AtomResult(
        Z,
        config,
        n_int,
        grid.h,
        it,
        res,
        eig,
        dict(Etot=Etot, Ekin=Ekin, Ecoul=Ecoul, Eenuc=Eenuc, Exc=Exc),
        r,
        Vin,
        n_x,
        P,
    )


def richardson(values: list[float]) -> float:
    """values at h, h/2[, h/4] (errors in even powers of h) -> extrapolated."""
    if len(values) == 1:
        return float(values[0])
    if len(values) == 2:
        return (4 * values[1] - values[0]) / 3
    if len(values) == 3:
        a, b, c = values
        r1 = (4 * b - a) / 3
        r2 = (4 * c - b) / 3
        return (16 * r2 - r1) / 15
    raise ValueError(f"richardson expects 1, 2, or 3 values (got {len(values)}).")


def solve_atom_extrapolated(Z, config, n_int=1500, levels=3, **kw):
    """Solve at n_int * 2^k intervals, k = 0..levels-1, and extrapolate."""
    runs = []
    for k in range(levels):
        res = solve_atom(Z, config, n_int=n_int * 2**k, **kw)
        runs.append(res)
    eig = {key: richardson([rr.eig[key] for rr in runs]) for key in runs[0].eig}
    en = {key: richardson([rr.energies[key] for rr in runs]) for key in runs[0].energies}
    return eig, en, runs
