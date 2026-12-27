"""Muffin-tin cluster potential from superposed free-atom quantities (Rydberg, bohr).

For atom i, the density and Coulomb potential inside its sphere are its own
atomic functions plus the spherical averages of all neighbours (Mattheiss):
    <f(|r - d|)>_sphere(r) = [F(d + r) - F(|d - r|)] / (2 r d),  F(s) = int_0^s f(t) t dt.
Muffin-tin radii: Norman radius R_N (sphere holding Z electrons of the
superposed density), then r_MT(i) = d_nn R_N(i) / (R_N(i) + R_N(nn)) for the
nearest neighbour nn (touching spheres; PHAGEN 'stdcrm' with zero overlap).
Exchange-correlation: real Hedin-Lundqvist Sigma(rs(r), E - E_F).
PHAGEN compatibility: PHAGEN's 'Coulomb' potential (COUL.POT, plot_vc) already
holds a Slater X-alpha term -6 alpha (3 rho / 8 pi)^(1/3) Ry with alpha = 0.707
(MOLPOT, FAC2), and HL is added on top of it. Pass xalpha=0.707 to reproduce it;
xalpha=0 gives the plain V_C + Sigma_HL.
Interstitial: volume averages of the superposed V_C and density over the part
of the outer sphere not covered by muffin tins (Monte Carlo, fixed seed).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline

from .atoms import solve_atom
from .xc import SigmaTable, fermi_level, vbh_xc

BOHR = 0.529177210903


@dataclass
class AtomicFunctions:
    """rho(r) [e/bohr^3] and V_C(r) [Ry] of a free atom, with the F integrals."""
    Z: float
    r: np.ndarray
    rho: np.ndarray
    vc: np.ndarray

    def __post_init__(self):
        lr = np.log(self.r)
        x = lr
        # int_0^s f t dt on the log grid: dt = t dx
        def cum(f):
            g = f * self.r**2
            c = np.concatenate([[0.0], np.cumsum(0.5 * (g[1:] + g[:-1]) * np.diff(x))])
            return c + g[0] / 2.0          # small-r tail ~ g(r0) / 2 (f t^2 ~ t^2 or t)
        self.F_rho = CubicSpline(lr, cum(self.rho))
        self.F_vc = CubicSpline(lr, cum(self.vc))
        self.s_rho = CubicSpline(lr, np.log(np.maximum(self.rho, 1e-300)))
        self.s_rvc = CubicSpline(lr, self.r * self.vc)
        self.rmax = self.r[-1]
        self.Fr_end = float(self.F_rho(lr[-1]))
        self.Fv_end = float(self.F_vc(lr[-1]))

    def F(self, which, s):
        s = np.asarray(s, float)
        out = np.zeros_like(s)
        inside = (s > self.r[0]) & (s < self.rmax)
        spl = self.F_rho if which == "rho" else self.F_vc
        out[inside] = spl(np.log(s[inside]))
        out[s >= self.rmax] = self.Fr_end if which == "rho" else self.Fv_end
        return out

    def own(self, which, r):
        r = np.asarray(r, float)
        lr = np.log(np.clip(r, self.r[0], self.rmax))
        if which == "rho":
            v = np.exp(self.s_rho(lr)); v[r > self.rmax] = 0.0
            return v
        v = self.s_rvc(lr) / r; v[r > self.rmax] = 0.0
        return v

    def avg(self, which, r, d):
        """Spherical average about the origin of f(|x - d|), |x| = r."""
        r = np.asarray(r, float)
        return (self.F(which, d + r) - self.F(which, np.abs(d - r))) / (2.0 * r * d)


def atomic_functions(Z: int, config: str, n_int=3000, r_max=60.0) -> AtomicFunctions:
    res = solve_atom(Z, config, n_int=n_int, r_max=r_max)
    r = res.r
    rho = res.n_x / (4 * np.pi * r**3)
    h = res.h
    q = h * (np.cumsum(res.n_x) - 0.5 * res.n_x)
    outer = h * (np.cumsum((res.n_x / r)[::-1])[::-1] - 0.5 * res.n_x / r)
    VH = q / r + outer
    vc = 2.0 * (-Z / r + VH)               # Hartree -> Rydberg
    return AtomicFunctions(Z, r, rho, vc)


@dataclass
class MTCluster:
    pos: np.ndarray            # [N, 3] bohr
    Z: np.ndarray              # [N]
    funcs: list                # AtomicFunctions per atom
    r_norman: np.ndarray | None
    r_mt: np.ndarray | None
    vc_int: float
    rs_int: float
    outer_center: np.ndarray | None
    outer_radius: float
    x13_int: float = 0.0       # interstitial average of (3 rho / 8 pi)^(1/3)

    def density(self, i, r):
        out = self.funcs[i].own("rho", r)
        for j in range(len(self.pos)):
            if j != i:
                out = out + self.funcs[j].avg("rho", r, np.linalg.norm(self.pos[j] - self.pos[i]))
        return out

    def coulomb(self, i, r):
        out = self.funcs[i].own("vc", r)
        for j in range(len(self.pos)):
            if j != i:
                out = out + self.funcs[j].avg("vc", r, np.linalg.norm(self.pos[j] - self.pos[i]))
        return out

    def potential(
        self,
        i,
        r,
        E,
        sigma: SigmaTable | None = None,
        xalpha=0.0,
        xc: str = "hl",
        mt_zero: str = "vcon",
    ):
        """V_i(r; E) = V_C + V_Xalpha + V_xc (Ry).

        Parameters
        ----------
        xc : {'hl', 'vbh'}
            Exchange-correlation potential ('hl' dynamic Hedin-Lundqvist or 'vbh' static von Barth-Hedin).
        mt_zero : {'vcon', 'continuous'}
            Muffin-tin zero convention. ``'vcon'`` (default) keeps the raw interstitial-offset potential;
            ``'continuous'`` subtracts ``V_i(R_mt)`` so ``V_i(R_mt) == 0`` continuously at the sphere boundary
            (eliminating artificial vacuum/interlayer-gap steps in 2D layered crystals).
        """
        if xc not in ("hl", "vbh"):
            raise ValueError(f"Unknown xc={xc!r}; expected 'hl' or 'vbh'.")
        if mt_zero not in ("vcon", "continuous"):
            raise ValueError(f"Unknown mt_zero={mt_zero!r}; expected 'vcon' or 'continuous'.")
        rho = self.density(i, r)
        rs = (3.0 / (4.0 * np.pi * rho)) ** (1.0 / 3.0)
        if xc == "vbh":
            vxc = vbh_xc(rs)
        else:
            if sigma is None:
                raise ValueError("sigma (SigmaTable) is required when xc='hl'.")
            vxc = sigma(rs)
        v = self.coulomb(i, r) + vxalpha(rho, xalpha) + vxc
        if mt_zero == "continuous":
            assert self.r_mt is not None
            r_mt = np.array([float(self.r_mt[i])], dtype=float)
            rho_mt = self.density(i, r_mt)
            rs_mt = (3.0 / (4.0 * np.pi * rho_mt)) ** (1.0 / 3.0)
            if xc == "vbh":
                vxc_mt = vbh_xc(rs_mt)
            else:
                assert sigma is not None
                vxc_mt = sigma(rs_mt)
            v_mt = self.coulomb(i, r_mt) + vxalpha(rho_mt, xalpha) + vxc_mt
            v = v - float(v_mt[0])
        return v


def vxalpha(rho, alpha):
    """Slater X-alpha exchange (Ry)."""
    return -6.0 * alpha * (3.0 * np.asarray(rho) / (8.0 * np.pi)) ** (1.0 / 3.0)


def build_cluster(pos_bohr, Z, funcs, n_mc=200_000, seed=0) -> MTCluster:
    pos = np.asarray(pos_bohr, float)
    N = len(pos)
    D = np.linalg.norm(pos[:, None] - pos[None], axis=2)
    np.fill_diagonal(D, np.inf)
    # Norman radii (extend past 6 bohr if needed for diffuse atoms)
    rN = np.zeros(N)
    rq = np.geomspace(1e-6, 12.0, 5000)
    cl_tmp = MTCluster(pos, Z, funcs, None, None, 0, 0, None, 0)
    for i in range(N):
        rho = cl_tmp.density(i, rq)
        g = 4 * np.pi * rq**2 * rho
        q = np.concatenate([[0.0], np.cumsum(0.5 * (g[1:] + g[:-1]) * np.diff(rq))])
        rN[i] = float(np.interp(Z[i], q, rq))
    if N == 1:
        rmt = rN.copy()
    else:
        nn = np.argmin(D, axis=1)
        dnn = D[np.arange(N), nn]
        rmt = dnn * rN / (rN + rN[nn])
    # outer sphere around the cluster
    c = pos.mean(axis=0)
    Rout = float(np.max(np.linalg.norm(pos - c, axis=1) + rmt))
    # interstitial averages (Monte Carlo inside the outer sphere, outside all MT spheres)
    rng = np.random.default_rng(seed)
    u = rng.normal(size=(n_mc, 3)); u /= np.linalg.norm(u, axis=1)[:, None]
    p = c + u * (Rout * rng.random(n_mc) ** (1 / 3))[:, None]
    dist = np.linalg.norm(p[:, None, :] - pos[None], axis=2)          # [n_mc, N]
    keep = np.all(dist > rmt[None], axis=1)
    if not np.any(keep):
        # Fallback: sample shell just outside outer muffin-tin radii
        p = c + u * (Rout * (1.0 + 0.05 * rng.random(min(n_mc, 1000))))[:, None]
        dist = np.linalg.norm(p[:, None, :] - pos[None], axis=2)
    else:
        dist = dist[keep]
    rho_t = sum(funcs[j].own("rho", dist[:, j]) for j in range(N))
    vc_t = sum(funcs[j].own("vc", dist[:, j]) for j in range(N))
    rho_int = float(np.mean(rho_t))
    vc_int = float(np.mean(vc_t))
    rs_int = (3.0 / (4.0 * np.pi * rho_int)) ** (1.0 / 3.0)
    x13 = float(np.mean((3.0 * rho_t / (8.0 * np.pi)) ** (1.0 / 3.0)))
    return MTCluster(pos, np.asarray(Z), funcs, rN, rmt, vc_int, rs_int, c, Rout, x13)


def interstitial_energy(cl: MTCluster, E: float, xalpha=0.0, xc: str = "hl"):
    """(E_F, V_con(E)) from the interstitial averages (``xc`` in ``('hl', 'vbh')``)."""
    if xc not in ("hl", "vbh"):
        raise ValueError(f"Unknown xc={xc!r}; expected 'hl' or 'vbh'.")
    v0 = cl.vc_int - 6.0 * xalpha * cl.x13_int
    ef = fermi_level(v0, cl.rs_int)
    if xc == "vbh":
        return ef, v0 + vbh_xc(cl.rs_int)
    from .xc import sigma_hl
    return ef, v0 + sigma_hl(cl.rs_int, E - ef)


def check_mt_step(cl: MTCluster, E: float, xalpha: float = 0.0, xc: str = "hl", atom_idx: int = 0,
                  threshold_ev: float = 5.0) -> dict:
    """Diagnose the muffin-tin boundary step ``V_i(R_mt) - V_con`` in eV.

    On 2D layered crystals or open surfaces, vacuum inside the Monte Carlo interstitial
    sphere can produce a large unphysical boundary step (e.g. ``-28.4 eV`` on graphene).
    Returns a dict with ``vcon_ev``, ``v_rmt_ev``, ``step_ev``, and ``recommend_continuous``.
    """
    ry_ev = 13.605693122994
    ef, vcon = interstitial_energy(cl, E, xalpha=xalpha, xc=xc)
    sig = None
    if xc == "hl":
        from .xc import SigmaTable
        sig = SigmaTable(E, ef, n=220)
    assert cl.r_mt is not None
    r_mt = np.array([float(cl.r_mt[atom_idx])], dtype=float)
    v_rmt = float(cl.potential(atom_idx, r_mt, E, sig, xalpha=xalpha, xc=xc, mt_zero="vcon")[0])
    step_ev = (v_rmt - float(vcon)) * ry_ev
    return {
        "vcon_ev": float(vcon) * ry_ev,
        "v_rmt_ev": v_rmt * ry_ev,
        "step_ev": step_ev,
        "recommend_continuous": bool(abs(step_ev) > threshold_ev),
    }
