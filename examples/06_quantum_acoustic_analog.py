"""Example 06: 1-to-1 Quantum Cu (10 eV) <-> 500 kHz Water-Tank Acoustic Analog.

Demonstrates that replacing atomic partial-wave scattering coefficients ``t_l``
with a matched penetrable fluid-sphere Mie coefficient (``penetrable_sphere_tmatrix``)
while preserving the dimensionless product ``k * R`` maps a 3D copper cluster
directly onto a macroscopic 500 kHz water-tank acoustic array obeying the exact
same multiple-scattering operator ``(I - T G_0) X = B``.

Run:
    uv run python examples/06_quantum_acoustic_analog.py
"""

from __future__ import annotations

import jax
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize

from jaxspec.observables.acoustic import (
    AcousticArray,
    penetrable_sphere_tmatrix,
    unit_hemisphere_grid,
)
from jaxspec.physics.phases import phase_shifts, tl_from_delta
from jaxspec.physics.potential import BOHR, atomic_functions, build_cluster, interstitial_energy
from jaxspec.physics.xc import SigmaTable

jax.config.update("jax_enable_x64", True)

RY_EV = 13.605693122994
C_WATER = 1480.0
RHO_WATER = 1000.0
FREQ_HZ = 500e3
CU_CFG = (29, "1s2 2s2 2p6 3s2 3p6 3d10 4s1")


def _fcc_shell(a_ang: float = 3.615) -> np.ndarray:
    """13-atom bulk-density fcc nearest-neighbor shell (center + 12 NN)."""
    h = 0.5 * a_ang
    pts = [[0.0, 0.0, 0.0]]
    for s1 in (-h, h):
        for s2 in (-h, h):
            pts.extend([[s1, s2, 0.0], [s1, 0.0, s2], [0.0, s1, s2]])
    return np.asarray(pts, dtype=float)


def compute_cu_tmatrix(e_int_ev: float = 10.0, lmax: int = 5) -> tuple[np.ndarray, float]:
    """Compute standalone Cu muffin-tin partial-wave t_l at internal energy E_int."""
    pos_a = _fcc_shell()
    af = atomic_functions(*CU_CFG, n_int=1600)
    mt = build_cluster(pos_a / BOHR, np.full(len(pos_a), 29.0), [af] * len(pos_a), n_mc=40_000, seed=0)

    e_int_ry = e_int_ev / RY_EV
    vcon = -0.7
    ef = 0.0
    for _ in range(4):
        e_ry = e_int_ry + vcon
        ef, vcon_new = interstitial_energy(mt, e_ry, xalpha=0.0, xc="hl")
        if abs(vcon_new - vcon) < 1e-6:
            vcon = vcon_new
            break
        vcon = vcon_new

    e_ry = e_int_ry + vcon
    sig = SigmaTable(e_ry, ef, n=100)
    kb = float(np.sqrt(max(e_ry - vcon, 1e-9)))
    r_mt = float(mt.r_mt[0])
    rq = np.geomspace(1e-6, r_mt * 1.001, 220)
    v = mt.potential(0, rq, e_ry, sigma=sig, xalpha=0.0, xc="hl")
    sp = CubicSpline(np.log(rq), rq * v)
    lo, hi = np.log(rq[0]), np.log(rq[-1])

    def rv(r: float) -> float:
        return float(sp(float(np.clip(np.log(r), lo, hi))))

    deltas = phase_shifts(rv, r_mt, e_ry, kb, lmax, 29.0, relativistic=False)
    return tl_from_delta(deltas), kb / BOHR


def fit_penetrable_sphere(t_target: np.ndarray) -> tuple[float, float, float, float, np.ndarray]:
    """Fit (n_index, rho_ratio, ka) of a fluid sphere to match atomic t_l."""
    lmax = len(t_target) - 1
    ell = np.arange(lmax + 1)
    weights = 2.0 * ell + 1.0
    denom = float(np.sum(weights * np.abs(t_target) ** 2))

    def obj(x: np.ndarray) -> float:
        n_idx, rho_r, ka = float(x[0]), float(x[1]), float(x[2])
        if not (0.5 <= n_idx <= 3.0 and 0.2 <= rho_r <= 3.0 and 0.4 <= ka <= 4.5):
            return 10.0
        t_ac = penetrable_sphere_tmatrix(ka, n_idx * ka, rho_r, lmax)
        return float(np.sqrt(np.sum(weights * np.abs(t_ac - t_target) ** 2) / max(denom, 1e-30)))

    best = (np.inf, np.array([1.05, 0.65, 2.6]))
    for n_idx in np.linspace(1.0, 1.8, 7):
        for rho_r in np.linspace(0.4, 1.6, 7):
            for ka in np.linspace(1.2, 3.6, 9):
                val = obj(np.array([n_idx, rho_r, ka]))
                if val < best[0]:
                    best = (val, np.array([n_idx, rho_r, ka]))

    res = minimize(obj, best[1], method="Nelder-Mead", options={"maxiter": 300, "xatol": 1e-4, "fatol": 1e-5})
    n_idx, rho_r, ka = float(res.x[0]), float(res.x[1]), float(res.x[2])
    t_ac = penetrable_sphere_tmatrix(ka, n_idx * ka, rho_r, lmax)
    return n_idx, rho_r, ka, float(res.fun), t_ac


def main() -> None:
    t_cu, k_cu_ang = compute_cu_tmatrix(e_int_ev=10.0, lmax=5)
    n_idx, rho_r, ka, err_t, t_ac = fit_penetrable_sphere(t_cu)

    k_water_mm = 2.0 * np.pi * FREQ_HZ / C_WATER * 1e-3
    mm_per_ang = k_cu_ang / k_water_mm
    bead_diam_mm = 2.0 * ka / k_water_mm

    print(f"Cu (10 eV) k = {k_cu_ang:.4f} A^-1 | |t_l| = {np.round(np.abs(t_cu), 4)}")
    print(
        f"Matched water sphere: c_s = {C_WATER / n_idx:.1f} m/s (n = {n_idx:.3f}), "
        f"rho_s = {RHO_WATER * rho_r:.1f} kg/m^3, ka = {ka:.3f} (D = {bead_diam_mm:.2f} mm @ 500 kHz)"
    )
    print(
        f"Scale factor: 1 A (Cu) = {mm_per_ang:.3f} mm (water @ 500 kHz) | weighted t_l err = {100 * err_t:.1f}%"
    )

    # Shared 12-scatterer ring + cap cluster scaled identically via k * R
    angles = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)
    ring_ang = np.column_stack([6.5 * np.cos(angles), 6.5 * np.sin(angles), np.full(8, 3.2)])
    cap_ang = np.column_stack(
        [4.2 * np.cos(angles[:4] + 0.4), 4.2 * np.sin(angles[:4] + 0.4), np.full(4, 6.2)]
    )
    pos_ang = np.vstack([ring_ang, cap_ang])
    pos_mm = pos_ang * mm_per_ang

    dirs, _, _ = unit_hemisphere_grid(n_theta=24, n_phi=48, theta_min_deg=2.0, theta_max_deg=72.0)
    I_cu = AcousticArray(len(pos_ang), k_cu_ang, t_cu, dirs).intensity_ratio(pos_ang)
    I_ac = AcousticArray(len(pos_mm), k_water_mm, t_ac, dirs).intensity_ratio(pos_mm)

    r_par = float(np.corrcoef(I_cu, I_ac)[0, 1])
    rel_l2 = float(np.linalg.norm(I_ac - I_cu) / np.linalg.norm(I_cu))
    print(
        f"2D upper-hemisphere parity (same scaled 3D geometry): r = {r_par:+.4f}, rel_L2 = {100 * rel_l2:.2f}%"
    )


if __name__ == "__main__":
    main()
