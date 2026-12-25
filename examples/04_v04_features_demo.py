#!/usr/bin/env python3
"""Example 04 — Showcase of v0.4.x APIs on CPU (no external data or GPU required).

Demonstrates:
  - Koelling-Harmon scalar-relativistic phase shifts (relativistic=True)
  - Continuous MT-zero step check (check_mt_step)
  - Differentiable Snell refraction (snell_refract_jax) & spherical angular broadening
  - Reusable UnifiedPhD over energy scan using solver='gmres'
  - Per-atom steric pair_distance_prior & fisher_eigenspectrum
"""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")

import jax
import jax.numpy as jnp
import numpy as np
from scipy.interpolate import CubicSpline

from jaxspec import (
    PEDSetup,
    UnifiedPhD,
    check_mt_step,
    fisher_eigenspectrum,
    gaussian_angular_broaden,
    pair_distance_prior,
    snell_refract_jax,
)
from jaxspec.physics.phases import phase_shifts, tl_from_delta
from jaxspec.physics.potential import BOHR, atomic_functions, build_cluster, interstitial_energy
from jaxspec.physics.xc import SigmaTable

jax.config.update("jax_enable_x64", True)
RY = 13.605693122994


def main():
    pos = np.array([[0.0, 0.0, 0.0], [1.8, 0.0, 1.8], [-1.8, 0.0, 1.8]], dtype=float)
    Z = np.array([29, 29, 29], dtype=float)
    f_cu = atomic_functions(29, "1s2 2s2 2p6 3s2 3p6 3d10 4s1", n_int=1200)
    cl = build_cluster(pos / BOHR, Z, [f_cu] * 3, n_mc=5000, seed=0)

    E_ry = 150.0 / RY
    step = check_mt_step(cl, E_ry)
    ef, vcon = interstitial_energy(cl, E_ry, xc="hl")
    kb = float(np.sqrt(max(E_ry - vcon, 1e-6)))
    sigma = SigmaTable(E_ry, ef, n=120)
    rq = np.geomspace(1e-6, float(cl.r_mt[0]) * 1.001, 200)
    spl = CubicSpline(np.log(rq), rq * cl.potential(0, rq, E_ry, sigma, xc="hl", mt_zero="continuous"))
    rv = lambda r: float(spl(float(np.clip(np.log(r), np.log(rq[0]), np.log(rq[-1])))))
    d_nr = phase_shifts(rv, float(cl.r_mt[0]), E_ry, kb, 3, 29.0, relativistic=False)
    d_sr = phase_shifts(rv, float(cl.r_mt[0]), E_ry, kb, 3, 29.0, relativistic=True)

    dirs, trans = snell_refract_jax(np.radians([10.0, 30.0]), np.radians([0.0, 0.0]), 10.0, 150.0)
    pols = np.broadcast_to(np.array([[1.0, 0.0, 0.0]]), (2, 1, 3)).copy()
    tl0 = tl_from_delta(d_sr)
    setup = PEDSetup(
        pos=pos, lmax=np.full(3, 3, int), t=[tl0] * 3, k=kb / BOHR + 0.06j, li=0,
        rad=(0.0, 1.0), dirs=np.asarray(dirs), pols=pols, gamma=0.06, z_top=1.8,
        U=np.full(3, 0.005), initl=2, rad_convention="exact",
    )
    phd = UnifiedPhD(setup, [kb / BOHR, kb / BOHR + 0.3], [np.tile(tl0, (3, 1))] * 2, solver="gmres", imfp_base=8.0, tol=1e-9)
    chi = phd.chi(pos, 10.0, 1.0, 0.005)
    gp, gv, gs, gu = phd.pullback(pos, 10.0, 1.0, 0.005, chi)

    I_2d = jnp.ones((4, 8))
    I_br = gaussian_angular_broaden(I_2d, np.array([0.0, 20.0, 40.0, 60.0]), np.linspace(0.0, 315.0, 8), 5.0)
    prior = float(pair_distance_prior(jnp.asarray(pos), jnp.asarray(pos)))
    spec = fisher_eigenspectrum(np.eye(3, 2), 0.1)

    print("=== Example 04: JAXspec v0.4.1 Feature Demo ===")
    print(f"  MT step = {step['step_ev']:+.2f} eV | Cu d0 NR={d_nr[0]:+.4f} -> SR={d_sr[0]:+.4f} rad")
    print(f"  UnifiedPhD (gmres) chi shape = {chi.shape}, ||g_pos|| = {np.linalg.norm(gp):.3e}, g_v0 = {gv:+.3e}")
    print(f"  broaden(const=1) err = {float(jnp.max(jnp.abs(I_br - 1.0))):.2e} | prior = {prior:.2e} | eff_rank = {spec['eff_rank']}")


if __name__ == "__main__":
    main()
