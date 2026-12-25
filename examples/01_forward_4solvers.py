#!/usr/bin/env python3
"""Example 01 — Standalone Cu(001) cluster via from_ase() with 4-solver forward + AD grad parity.

Run:
    XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 \
        .venv/bin/python examples/01_forward_4solvers.py
"""
from __future__ import annotations

import os
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import jax
import jax.numpy as jnp
import numpy as np
from ase.build import fcc100
from scipy.interpolate import CubicSpline

from jaxspec import PEDSetup, UnifiedPED, from_ase
from jaxspec.algorithms import lu_gpu
from jaxspec.observables.geometry import theta_scan_eps_sets
from jaxspec.physics.atoms import solve_atom
from jaxspec.physics.phases import phase_shifts, radial_dipole_integrals, tl_from_delta
from jaxspec.physics.potential import BOHR, atomic_functions, build_cluster, interstitial_energy
from jaxspec.physics.xc import SigmaTable

jax.config.update("jax_enable_x64", True)

RY = 13.605693122994
CU_CFG = (29, "1s2 2s2 2p6 3s2 3p6 3d10 4s1")


def has_cuda() -> bool:
    try:
        return len(jax.devices("gpu")) > 0
    except RuntimeError:
        return False


def main():
    t0 = time.perf_counter()
    slab = fcc100("Cu", size=(5, 5, 5), a=3.615, vacuum=8.0)
    # Pick a centered subsurface emitter (second layer) inside a flat-top hemispherical cluster
    z_vals = np.unique(np.round(slab.get_positions()[:, 2], 4))
    layer2 = np.where(np.isclose(slab.get_positions()[:, 2], z_vals[-2], atol=0.05))[0]
    mid_xy = slab.get_positions()[layer2, :2].mean(axis=0)
    i_em = int(layer2[np.argmin(np.linalg.norm(slab.get_positions()[layer2, :2] - mid_xy, axis=1))])
    clu = from_ase(slab, emitter=i_em, radius=4.8, shape="hemisphere")
    pos = clu["pos"]
    nat = len(pos)

    # Standalone muffin-tin HL potential and Cu 2p -> s,d radial dipole integrals (no Fortran!)
    lmax = 3
    e_ev = 200.0
    E_ry = e_ev / RY
    af = atomic_functions(*CU_CFG, n_int=2000)
    mt = build_cluster(pos / BOHR, np.full(nat, 29.0), [af] * nat, n_mc=40_000, seed=0)
    ef, vcon = interstitial_energy(mt, E_ry, xalpha=0.0, xc="hl")
    sig = SigmaTable(E_ry, ef, n=120)
    kb = float(np.sqrt(max(E_ry - vcon, 1e-6)))
    r_mt = float(mt.r_mt[0])
    rq = np.geomspace(1e-6, r_mt * 1.001, 220)
    v = mt.potential(0, rq, E_ry, sigma=sig, xalpha=0.0, xc="hl")
    sp = CubicSpline(np.log(rq), rq * v)
    lo, hi = np.log(rq[0]), np.log(rq[-1])
    rv = lambda r: float(sp(float(np.clip(np.log(r), lo, hi))))
    deltas = phase_shifts(rv, r_mt, E_ry, kb, lmax, 29.0)
    t_cu = tl_from_delta(deltas)
    cu_atom = solve_atom(*CU_CFG, n_int=2000)
    r_s, r_d = radial_dipole_integrals(cu_atom.r, cu_atom.orbitals["2p"], rv, r_mt, E_ry, kb, 1, 29.0)

    gamma = 0.08
    dirs, pols = theta_scan_eps_sets(np.linspace(0.0, 60.0, 13), phi_deg=0.0, th_light_deg=-55.0)
    setup = PEDSetup(
        pos=pos,
        lmax=np.full(nat, lmax, int),
        t=[t_cu] * nat,
        k=kb / BOHR + 1j * gamma,
        li=1,
        rad=(float(r_s), float(r_d)),
        dirs=dirs,
        pols=pols,
        gamma=gamma,
        z_top=clu["z_top"] + 0.5,
        initl=2,
        rad_convention="exact",
    )

    solvers = ["lu", "gmres"]
    if has_cuda() and lu_gpu.lib_path().exists():
        solvers.append("gpu_lu")
    if has_cuda():
        solvers.append("gmres_gpu")

    loss = lambda I, _p: jnp.sum(I**2)
    ref_m = UnifiedPED(setup, solver="lu", damping="complex")
    I_ref = ref_m.forward()
    _, g_ref = ref_m.value_and_grad(loss, argnames=("pos",))(ref_m.params())
    g_ref_np = np.asarray(g_ref["pos"])

    print(f"=== Example 01: Standalone Cu(001) 4-Solver Parity (nat={nat}, n={ref_m.n}, lmax={lmax}) ===")
    print(f"  k_MT = {kb/BOHR:.4f} A^-1, R(2p->s,d) = ({r_s:.4f}, {r_d:.4f}), rad_convention='exact'")
    print(f"  {'Solver':10s} | {'rel_I vs lu':>12s} | {'rel_grad vs lu':>14s} | {'fwd+vg (s)':>10s}")
    print("  " + "-" * 56)
    for name in solvers:
        ts = time.perf_counter()
        m = UnifiedPED(setup, solver=name, damping="complex", tol=1e-11, restart=60, maxiter=15)
        I = m.forward()
        _, g = m.value_and_grad(loss, argnames=("pos",))(m.params())
        dt = time.perf_counter() - ts
        rel_I = float(np.max(np.abs(I - I_ref)) / np.max(I_ref))
        rel_g = float(np.max(np.abs(np.asarray(g["pos"]) - g_ref_np)) / np.max(np.abs(g_ref_np)))
        print(f"  {name:10s} | {rel_I:12.3e} | {rel_g:14.3e} | {dt:10.2f}")
    print(f"Done in {time.perf_counter() - t0:.2f}s (available solvers: {solvers})")


if __name__ == "__main__":
    main()
