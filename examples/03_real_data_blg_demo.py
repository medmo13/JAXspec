#!/usr/bin/env python3
"""Example 03 — Reproducible real-data BLG/SiC(0001) AB vs AA diagnostic demo at theta = 20.2 deg.

Demonstrates mt_zero="continuous" (eliminating the 2D vacuum/interlayer muffin-tin step) and
rad_convention="exact" on Razado-Colambo et al. (Sci. Rep. 8, 10190, 2018) Fig. 6 (C 1s, 326.1 eV)
using compact R = 6.0 A, lmax = 6 clusters for fast (< 30 s) execution.

Run:
    XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 \
        .venv/bin/python examples/03_real_data_blg_demo.py
"""
from __future__ import annotations

import os
import time
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import jax
import numpy as np
from scipy.interpolate import CubicSpline

from jaxspec import PEDSetup, UnifiedPED
from jaxspec.observables.geometry import theta_scan_eps_sets
from jaxspec.physics.atoms import solve_atom
from jaxspec.physics.phases import phase_shifts, radial_dipole_integrals, tl_from_delta
from jaxspec.physics.potential import BOHR, atomic_functions, build_cluster, interstitial_energy
from jaxspec.physics.xc import SigmaTable

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parents[1]
EXP_FILE = ROOT / "benchmarks" / "data" / "blg_razado2018_fig6.txt"
RY = 13.605693122994
KE_EV, V0_EV, IMFP, U_VAL = 326.1, 16.5, 10.007, 0.003
TH_EXT = 20.2
TH_INT = float(np.degrees(np.arcsin(np.sin(np.radians(TH_EXT)) * np.sqrt(KE_EV / (KE_EV + V0_EV)))))
A_GR, D_CC, D1_BUF, D2_BLG = 2.46, 2.46 / np.sqrt(3.0), 3.24, 3.48
CFG = {"C": (6, "1s2 2s2 2p2")}


def norm01(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, float)
    return (a - a.min()) / max(a.max() - a.min(), 1e-30)


def metrics01(ref: np.ndarray, sim: np.ndarray) -> tuple[float, float]:
    s, e = norm01(sim), norm01(ref)
    rq = float(np.sum((s - e) ** 2) / max(np.sum(s**2 + e**2), 1e-30))
    rr = float(np.corrcoef(s, e)[0, 1])
    return rq, rr


def fourier_eval(samples: np.ndarray, phi_eval: np.ndarray, period: float = 120.0) -> np.ndarray:
    N = len(samples)
    c = np.fft.rfft(samples)
    h = np.arange(len(c))
    w = np.where((h == 0) | (h == N // 2), 1.0, 2.0)
    ph = np.exp(2j * np.pi * np.outer(phi_eval / period, h))
    return np.real(ph @ (c * w)) / N


def make_graphene(z: float, shift_xy=(0.0, 0.0), n: int = 8) -> np.ndarray:
    a1 = np.array([A_GR, 0.0])
    a2 = np.array([0.5 * A_GR, 0.5 * A_GR * np.sqrt(3.0)])
    b = np.array([0.0, D_CC])
    pts = []
    for i in range(-n, n + 1):
        for j in range(-n, n + 1):
            r = i * a1 + j * a2 + np.array(shift_xy)
            pts.append([r[0], r[1], z])
            pts.append([r[0] + b[0], r[1] + b[1], z])
    return np.asarray(pts, float)


def build_stack_clusters(stack: str, radius: float = 6.0):
    g1 = make_graphene(0.0, (0.0, 0.0))
    gb = make_graphene(-D1_BUF, (0.0, 0.0))
    if stack == "ab":
        g2 = make_graphene(D2_BLG, (0.0, D_CC))
        ems = [np.array([0.0, D_CC, D2_BLG]), np.array([0.0, 2.0 * D_CC, D2_BLG]),
               np.array([0.0, D_CC, 0.0]), np.array([0.0, 0.0, 0.0])]
    else:
        g2 = make_graphene(D2_BLG, (0.0, 0.0))
        ems = [np.array([0.0, 0.0, D2_BLG]), np.array([0.0, D_CC, D2_BLG]),
               np.array([0.0, 0.0, 0.0]), np.array([0.0, D_CC, 0.0])]
    all_p = np.vstack([g2, g1, gb])
    z_top_abs = D2_BLG + 0.5
    out = []
    for em in ems:
        d = np.linalg.norm(all_p - em, axis=1)
        idx = np.where(d <= radius)[0]
        i0 = int(np.argmin(d))
        order = [i0] + [int(i) for i in idx if i != i0]
        out.append((all_p[order] - em, float(z_top_abs - em[2])))
    return out


def compute_c_phases(pos0: np.ndarray, lmax: int = 6):
    af = atomic_functions(*CFG["C"], n_int=2000)
    cl = build_cluster(pos0 / BOHR, np.full(len(pos0), 6.0), [af] * len(pos0), n_mc=40_000, seed=0)
    E_ry = (KE_EV + V0_EV) / RY
    ef, _ = interstitial_energy(cl, E_ry, xc="hl")
    sig = SigmaTable(E_ry, ef, n=120)
    kb = float(np.sqrt(E_ry))
    r_mt = float(cl.r_mt[0])
    rq = np.geomspace(1e-6, r_mt * 1.001, 220)
    v = cl.potential(0, rq, E_ry, sigma=sig, xc="hl", mt_zero="continuous")
    sp = CubicSpline(np.log(rq), rq * v)
    lo, hi = np.log(rq[0]), np.log(rq[-1])
    rv = lambda r: float(sp(float(np.clip(np.log(r), lo, hi))))
    deltas = phase_shifts(rv, r_mt, E_ry, kb, lmax, 6.0)
    c_atom = solve_atom(*CFG["C"], n_int=2000)
    _, r_p = radial_dipole_integrals(c_atom.r, c_atom.orbitals["1s"], rv, r_mt, E_ry, kb, 0, 6.0)
    return tl_from_delta(deltas), (0.0, float(r_p)), kb / BOHR


def main():
    t0 = time.perf_counter()
    raw = np.loadtxt(EXP_FILE)
    phi_exp, y_exp = raw[:, 0], raw[:, 4]  # col 4 == theta_ext = 20.2 deg
    phis = np.linspace(0.0, 120.0, 40, endpoint=False)
    tir = np.radians(TH_INT)
    dirs = np.array([[np.sin(tir) * np.cos(np.radians(p)), np.sin(tir) * np.sin(np.radians(p)), np.cos(tir)] for p in phis])
    pols = np.array([theta_scan_eps_sets([TH_EXT], phi_deg=float(p), th_light_deg=-45.0)[1][0, :1] for p in phis])
    gamma = 1.0 / (2.0 * IMFP)
    lmax = 6

    ab_clus = build_stack_clusters("ab", radius=6.0)
    aa_clus = build_stack_clusters("aa", radius=6.0)
    t_c, rad_t, k_mt = compute_c_phases(ab_clus[0][0], lmax=lmax)

    print(f"=== Example 03: BLG/SiC(0001) AB vs AA @ theta=20.2 deg (mt_zero='continuous', R=6 A, lmax={lmax}) ===")
    for label, clus in [("AB (Bernal)", ab_clus), ("AA (eclipsed)", aa_clus)]:
        I_sum = np.zeros(len(phis), float)
        for pos, ztr in clus:
            u = np.full(len(pos), U_VAL); u[0] = 0.0
            s = PEDSetup(pos=pos, lmax=np.full(len(pos), lmax, int), t=[t_c] * len(pos),
                         k=k_mt + 1j * gamma, li=0, rad=rad_t, dirs=dirs, pols=pols,
                         gamma=gamma, z_top=ztr, U=u, initl=0, rad_convention="exact")
            I_sum += UnifiedPED(s, solver="lu", damping="complex").forward()
        pred = fourier_eval(I_sum, phi_exp - 60.0)
        rq, rr = metrics01(y_exp, pred)
        print(f"  {label:14s}: R_quad_01 = {rq:.4f}, raw r = {rr:+.4f}  (4 emitters, nat~{len(clus[0][0])})")
    print(f"Done in {time.perf_counter() - t0:.2f}s (Razado-Colambo et al., Sci. Rep. 8, 10190, 2018)")


if __name__ == "__main__":
    main()
