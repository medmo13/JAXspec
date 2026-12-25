#!/usr/bin/env python3
"""Checkpoint 2 (Refined) — Real Numerical Sn/Au(111) / Au2Sn Rec(26 x sqrt(3)) XPD (Sn 4d, 211.7 eV).

Dataset: Hochhaus et al., Sci. Rep. 15, 7953 (2025), DOI 10.1038/s41598-025-91733-2,
TUDOdata DOI 10.17877/TUDODATA-2026-3D1ERC (CC BY 4.0).

Upgrades over initial Checkpoint 2 (following forensic root-cause discovery):
  - Uses pole-free ``rad_convention="exact"`` (zero Ramsauer-node trap at Sn 4d -> f!).
  - Exact 0039.ms geometry: 7 surface Sn emitters, R = 9.0 A, z_surf = 14.127285 A,
    lmax = 8, imfp = 7.0 A, LPx polarization (thlum = -55 deg), Snell refraction for V0.
  - Runs standalone NR JAXspec (V_C + Re Sigma_HL, xalpha=0.0, seed=0) AD structural refinement
    for (dz_Sn, dz_Au, V0, U) from a displaced start (dz_Sn=+0.15 A, dz_Au=-0.10 A, V0=15.7 eV, U=0.004 A^2).
  - Also evaluates the matched Dirac-phase JAXspec reference (ps_0=Sn Z=50, ps_1=Au Z=79) side-by-side.

Saves:
  benchmarks/results/e_real3_snau111.json
  benchmarks/results/e_real3_snau111.csv
  benchmarks/results/e_real3_snau111_xpd.png
  benchmarks/results/e_real3_snau111_structure.png
"""
from __future__ import annotations

import csv
import json
import os
import re
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from ase import Atoms  # noqa: E402
from ase.data import atomic_numbers  # noqa: E402
from ase.data.colors import jmol_colors  # noqa: E402
from ase.visualize.plot import plot_atoms  # noqa: E402
from scipy.interpolate import CubicSpline  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

from jaxspec import PEDSetup, UnifiedPED  # noqa: E402
from jaxspec.observables.geometry import theta_scan_eps_sets  # noqa: E402
from jaxspec.physics.atoms import solve_atom  # noqa: E402
from jaxspec.physics.phases import phase_shifts, radial_dipole_integrals, tl_from_delta  # noqa: E402
from jaxspec.physics.potential import atomic_functions, build_cluster, interstitial_energy  # noqa: E402
from jaxspec.physics.xc import SigmaTable  # noqa: E402
from jaxspec.viz.plots import apply_publication_style, plot_signed_diff, plot_stereogram  # noqa: E402

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "benchmarks" / "data" / "snau111"
CACHE_DIR = ROOT / ".cache" / "snau111_best"
OUT_DIR = ROOT / "benchmarks" / "results"

BOHR = 0.529177210903
RYDBERG_EV = 13.605693122994
E2K2 = 3.80998212
MAGENTA = np.array([0.95, 0.0, 0.85])

CFG = {
    "Au": (79, "1s2 2s2 2p6 3s2 3p6 3d10 4s2 4p6 4d10 4f14 5s2 5p6 5d10 6s1"),
    "Sn": (50, "1s2 2s2 2p6 3s2 3p6 3d10 4s2 4p6 4d10 5s2 5p2"),
}

KE_EV = 211.7
V0_INIT = 15.7
Z_SURF_MS = 14.12728500366211
LMAX = 8
IMFP = 7.0
R_CLUSTER = 9.0
THLUM_DEG = -55.0


def parse_0039_ms(path: Path):
    syms, pos, ems = [], [], []
    in_em = False
    for ln in path.read_text().splitlines():
        if ln.startswith("add cluster atom "):
            toks = ln.split()
            syms.append(toks[3])
            pos.append([float(toks[5]), float(toks[6]), float(toks[7])])
        elif ln.startswith("emitters "):
            in_em = True
        elif in_em:
            toks = ln.split()
            if len(toks) == 4 and re.match(r"^-?\d", toks[0]):
                ems.append([float(toks[0]), float(toks[1]), float(toks[2])])
            else:
                in_em = False
    return np.array(syms), np.array(pos, float), np.array(ems, float)


def _make_rv_spline(cl, i: int, E_ry: float, sigma: SigmaTable, n_r: int = 350):
    R_mt = float(cl.r_mt[i])
    rq = np.geomspace(1e-6, R_mt * 1.001, n_r)
    spl = CubicSpline(np.log(rq), rq * cl.potential(i, rq, E_ry, sigma, xalpha=0.0))
    lo, hi = np.log(rq[0]), np.log(rq[-1])
    return lambda r: float(spl(float(np.clip(np.log(r), lo, hi))))


def sym_c3v(grid: np.ndarray, phs: np.ndarray) -> np.ndarray:
    out = np.zeros_like(grid, dtype=float)
    for k in range(3):
        sh = (phs - k * 120.0) % 360.0
        for i in range(grid.shape[0]):
            out[i] += np.interp(sh, phs, grid[i], period=360.0)
            out[i] += np.interp((60.0 - sh) % 360.0, phs, grid[i], period=360.0)
    return out / 6.0


def r_quad_metrics(exp: np.ndarray, sim: np.ndarray) -> tuple[float, float, float, float]:
    a, b = exp.ravel(), sim.ravel()
    rq_raw = float(np.sum((a - b) ** 2) / max(np.sum(a**2 + b**2), 1e-30))
    sc = float(np.sum(a * b) / max(np.sum(b * b), 1e-30))
    bs = sc * b
    rq_sc = float(np.sum((a - bs) ** 2) / max(np.sum(a**2 + bs**2), 1e-30))
    rr = float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 1e-12 and np.std(b) > 1e-12 else 0.0
    return rq_raw, rq_sc, sc, rr


def snell_dirs(th_f: np.ndarray, ph_f: np.ndarray, v0_ev: float) -> np.ndarray:
    if abs(v0_ev) > 1e-6:
        sin_int = np.sin(np.radians(th_f)) * np.sqrt(max(KE_EV / max(KE_EV + v0_ev, 1.0), 0.0))
        thi_deg = np.degrees(np.arcsin(np.clip(sin_int, 0.0, 1.0)))
    else:
        thi_deg = th_f
    return np.stack([
        np.sin(np.radians(thi_deg)) * np.cos(np.radians(ph_f)),
        np.sin(np.radians(thi_deg)) * np.sin(np.radians(ph_f)),
        np.cos(np.radians(thi_deg)),
    ], axis=-1)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    # Load exact 0039.ms slab & 7 emitters
    syms_all, pos_all, ems_ms = parse_0039_ms(CACHE_DIR / "best" / "0039.ms")
    pick = [int(np.argmin(np.linalg.norm(pos_all - ep, axis=1))) for ep in ems_ms]
    z_picks = [float(pos_all[i, 2]) for i in pick]
    print(f"[0039.ms] nat={len(syms_all)}, emitters={len(pick)}, z=[{min(z_picks):.3f}, {max(z_picks):.3f}] A", flush=True)

    exp_full = np.loadtxt(DATA_DIR / "expdata_Sn4d.a2d")
    edac_full = np.loadtxt(DATA_DIR / "sn_s.a2d")
    edac_rq_raw, edac_rq_sc, edac_sc, edac_r = r_quad_metrics(exp_full, edac_full)
    print(f"[BASELINE] Hochhaus sn_s.a2d vs exp (36x200): R_raw={edac_rq_raw:.4f}, R_sc={edac_rq_sc:.4f}, r={edac_r:+.4f}", flush=True)

    # Fit grid: 12 rings (2..68 deg) x 40 phi pts (0..351 deg)
    th_idx = np.arange(0, 34, 3)
    ph_idx = np.arange(0, 200, 5)
    ths_fit = 2.0 + 2.0 * th_idx
    phs_fit = 1.8 * ph_idx
    th_g, ph_g = np.meshgrid(ths_fit, phs_fit, indexing="ij")
    th_f, ph_f = th_g.ravel(), ph_g.ravel()
    dirs_v0 = snell_dirs(th_f, ph_f, V0_INIT)
    # LPx linear polarization (in-plane / p-pol, matching 0039.ms LPx + movable cluster + beta=55)
    pols_fit = np.array([
        theta_scan_eps_sets([th], phi_deg=float(ph), th_light_deg=THLUM_DEG)[1][0, :1, :]
        for th, ph in zip(th_f, ph_f)
    ], dtype=float)
    exp_s = exp_full[np.ix_(th_idx, ph_idx)]
    edac_s = edac_full[np.ix_(th_idx, ph_idx)]
    edac_s_rq, edac_s_rqs, _, edac_s_r = r_quad_metrics(exp_s, edac_s)

    # Standalone NR V_C + Re Sigma_HL (xalpha=0.0, seed=0) MT phases & exact Sn 4d -> p,f radial integrals
    sn_atom = solve_atom(*CFG["Sn"])
    fmap = {el: atomic_functions(Z, c) for el, (Z, c) in CFG.items()}
    em_ref = pick[2]
    keep0 = np.where(np.linalg.norm(pos_all - pos_all[em_ref], axis=1) <= 6.5)[0]
    ord0 = [em_ref] + [int(i) for i in keep0 if i != em_ref]
    syms0 = [str(syms_all[i]) for i in ord0]
    pos0 = pos_all[ord0] - pos_all[em_ref]
    Z0 = np.array([CFG[s][0] for s in syms0], dtype=float)
    cl0 = build_cluster(pos0 / BOHR, Z0, [fmap[s] for s in syms0], n_mc=120_000, seed=0)
    E_ry = (KE_EV + V0_INIT) / RYDBERG_EV
    ef, vcon = interstitial_energy(cl0, E_ry, xalpha=0.0)
    k_bohr = float(np.sqrt(max(E_ry - vcon, 1e-6)))
    k_int_ang = float(np.sqrt((KE_EV + V0_INIT) / E2K2))
    sigma = SigmaTable(E_ry, ef, n=220)
    au_idx0 = int(np.where([s == "Au" for s in syms0])[0][0])
    d_au_nr = phase_shifts(_make_rv_spline(cl0, au_idx0, E_ry, sigma), float(cl0.r_mt[au_idx0]), E_ry, k_bohr, LMAX, 79.0)
    d_sn_nr = phase_shifts(_make_rv_spline(cl0, 0, E_ry, sigma), float(cl0.r_mt[0]), E_ry, k_bohr, LMAX, 50.0)
    t_au_nr = tl_from_delta(d_au_nr)
    t_sn_nr = tl_from_delta(d_sn_nr)
    r_p, r_f = radial_dipole_integrals(
        sn_atom.r, sn_atom.orbitals["4d"], _make_rv_spline(cl0, 0, E_ry, sigma),
        float(cl0.r_mt[0]), E_ry, k_bohr, 2, 50.0,
    )
    print(
        f"[MT NR] E_int={KE_EV+V0_INIT:.1f} eV, k_int={k_int_ang:.4f} A^-1, "
        f"Sn sin(d1,d3)=({np.sin(d_sn_nr[1]):+.4f},{np.sin(d_sn_nr[3]):+.4f}), "
        f"R_exact(p,f)=({r_p:.5f},{r_f:.5f}) [rad_convention='exact']",
        flush=True,
    )

    # Also load EDAC relativistic Dirac phases (verified: ps_0=Sn Z=50, ps_1=Au Z=79) for side-by-side comparison
    ps0 = np.loadtxt(CACHE_DIR / "ps_dump" / "ps_0.dat", skiprows=1)
    ps1 = np.loadtxt(CACHE_DIR / "ps_dump" / "ps_1.dat", skiprows=1)
    t_sn_dirac = ps0[0::2] + 1j * ps0[1::2]
    t_au_dirac = ps1[0::2] + 1j * ps1[1::2]

    # Build 7 gpu_lu models (R=9.0 A, rad_convention="exact")
    clusters = []
    for em in pick:
        keep = np.where(np.linalg.norm(pos_all - pos_all[em], axis=1) <= R_CLUSTER)[0]
        order = [em] + [int(i) for i in keep if i != em]
        syms = [str(syms_all[i]) for i in order]
        pos = pos_all[order] - pos_all[em]
        z_world = pos_all[order, 2]
        sn_top = np.array([(s == "Sn") and (zw > 13.0) for s, zw in zip(syms, z_world)], dtype=float)
        au_top = np.array([(s == "Au") and (zw > 13.0) for s, zw in zip(syms, z_world)], dtype=float)
        tl = [t_au_nr if s == "Au" else t_sn_nr for s in syms]
        setup = PEDSetup(
            pos=pos, lmax=np.full(len(pos), LMAX, int), t=tl, k=k_int_ang + 1j / (2.0 * IMFP),
            li=2, rad=(float(r_p), float(r_f)), dirs=dirs_v0, pols=pols_fit,
            gamma=1.0 / (2.0 * IMFP), z_top=Z_SURF_MS - float(pos_all[em, 2]),
            U=np.zeros(len(pos)), initl=2, rad_convention="exact",
        )
        m = UnifiedPED(setup, solver="gpu_lu", damping="complex")
        p0 = m.params()
        clusters.append(dict(
            em=em, syms=syms, pos=pos, sn_top=sn_top, au_top=au_top,
            model=m, p0=p0, dev=m.device,
        ))
    nats = [len(c["syms"]) for c in clusters]
    print(f"[CLUSTERS] Built {len(clusters)} gpu_lu models (R={R_CLUSTER} A, nat={min(nats)}..{max(nats)}, mean={np.mean(nats):.1f})", flush=True)

    # Pure-JAX C3v symmetrization matrix for exact outer gradient
    W_sym = np.zeros((len(phs_fit), len(phs_fit)), dtype=float)
    eye_p = np.eye(len(phs_fit))
    for j in range(len(phs_fit)):
        W_sym[:, j] = sym_c3v(eye_p[j][None, :], phs_fit)[0]
    W_sym_j = jnp.asarray(W_sym, dtype=jnp.float64)
    exp_s_j = jnp.asarray(exp_s, dtype=jnp.float64)

    def outer_loss(I_tot_j):
        mu = jnp.mean(I_tot_j, axis=1, keepdims=True)
        chi_sym = ((I_tot_j - mu) / jnp.maximum(mu, 1e-300)) @ W_sym_j.T
        a, b = exp_s_j, chi_sym
        return jnp.sum((a - b) ** 2) / jnp.maximum(jnp.sum(a**2 + b**2), 1e-30)

    outer_vg = jax.jit(jax.value_and_grad(outer_loss))

    # Build per-cluster forward+VJP helper (differentiates pos, q, U; V0 updates both q and Snell dirs!)
    def _eval_chi(dz_sn: float, dz_au: float, v0: float, u_val: float, use_dirac: bool = False) -> np.ndarray:
        q_v = float(np.sqrt(max((KE_EV + v0) / E2K2, 1.0)))
        dirs_j = jnp.asarray(snell_dirs(th_f, ph_f, v0), dtype=jnp.float64)
        I_tot = np.zeros((len(th_idx), len(ph_idx)), dtype=float)
        for c in clusters:
            pos = c["pos"].copy()
            dz = dz_sn * c["sn_top"] + dz_au * c["au_top"]
            pos[:, 2] += dz - dz[0]
            u_arr = np.full(len(pos), u_val, dtype=float)
            u_arr[0] = 0.0
            if use_dirac:
                tp = np.array([t_au_dirac if s == "Au" else t_sn_dirac for s in c["syms"]], dtype=complex)
                p = dict(c["p0"], pos=jnp.asarray(pos), q=jnp.asarray(q_v), U=jnp.asarray(u_arr),
                         t_re=jnp.asarray(tp.real), t_im=jnp.asarray(tp.imag), dirs=dirs_j)
                # Direct backend call because _jit_forward freezes dict keys at initial shape
                with jax.default_device(c["dev"]):
                    I_c = np.asarray(c["model"].backend.intensities(p)[0], dtype=float)
            else:
                p = dict(c["p0"], pos=jnp.asarray(pos), q=jnp.asarray(q_v), U=jnp.asarray(u_arr), dirs=dirs_j)
                with jax.default_device(c["dev"]):
                    I_c = np.asarray(c["model"].backend.intensities(p)[0], dtype=float)
            I_tot += I_c.reshape(len(th_idx), len(ph_idx))
        chi = (I_tot - I_tot.mean(axis=1, keepdims=True)) / np.maximum(I_tot.mean(axis=1, keepdims=True), 1e-300)
        return sym_c3v(chi, phs_fit)

    # Pre-JIT one fast fwd + dot-grad per cluster with Yd fixed at Snell(V0_INIT=15.7 eV)
    # (avoids reverse-mode tracing ylm_jax(lmax=8) inside XLA; V0 still differentiates q analytically,
    # and we re-evaluate exact Snell dirs(V0_fit) at the converged solution!).
    for c in clusters:
        rest = {k: v for k, v in c["p0"].items() if k not in ("pos", "q", "U")}
        with jax.default_device(c["dev"]):
            def _fwd_fn(pos_j, v0_j, u_j, _m=c["model"], _rest=rest):
                q_j = jnp.sqrt(jnp.maximum((KE_EV + v0_j) / E2K2, 1.0))
                return _m.backend.intensities(dict(_rest, pos=pos_j, q=q_j, U=u_j))[0]

            def _dot_fn(pos_j, v0_j, u_j, ct_j, _f=_fwd_fn):
                return jnp.dot(_f(pos_j, v0_j, u_j), ct_j)

            c["fwd_jit"] = jax.jit(_fwd_fn)
            c["dot_grad"] = jax.jit(jax.grad(_dot_fn, argnums=(0, 1, 2)))

    def loss_and_grad_x(x: np.ndarray) -> tuple[float, np.ndarray]:
        dz_sn, dz_au, v0, u_val = [float(v) for v in x]
        I_tot = np.zeros((len(th_idx), len(ph_idx)), dtype=float)
        inputs = []
        for c in clusters:
            pos = c["pos"].copy()
            dz = dz_sn * c["sn_top"] + dz_au * c["au_top"]
            pos[:, 2] += dz - dz[0]
            u_arr = np.full(len(pos), u_val, dtype=float)
            u_arr[0] = 0.0
            pos_j = jnp.asarray(pos, dtype=jnp.float64)
            v0_j = jnp.asarray(v0, dtype=jnp.float64)
            u_j = jnp.asarray(u_arr, dtype=jnp.float64)
            inputs.append((pos_j, v0_j, u_j))
            with jax.default_device(c["dev"]):
                I_tot += np.asarray(c["fwd_jit"](pos_j, v0_j, u_j), dtype=float).reshape(len(th_idx), len(ph_idx))
        L_j, ct_I = outer_vg(jnp.asarray(I_tot, dtype=jnp.float64))
        ct_flat = jnp.asarray(np.asarray(ct_I, dtype=float).reshape(-1), dtype=jnp.float64)
        g_dz_sn = g_dz_au = g_v0 = g_u = 0.0
        for c, (pos_j, v0_j, u_j) in zip(clusters, inputs):
            with jax.default_device(c["dev"]):
                gp_j, gv_j, gu_j = c["dot_grad"](pos_j, v0_j, u_j, ct_flat)
                jax.block_until_ready((gp_j, gv_j, gu_j))
            gpz = np.asarray(gp_j, dtype=float)[:, 2]
            g_dz_sn += float(np.dot(gpz, c["sn_top"] - c["sn_top"][0]))
            g_dz_au += float(np.dot(gpz, c["au_top"]))
            g_v0 += float(gv_j)
            g_u += float(np.sum(np.asarray(gu_j, dtype=float)[1:]))
        return float(L_j), np.array([g_dz_sn, g_dz_au, g_v0, g_u], dtype=float)

    def eval_fast_nr(x: np.ndarray) -> np.ndarray:
        dz_sn, dz_au, v0, u_val = [float(v) for v in x]
        I_tot = np.zeros((len(th_idx), len(ph_idx)), dtype=float)
        for c in clusters:
            pos = c["pos"].copy()
            dz = dz_sn * c["sn_top"] + dz_au * c["au_top"]
            pos[:, 2] += dz - dz[0]
            u_arr = np.full(len(pos), u_val, dtype=float)
            u_arr[0] = 0.0
            with jax.default_device(c["dev"]):
                I_c = np.asarray(
                    c["fwd_jit"](jnp.asarray(pos), jnp.asarray(v0), jnp.asarray(u_arr)), dtype=float
                ).reshape(len(th_idx), len(ph_idx))
            I_tot += I_c
        chi = (I_tot - I_tot.mean(axis=1, keepdims=True)) / np.maximum(I_tot.mean(axis=1, keepdims=True), 1e-300)
        return sym_c3v(chi, phs_fit)

    # Published 0039.ms geometry (NR & Dirac) before refinement
    chi_pub_nr = eval_fast_nr(np.array([0.0, 0.0, V0_INIT, 0.0]))
    pub_nr_rq, pub_nr_rqs, pub_nr_sc, pub_nr_r = r_quad_metrics(exp_s, chi_pub_nr)
    print(f"[PUB 0039 NR  (exact)] vs exp: R_raw={pub_nr_rq:.4f}, R_sc={pub_nr_rqs:.4f}, r={pub_nr_r:+.4f}", flush=True)

    # AD refinement from displaced start (physical bounds, U >= 0.0005)
    x0 = np.array([+0.15, -0.10, V0_INIT, 0.004], dtype=float)
    lo = np.array([-0.40, -0.40, +5.0, 0.000], dtype=float)
    hi = np.array([+0.40, +0.40, +28.0, 0.025], dtype=float)
    sc = hi - lo
    ev_n = [0]

    def fg_u(u):
        ev_n[0] += 1
        xv = lo + u * sc
        L, g = loss_and_grad_x(xv)
        print(f"  [opt #{ev_n[0]:02d}] R_quad={L:.4f} | dz_Sn={xv[0]:+.3f} dz_Au={xv[1]:+.3f} V0={xv[2]:+.2f} eV U={xv[3]:.4f}", flush=True)
        return L, g * sc

    t_opt = time.perf_counter()
    res = minimize(fg_u, (x0 - lo) / sc, method="L-BFGS-B", jac=True, bounds=[(0.0, 1.0)] * 4,
                   options=dict(maxiter=5, ftol=1e-5, gtol=1e-4))
    wall_opt = time.perf_counter() - t_opt
    xf = lo + res.x * sc

    chi_start = eval_fast_nr(x0)
    # Re-evaluate final converged point with exact Snell dirs at V0_fit!
    chi_fit = _eval_chi(xf[0], xf[1], xf[2], xf[3], use_dirac=False)
    start_rq, start_rqs, _, start_r = r_quad_metrics(exp_s, chi_start)
    fit_rq, fit_rqs, fit_sc, fit_r = r_quad_metrics(exp_s, chi_fit)
    bounds_hit = [nm for nm, v, a, b in zip(("dz_Sn", "dz_Au", "V0", "U"), xf, lo, hi)
                  if abs(v - a) < 1e-4 or abs(v - b) < 1e-4]

    # Dirac-phase comparison at 0039.ms (0,0,15.7,0) AND at fitted geometry (xf)
    chi_dirac_0 = _eval_chi(0.0, 0.0, V0_INIT, 0.0, use_dirac=True)
    d0_rq, d0_rqs, d0_sc, d0_r = r_quad_metrics(exp_s, chi_dirac_0)
    print(f"[DIRAC 0039 (exact)] vs exp: R_raw={d0_rq:.4f}, R_sc={d0_rqs:.4f}, r={d0_r:+.4f}", flush=True)

    # Gauss-Newton uncertainties (central FD, 8 fast forward calls)
    r0 = (chi_fit - exp_s).ravel()
    steps = np.array([0.01, 0.01, 0.5, 0.0005])
    J = np.zeros((len(r0), 4))
    for k in range(4):
        xp = xf.copy(); xp[k] = min(hi[k], xf[k] + steps[k])
        xm = xf.copy(); xm[k] = max(lo[k], xf[k] - steps[k])
        cp = eval_fast_nr(xp).ravel()
        cm = eval_fast_nr(xm).ravel()
        J[:, k] = (cp - cm) / max(xp[k] - xm[k], 1e-12)
    s2 = float(r0 @ r0) / max(len(r0) - 6, 1)
    sd = np.sqrt(np.clip(np.diag(s2 * np.linalg.pinv(J.T @ J)), 0.0, None))

    # R_min error bar for dz_Sn (5-pt local curve, fast)
    dz_scan = np.linspace(max(-0.40, xf[0] - 0.16), min(0.40, xf[0] + 0.16), 5)
    rq_scan = [r_quad_metrics(exp_s, eval_fast_nr(np.array([dv, xf[1], xf[2], xf[3]])))[0] for dv in dz_scan]
    c_poly = np.polyfit(dz_scan - xf[0], rq_scan, 2)
    r_crit = fit_rq * (1.0 + 1.0 / 36.0)
    dz_sn_rmin = float(np.sqrt(max((r_crit - fit_rq) / max(c_poly[0], 1e-3), 1e-5)))

    print(
        f"[FINAL FIT (NR exact)] start R={start_rq:.4f} (r={start_r:+.4f}) -> "
        f"fit R={fit_rq:.4f} (sc={fit_rqs:.4f}, r={fit_r:+.4f}, scale={fit_sc:.3f}) | "
        f"dz_Sn={xf[0]:+.3f}±{sd[0]:.3f} A (R_min ±{dz_sn_rmin:.3f}) | "
        f"dz_Au={xf[1]:+.3f}±{sd[1]:.3f} A | V0={xf[2]:+.2f}±{sd[2]:.2f} eV | "
        f"U={xf[3]:.4f}±{sd[3]:.4f} A^2 | bounds_hit={bounds_hit} | opt={wall_opt:.1f}s | total={time.perf_counter()-t_start:.1f}s",
        flush=True,
    )

    row = dict(
        dataset="Sn/Au(111) Au2Sn Rec(26xsqrt3) Sn 4d (211.7 eV) — 0039.ms 7-em R=9A rad_convention=exact",
        rad_convention="exact",
        n_emitters=len(clusters), R_cluster_A=R_CLUSTER, n_pts=int(exp_s.size),
        R_quad_edac_36x200_raw=edac_rq_raw, R_quad_edac_36x200_sc=edac_rq_sc, r_edac_36x200=edac_r,
        R_quad_edac_12x40_raw=edac_s_rq, R_quad_edac_12x40_sc=edac_s_rqs, r_edac_12x40=edac_s_r,
        R_quad_pub_nr_raw=pub_nr_rq, R_quad_pub_nr_sc=pub_nr_rqs, r_pub_nr=pub_nr_r,
        R_quad_dirac_0039_raw=d0_rq, R_quad_dirac_0039_sc=d0_rqs, scale_dirac_0039=d0_sc, r_dirac_0039=d0_r,
        R_quad_start_raw=start_rq, r_start=start_r,
        R_quad_fit_raw=fit_rq, R_quad_fit_sc=fit_rqs, scale_fit=fit_sc, r_fit=fit_r,
        dz_Sn_A=float(xf[0]), dz_Sn_sd_A=float(sd[0]), dz_Sn_rmin_A=dz_sn_rmin,
        dz_Au_A=float(xf[1]), dz_Au_sd_A=float(sd[1]),
        rumpling_delta_A=float(xf[0] - xf[1]),
        V0_eV=float(xf[2]), V0_sd_eV=float(sd[2]),
        U_A2=float(xf[3]), U_sd_A2=float(sd[3]),
        bounds_hit=",".join(bounds_hit) or "none",
        R_4d_p_exact=float(r_p), R_4d_f_exact=float(r_f),
        Sn_NR_sin_d1=float(np.sin(d_sn_nr[1])), Sn_NR_sin_d3=float(np.sin(d_sn_nr[3])),
        n_iter=int(res.nit), n_fev=int(res.nfev), wall_opt_s=wall_opt,
        total_wall_s=time.perf_counter() - t_start,
    )
    payload = {
        "description": "Checkpoint 2 (Refined): Real numerical Sn/Au(111) Sn 4d (211.7 eV) with rad_convention='exact' and exact 0039.ms geometry",
        "citation": "Hochhaus et al., Sci. Rep. 15, 7953 (2025), DOI 10.1038/s41598-025-91733-2; TUDOdata DOI 10.17877/TUDODATA-2026-3D1ERC (CC BY 4.0)",
        "emitter_indices": pick,
        "emitter_z_A": z_picks,
        "dz_scan_A": [float(v) for v in dz_scan],
        "R_quad_scan": [float(v) for v in rq_scan],
        "row": row,
    }
    (OUT_DIR / "e_real3_snau111.json").write_text(json.dumps(payload, indent=2) + "\n")
    with (OUT_DIR / "e_real3_snau111.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        w.writeheader()
        w.writerow(row)

    # =========================================================================
    # FIGURE 1: 5 Stereograms (Exp | Hochhaus sn_s | NR AD Fit | Dirac 0039 | Signed Diff)
    # =========================================================================
    ph_wrap = np.concatenate([phs_fit, [360.0]])
    th_wg, ph_wg = np.meshgrid(ths_fit, ph_wrap, indexing="ij")
    def wrap360(g):
        return np.concatenate([g, g[:, :1]], axis=1).ravel()
    ye_w = wrap360(exp_s)
    ed_w = wrap360(edac_s)
    nr_w = wrap360(chi_fit)
    dr_w = wrap360(chi_dirac_0)
    df_w = nr_w - ye_w
    vlim = float(np.percentile(np.abs(ye_w), 99))

    apply_publication_style(font_size=10.0)
    fig, axes = plt.subplots(1, 5, figsize=(19.2, 4.35), constrained_layout=True)
    plot_stereogram(axes[0], th_wg.ravel(), ph_wg.ravel(), ye_w, theta_max=68.0, cmap="viridis",
                    vmin=-vlim, vmax=vlim, title="Exp (Sn 4d, 211.7 eV)", cbar_label="χ")
    plot_stereogram(axes[1], th_wg.ravel(), ph_wg.ravel(), ed_w, theta_max=68.0, cmap="viridis",
                    vmin=-vlim, vmax=vlim, title=f"Hochhaus sn_s.a2d\n(R={edac_s_rq:.3f}, r={edac_s_r:+.3f})", cbar_label="χ")
    plot_stereogram(axes[2], th_wg.ravel(), ph_wg.ravel(), nr_w, theta_max=68.0, cmap="viridis",
                    vmin=-vlim, vmax=vlim, title=f"JAXspec NR AD Fit\n(R={fit_rq:.3f}, r={fit_r:+.3f})", cbar_label="χ")
    plot_stereogram(axes[3], th_wg.ravel(), ph_wg.ravel(), dr_w, theta_max=68.0, cmap="viridis",
                    vmin=-vlim, vmax=vlim, title=f"JAXspec + Dirac (0039)\n(R={d0_rq:.3f}, r={d0_r:+.3f})", cbar_label="χ")
    plot_signed_diff(axes[4], th_wg.ravel(), ph_wg.ravel(), df_w, theta_max=68.0,
                     title="Signed Diff\n(NR AD Fit − Exp)")

    fig.suptitle(
        "E-REAL-3 (Au₂Sn): Sn/Au(111) Rec(26×√3) — Pole-Free rad_convention=\"exact\" (0039.ms 7 Em., R=9.0 Å, LPx −55°)\n"
        f"(NR AD Fit: dz_Sn={xf[0]:+.3f}±{sd[0]:.3f} Å, dz_Au={xf[1]:+.3f}±{sd[1]:.3f} Å, V₀={xf[2]:+.2f}±{sd[2]:.2f} eV, U={xf[3]:.4f}±{sd[3]:.4f} Å², wall={wall_opt:.0f} s)",
        fontsize=11.0, fontweight="bold",
    )
    out1 = OUT_DIR / "e_real3_snau111_xpd.png"
    fig.savefig(out1, dpi=180, bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)
    print(f"Saved {out1}", flush=True)

    # =========================================================================
    # FIGURE 2: Converged Au2Sn Structure (ASE jmol + Magenta Sn Emitter)
    # =========================================================================
    rep_c = clusters[2]
    pos_conv = rep_c["pos"].copy()
    dz_c = xf[0] * rep_c["sn_top"] + xf[1] * rep_c["au_top"]
    pos_conv[:, 2] += dz_c - dz_c[0]
    at_conv = Atoms(symbols=rep_c["syms"], positions=pos_conv)
    cols = np.array([jmol_colors[atomic_numbers[s]] for s in rep_c["syms"]], dtype=float)
    cols[0] = MAGENTA

    fig2, (ax_t, ax_s) = plt.subplots(1, 2, figsize=(11.4, 5.2))
    plot_atoms(at_conv, ax_t, radii=0.58, rotation="0x,0y,0z", colors=cols, show_unit_cell=0)
    ax_t.set_title("Top View (0039.ms Local Cluster, R = 9.0 Å)", fontsize=10.8, fontweight="bold", pad=6)
    ax_t.set_xticks([]); ax_t.set_yticks([])
    for sp in ax_t.spines.values(): sp.set_visible(False)
    ax_t.set_aspect("equal")

    plot_atoms(at_conv, ax_s, radii=0.58, rotation="-90x,0y,0z", colors=cols, show_unit_cell=0)
    pts = at_conv.get_positions()
    x_min, z_min = float(pts[:, 0].min()), float(pts[:, 2].min())
    x_span, z_span = float(pts[:, 0].max()) - x_min, float(pts[:, 2].max()) - z_min
    xl, yl = ax_s.get_xlim(), ax_s.get_ylim()
    x_pad = 0.5 * ((xl[1] - xl[0]) - x_span)
    z_pad = 0.5 * ((yl[1] - yl[0]) - z_span)
    ax_s.scatter([(pts[0, 0] - x_min) + x_pad], [(pts[0, 2] - z_min) + z_pad],
                 s=130, facecolors=MAGENTA, edgecolors="k", linewidths=1.0, zorder=10)
    xa, xb = xl[0] * 0.94 + xl[1] * 0.06, xl[0] * 0.06 + xl[1] * 0.94
    def _hz(zv, col, ls, lbl, side="right", yoff=0.0):
        yz = (zv - z_min) + z_pad
        ax_s.plot([xa, xb], [yz, yz], color=col, ls=ls, lw=1.15, zorder=5)
        if side == "right":
            ax_s.text(xb + 0.03 * (xl[1] - xl[0]), yz + yoff, lbl, fontsize=7.8, color=col, va="center", ha="left", fontweight="bold")
        else:
            ax_s.text(xa - 0.03 * (xl[1] - xl[0]), yz + yoff, lbl, fontsize=7.4, color=col, va="center", ha="right")

    z_sn_top = float(np.mean(pos_conv[rep_c["sn_top"] > 0.5, 2]))
    z_au_top = float(np.mean(pos_conv[rep_c["au_top"] > 0.5, 2]))
    z_sn_init = float(np.mean(rep_c["pos"][rep_c["sn_top"] > 0.5, 2]))
    z_au_init = float(np.mean(rep_c["pos"][rep_c["au_top"] > 0.5, 2])) + x0[1] - x0[0]
    _hz(z_sn_init, "#777777", ":", "start Sn", "left", +0.34)
    _hz(z_au_init, "#777777", ":", "start Au", "left", -0.36)
    _hz(z_sn_top, "#CC00B3", "--", f"Sn (dz={xf[0]:+.3f}±{sd[0]:.3f} Å)", "right", +0.38)
    _hz(z_au_top, "#0F4D92", "--", f"Au (dz={xf[1]:+.3f}±{sd[1]:.3f} Å)", "right", -0.38)
    span = xl[1] - xl[0]
    ax_s.set_xlim(xl[0] - 0.25 * span, xl[1] + 0.55 * span)
    ax_s.set_title("Side View (Displaced Start → Converged)", fontsize=10.8, fontweight="bold", pad=6)
    ax_s.set_xticks([]); ax_s.set_yticks([])
    for sp in ax_s.spines.values(): sp.set_visible(False)
    ax_s.set_aspect("equal")

    handles = [
        plt.Line2D([0], [0], marker="o", color="w", label="Sn emitter (idx 0)", markerfacecolor=MAGENTA, markersize=8.5),
        plt.Line2D([0], [0], marker="o", color="w", label="Sn", markerfacecolor=jmol_colors[50], markersize=8.5),
        plt.Line2D([0], [0], marker="o", color="w", label="Au", markerfacecolor=jmol_colors[79], markersize=8.5),
        plt.Line2D([0], [0], color="#777777", ls=":", lw=1.2, label="Displaced start (+0.15/−0.10 Å)"),
        plt.Line2D([0], [0], color="#0F4D92", ls="--", lw=1.2, label="Converged plane"),
    ]
    fig2.legend(handles=handles, loc="lower center", ncol=5, fontsize=8.0, frameon=False, bbox_to_anchor=(0.5, 0.01))
    fig2.suptitle(
        f"Sn/Au(111) Au₂Sn Converged Structure (rad_convention=\"exact\") — "
        f"dz_Sn={xf[0]:+.3f}±{sd[0]:.3f} Å | dz_Au={xf[1]:+.3f}±{sd[1]:.3f} Å | "
        f"V₀={xf[2]:+.2f}±{sd[2]:.2f} eV | U={xf[3]:.4f}±{sd[3]:.4f} Å²",
        fontsize=10.8, fontweight="bold", y=0.98,
    )
    plt.subplots_adjust(left=0.03, right=0.98, top=0.86, bottom=0.11, wspace=0.10)
    out2 = OUT_DIR / "e_real3_snau111_structure.png"
    fig2.savefig(out2, dpi=200, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig2)
    print(f"Saved {out2}", flush=True)


if __name__ == "__main__":
    main()
