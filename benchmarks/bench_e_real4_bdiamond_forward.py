#!/usr/bin/env python3
"""System 4 — Boron-Doped Diamond C 1s (610 eV) FORWARD-ONLY Check (Rule 8).

Paper: H. Tomita et al., Nat. Commun. 17, 3482 (2026),
       DOI 10.1038/s41467-026-70231-7 (SPring-8 BL25SU, MOESM4_ESM.xlsx).
Crystal: Diamond (111), a = 3.567 A, inequivalent emitters A (0,0,0) and
         B (1/4, 1/4, 1/4) averaged equally, E_kin = 610 eV, unpolarized light
         at grazing 5 deg from surface (thlum = -85 deg from normal),
         IMFP = 14.0 A, room temperature (U_iso = 0.0020 A^2 for diamond).
Projection: Azimuthal equidistant r = 2 * theta_deg (0.5 deg/px, 361x361).
            Exp mask: theta <= 69 deg (interior of 70 deg disk).
Metrics: Honest [0, 1] min-max R_quad_01 and raw Pearson r (NO negative slope).
         ZERO optimization / fitting.
"""
from __future__ import annotations

import gc
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import CubicSpline, RegularGridInterpolator

import jax

from jaxspec import PEDSetup, UnifiedPED
from jaxspec.physics.atoms import solve_atom
from jaxspec.physics.phases import phase_shifts, radial_dipole_integrals, tl_from_delta
from jaxspec.physics.potential import atomic_functions, build_cluster, interstitial_energy
from jaxspec.physics.xc import SigmaTable

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "benchmarks" / "data" / "bdiamond"
OUT_DIR = ROOT / "benchmarks" / "results"
EDAC_DIR = ROOT / ".cache" / "ref_codes" / "bdiamond"
EDAC_BIN = ROOT / ".cache" / "ref_codes" / "edac" / "edac"
OUT_DIR.mkdir(parents=True, exist_ok=True)
EDAC_DIR.mkdir(parents=True, exist_ok=True)

RY = 13.605693122994
BOHR = 0.529177210903
A_DIAM = 3.567
E_KIN = 610.0
V0 = 0.0        # Verified vs Tomita 2026 fig2c_sim.npy (<110> peaks at 35.36 deg -> V0 ~ 0-3 eV!)
E_INT = E_KIN + V0
IMFP = 14.0
U_ISO = 0.0020  # diamond C at 300 K (Theta_D ~ 1860 K)
R_CLU = 8.0     # Largest cluster fitting 3 GiB VRAM cleanly via gmres_gpu (202/216 atoms; R=10/12 checked in EDAC)
Z_MIN = -0.5    # forward-scattering cone (no backscattering per Methods)
LMAX = 9        # nlmax = 10 (100 ch/atom -> n_max = 21,600)
BETA_DEG = 85.0 # Fixed angle between X-ray beam (5 deg grazing) and analyzer (edac.cpp:10793)
TH_MAX = 70.0
TH_STEP = 2.0
PH_STEP = 2.0
C_CFG = (6, "[He] 2s2 2p2")


def build_diamond_111_cluster(site: str, radius: float = R_CLU, z_min: float = Z_MIN):
    """Diamond (111) cluster centered on site 'A' or 'B'.

    z_hat = [1, 1, 1] / sqrt(3)
    y_hat = [-1, -1, 2] / sqrt(6) -> mirror plane at x=0 (phi=90/270),
                                     <110> at theta=35.26 deg, phi=30,150,270.
    x_hat = y_hat x z_hat = [1, -1, 0] / sqrt(2) (right-handed).
    """
    a = A_DIAM
    lat_vecs = np.array([
        [0.0, 0.5, 0.5],
        [0.5, 0.0, 0.5],
        [0.5, 0.5, 0.0],
    ]) * a
    basis = np.array([
        [0.0, 0.0, 0.0],
        [0.25, 0.25, 0.25],
    ]) * a
    z_hat = np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0)
    y_hat = np.array([1.0, 1.0, -2.0]) / np.sqrt(6.0)
    x_hat = np.cross(y_hat, z_hat)
    assert np.isclose(np.linalg.det(np.vstack([x_hat, y_hat, z_hat])), 1.0)
    R_mat = np.vstack([x_hat, y_hat, z_hat])

    origin = basis[0] if site == "A" else basis[1]
    pts = []
    for i in range(-5, 6):
        for j in range(-5, 6):
            for k in range(-5, 6):
                t = i * lat_vecs[0] + j * lat_vecs[1] + k * lat_vecs[2]
                for b in basis:
                    v = (t + b) - origin
                    r = float(np.linalg.norm(v))
                    if r <= radius + 1e-6:
                        vr = R_mat @ v
                        if vr[2] >= z_min - 1e-6:
                            pts.append((r, vr))
    pts.sort(key=lambda item: item[0])
    pos = np.array([p[1] for p in pts], dtype=np.float64)
    assert np.linalg.norm(pos[0]) < 1e-9
    return pos


def make_movable_dirs_pols(thetas, phis_wedge, beta_deg=BETA_DEG, v0=V0, e_kin=E_KIN):
    """Exact EDAC `movable cluster` geometry (edac.cpp:2386-2392, 10793, 13252)."""
    ratio = np.sqrt(e_kin / (e_kin + v0)) if v0 > 0 else 1.0
    th_grid, ph_grid = np.meshgrid(thetas, phis_wedge, indexing="ij")
    th_out = np.radians(th_grid.ravel())
    th_int = np.arcsin(np.clip(np.sin(th_out) * ratio, -1.0, 1.0))
    ph_rad = np.radians(ph_grid.ravel())
    dirs = np.column_stack([
        np.sin(th_int) * np.cos(ph_rad),
        np.sin(th_int) * np.sin(ph_rad),
        np.cos(th_int),
    ])
    e_th = th_out - np.radians(beta_deg)
    e1 = np.column_stack([
        np.cos(e_th) * np.cos(ph_rad),
        np.cos(e_th) * np.sin(ph_rad),
        -np.sin(e_th),
    ])
    e2 = np.column_stack([
        np.sin(ph_rad),
        -np.cos(ph_rad),
        np.zeros_like(ph_rad),
    ])
    pols = np.stack([e1, e2], axis=1)  # (ndir, 2, 3)
    trans = (np.cos(th_out) / np.cos(th_int)) / (1.0 + v0 / e_kin) if v0 > 0 else np.ones_like(th_out)
    return dirs, pols, trans.reshape(th_grid.shape), th_grid.shape


def unfold_c3v(I_wedge, phis_wedge, phis_full, phi_mirror=90.0):
    def fold_to_wedge(p):
        d = (p - phi_mirror + 60.0) % 120.0 - 60.0
        return phi_mirror - np.abs(d)

    p_f = np.array([fold_to_wedge(p) for p in phis_full])
    out = np.zeros((I_wedge.shape[0], len(phis_full)), dtype=np.float64)
    for it in range(I_wedge.shape[0]):
        out[it] = np.interp(p_f, phis_wedge, I_wedge[it])
    return out


def normalize_ring_mean(I_grid):
    """Per-theta ring normalization I(theta, phi) / <I(theta)>_phi matching PEH hologram convention."""
    m = np.mean(I_grid, axis=1, keepdims=True)
    return I_grid / np.where(m > 1e-30, m, 1.0)


def project_to_361(I_grid, thetas, phis):
    ph_ext = np.concatenate([phis, [360.0]])
    I_ext = np.concatenate([I_grid, I_grid[:, :1]], axis=1)
    interp = RegularGridInterpolator((thetas, ph_ext), I_ext, bounds_error=False, fill_value=0.0)
    y, x = np.mgrid[0:361, 0:361]
    dx = x - 180.0
    dy = -(y - 180.0)
    r_px = np.hypot(dx, dy)
    th = 0.5 * r_px
    ph = np.degrees(np.arctan2(dy, dx)) % 360.0
    return interp(np.column_stack([th.ravel(), ph.ravel()])).reshape(361, 361)


def metrics_01(pred, ref, mask):
    p = pred[mask]
    q = ref[mask]
    p01 = (p - p.min()) / (p.max() - p.min() + 1e-30)
    q01 = (q - q.min()) / (q.max() - q.min() + 1e-30)
    rq = float(np.sum((p01 - q01) ** 2) / np.sum(p01 ** 2 + q01 ** 2))
    r = float(np.corrcoef(p, q)[0, 1])
    return {"R_quad_01": rq, "r": r}


def compute_diamond_phases(mt_zero: str, e_ev: float = E_INT, lmax: int = LMAX):
    """Standalone V_C + Re Sigma_HL (xalpha=0.0, seed=0) phase shifts on bulk diamond sphere."""
    pos_bulk = build_diamond_111_cluster("A", radius=5.5, z_min=-5.5)
    c_fn = atomic_functions(*C_CFG)
    cl = build_cluster(
        pos_bulk / BOHR,
        np.full(len(pos_bulk), 6.0),
        [c_fn] * len(pos_bulk),
        n_mc=100_000,
        seed=0,
    )
    E_ry = e_ev / RY
    ef, vcon = interstitial_energy(cl, E_ry, xalpha=0.0, xc="hl")
    sig = SigmaTable(E_ry, ef, n=220)
    kb = float(np.sqrt(max(E_ry - vcon, 1e-6)))
    R = float(cl.r_mt[0])
    rq = np.geomspace(1e-6, R * 1.001, 350)
    sp = CubicSpline(np.log(rq), rq * cl.potential(0, rq, E_ry, sig, xalpha=0.0, xc="hl", mt_zero=mt_zero))
    lo, hi = np.log(rq[0]), np.log(rq[-1])
    rv_c = lambda r: float(sp(float(np.clip(np.log(r), lo, hi))))
    d_c = phase_shifts(rv_c, R, E_ry, kb, lmax, 6.0)
    c_atom = solve_atom(*C_CFG)
    _, r_p = radial_dipole_integrals(c_atom.r, c_atom.orbitals["1s"], rv_c, R, E_ry, kb, 0, 6.0)
    info = {
        "mt_zero": mt_zero,
        "vcon_eV": float(vcon * RY),
        "ef_eV": float(ef * RY),
        "V_Rmt_eV": float(cl.potential(0, np.array([R]), E_ry, sig, xalpha=0.0, xc="hl", mt_zero=mt_zero)[0] * RY),
        "k_mt_Ainv": float(kb / BOHR),
        "r_mt_A": float(R * BOHR),
        "r_p": float(r_p),
        "C_delta1_deg": float(np.degrees(d_c[1]) % 180.0),
        "C_delta_deg": [float(x) for x in np.degrees(d_c)],
    }
    return tl_from_delta(d_c), (0.0, float(r_p)), kb / BOHR, info


def run_jaxspec_diamond(mt_zero: str, pos_A: np.ndarray, pos_B: np.ndarray, thetas, phis_w, phis_full):
    t0 = time.perf_counter()
    t_c, rad_t, k_mt, ph_info = compute_diamond_phases(mt_zero, E_INT, LMAX)
    print(
        f"  [JAX {mt_zero:10s}] vcon={ph_info['vcon_eV']:.2f} eV, V(Rmt)={ph_info['V_Rmt_eV']:.2f} eV, "
        f"R_mt={ph_info['r_mt_A']:.4f} A, k={k_mt:.4f} A^-1, C d1={ph_info['C_delta1_deg']:.2f} deg, rp={ph_info['r_p']:.5f}",
        flush=True,
    )
    dirs_w, pols_w, trans_w, shape_w = make_movable_dirs_pols(thetas, phis_w)
    gamma = 1.0 / (2.0 * IMFP)
    I_sites = {}
    meta_sites = {}
    for label, pos in [("A", pos_A), ("B", pos_B)]:
        nat = len(pos)
        n = nat * (LMAX + 1) ** 2
        u_arr = np.full(nat, U_ISO, float)
        u_arr[0] = 0.0
        # Bulk sphere matching Tomita 2026 TMSP: disable flat-surface exp(-(z_top-z)/(lambda cos theta)),
        # while keeping bulk propagation damping Im(k) = 1/(2 * IMFP).
        s = PEDSetup(
            pos=pos,
            lmax=np.full(nat, LMAX, int),
            t=[t_c] * nat,
            k=k_mt + 1j * gamma,
            li=0,
            rad=rad_t,
            dirs=dirs_w,
            pols=pols_w,
            gamma=0.0,
            z_top=0.0,
            U=u_arr,
            initl=0,
            rad_convention="exact",
        )
        solver_used = "gpu_lu" if n <= 15500 else "gmres_gpu"
        gc.collect()
        jax.clear_caches()
        ts = time.perf_counter()
        try:
            m = UnifiedPED(s, solver=solver_used, damping="complex", n_refine=2, tol=1e-9)
            I_w = np.asarray(m.forward(), float).reshape(shape_w) * trans_w
            del m
        except Exception as exc:
            if "not enough GPU memory" not in str(exc) or solver_used != "gpu_lu":
                raise
            print(f"    gpu_lu OOM at n={n}, switching to gmres_gpu", flush=True)
            gc.collect()
            jax.clear_caches()
            solver_used = "gmres_gpu"
            m = UnifiedPED(s, solver=solver_used, damping="complex", tol=1e-9)
            I_w = np.asarray(m.forward(), float).reshape(shape_w) * trans_w
            del m
        gc.collect()
        dt = time.perf_counter() - ts
        I_full = unfold_c3v(I_w, phis_w, phis_full, phi_mirror=90.0)
        I_sites[label] = I_full
        meta_sites[label] = dict(nat=nat, n=n, solver=solver_used, wall_s=round(dt, 2), mean_I=float(I_full.mean()))
        print(f"    Site {label}: nat={nat}, n={n}, {solver_used}, wall={dt:.2f}s, I=[{I_full.min():.3e}, {I_full.max():.3e}]", flush=True)
    return {
        "I_A": I_sites["A"],
        "I_B": I_sites["B"],
        "I_avg": 0.5 * (I_sites["A"] + I_sites["B"]),
        "phases": ph_info,
        "sites": meta_sites,
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def run_fresh_edac_diamond(pos_A: np.ndarray, pos_B: np.ndarray, thetas, phis_w, phis_full, r_clu=R_CLU, lmax=LMAX, tag=""):
    """Run fresh native EDAC (vBH, bulk sphere: cluster surface off, orders 1 25, LPx+LPy unpol.) in parallel."""
    t0 = time.perf_counter()
    RMAX_SAFE = 60.0
    jobs = []
    for label, pos in [("A", pos_A), ("B", pos_B)]:
        kept = sum(1 for p in pos if np.linalg.norm(p) <= RMAX_SAFE)
        assert kept == len(pos), f"EDAC Rmax={RMAX_SAFE} would delete {len(pos)-kept} atoms!"
        for pol in ["LPx", "LPy"]:
            jobs.append((label, pol, pos, kept))
    def worker(job):
        label, pol, pos, kept = job
        ms_p = EDAC_DIR / f"diam{tag}_{label}_{pol}.ms"
        out_p = EDAC_DIR / f"diam{tag}_{label}_{pol}.out"
        # True bulk sphere matching Tomita 2026 TMSP: NO flat-surface exp(-z/(lambda cos theta)) damping!
        lines = ["cluster surface off"]
        for p in pos:
            lines.append(f"add cluster atom C l(A) {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}")
        lines += [
            f"cluster Rmax l(A) {RMAX_SAFE:.1f}",
            f"cluster natoms {len(pos)}",
            "emitters 1 l(A)", "  0.0 0.0 0.0 0",
            "initial state 1s", f"polarization {pol}",
            "movable cluster", f"beta {BETA_DEG:.1f}",
            f"emission energy E(eV) {E_KIN:.2f} {E_KIN:.2f} 1",
            f"emission angle theta {thetas[0]:.2f} {thetas[-1]:.2f} {len(thetas)}",
            f"emission angle phi {phis_w[0]:.2f} {phis_w[-1]:.2f} {len(phis_w)}",
            f"V0 E(eV) {V0:.2f}",
            "imfp inline", "1", "l(A)", f"{IMFP:.3f}",
            f"lmax {lmax}", "iteration recursion", "orders 1 25", "muffin-tin",
            "Debye-temperature C 1860.0", "temperature-T 300.0",
            "emission angle window 0", f"scan pd {out_p.name}", "end",
        ]
        ms_p.write_text("\n".join(lines) + "\n")
        ts = time.perf_counter()
        res = subprocess.run([str(EDAC_BIN), "-t", ms_p.name], cwd=EDAC_DIR, capture_output=True, text=True, timeout=600)
        dt = time.perf_counter() - ts
        if res.returncode != 0 or not out_p.exists():
            raise RuntimeError(f"EDAC {label} {pol} failed: {res.stderr[-300:]}")
        vals = []
        for ln in out_p.read_text().splitlines():
            sp = ln.split()
            if len(sp) == 3 and sp[0] != "theta":
                try:
                    vals.append(float(sp[2]))
                except ValueError:
                    continue
        assert len(vals) == len(thetas) * len(phis_w)
        return label, pol, np.array(vals, float).reshape(len(thetas), len(phis_w)), dt, kept
    with ThreadPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(worker, jobs))
    by_lp = {(l, p): (arr, dt, k) for l, p, arr, dt, k in results}
    I_sites = {}
    meta_sites = {}
    for label, pos in [("A", pos_A), ("B", pos_B)]:
        ax, dtx, kept = by_lp[(label, "LPx")]
        ay, dty, _ = by_lp[(label, "LPy")]
        I_full = unfold_c3v(0.5 * (ax + ay), phis_w, phis_full, phi_mirror=90.0)
        I_sites[label] = I_full
        meta_sites[label] = dict(nat=len(pos), kept=kept, Rmax=RMAX_SAFE, lmax=lmax, wall_s=round(max(dtx, dty), 2), mean_I=float(I_full.mean()))
        print(f"  [EDAC{tag}   {label}] nat={len(pos)}, kept={kept}/{len(pos)} (100%), lmax={lmax}, wall={max(dtx,dty):.2f}s, I=[{I_full.min():.3e}, {I_full.max():.3e}]", flush=True)
    return {
        "I_A": I_sites["A"],
        "I_B": I_sites["B"],
        "I_avg": 0.5 * (I_sites["A"] + I_sites["B"]),
        "sites": meta_sites,
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def main():
    exp = np.load(DATA_DIR / "fig2c_exp.npy")[2:, 2:]
    sim = np.load(DATA_DIR / "fig2c_sim.npy")[2:, 2:]
    y, x = np.mgrid[0:361, 0:361]
    rr = np.hypot(x - 180.0, y - 180.0)
    mask_exp = (exp > 0) & np.isfinite(exp) & (rr <= 138.0)

    m_es = metrics_01(sim, exp, mask_exp)
    print(f"=== Diamond(111) C 1s ({E_KIN} eV) Forward-Only Check (R={R_CLU} A, z>={Z_MIN} A, lmax={LMAX}) ===", flush=True)
    print(f"  Paper Sim vs Exp (theta<=69 deg, n={mask_exp.sum()} px): R_quad_01={m_es['R_quad_01']:.5f}, r={m_es['r']:+.5f}", flush=True)

    pos_A = build_diamond_111_cluster("A", R_CLU, Z_MIN)
    pos_B = build_diamond_111_cluster("B", R_CLU, Z_MIN)
    print(f"  Cluster sizes: A={len(pos_A)} atoms, B={len(pos_B)} atoms (n_max={max(len(pos_A), len(pos_B))*(LMAX+1)**2})", flush=True)

    thetas = np.arange(0.0, TH_MAX + 1e-9, TH_STEP)
    phis_w = np.arange(30.0, 90.0 + 1e-9, PH_STEP)
    phis_full = np.arange(0.0, 360.0, PH_STEP)

    jax_cont = run_jaxspec_diamond("continuous", pos_A, pos_B, thetas, phis_w, phis_full)
    jax_vcon = run_jaxspec_diamond("vcon", pos_A, pos_B, thetas, phis_w, phis_full) if R_CLU < 10.0 else None
    edac_res = run_fresh_edac_diamond(pos_A, pos_B, thetas, phis_w, phis_full, r_clu=R_CLU, lmax=LMAX, tag="_bulk_r8")

    # Fast parallel Fresh EDAC convergence check at R=10 A, lmax=10 (bulk sphere: cluster surface off)
    pos_A10 = build_diamond_111_cluster("A", 10.0, Z_MIN)
    pos_B10 = build_diamond_111_cluster("B", 10.0, Z_MIN)
    edac_r10 = run_fresh_edac_diamond(pos_A10, pos_B10, thetas, phis_w, phis_full, r_clu=10.0, lmax=10, tag="_bulk_r10")

    # Primary projection: RAW bulk intensity (NO normalize_ring_mean so [111] central star at theta=0 is preserved!)
    img_cont = project_to_361(jax_cont["I_avg"], thetas, phis_full)
    img_cont_rm = project_to_361(normalize_ring_mean(jax_cont["I_avg"]), thetas, phis_full)
    img_vcon = project_to_361(jax_vcon["I_avg"], thetas, phis_full) if jax_vcon is not None else None
    img_A = project_to_361(jax_cont["I_A"], thetas, phis_full)
    img_B = project_to_361(jax_cont["I_B"], thetas, phis_full)

    # Rotation sanity check (confirm 0 deg wins cleanly)
    rot_check = {}
    for shift in [0, 60, 120, 180, 240, 300]:
        im_sh = project_to_361(np.roll(jax_cont["I_avg"], shift // int(PH_STEP), axis=1), thetas, phis_full)
        rot_check[str(shift)] = {
            "vs_exp_r": metrics_01(im_sh, exp, mask_exp)["r"],
            "vs_sim_r": metrics_01(im_sh, sim, mask_exp)["r"],
        }
    print("  Rotation check (JAX cont bulk raw vs Exp/Sim r):", {k: (round(v["vs_exp_r"], 3), round(v["vs_sim_r"], 3)) for k, v in rot_check.items()}, flush=True)

    m_jc_exp = metrics_01(img_cont, exp, mask_exp)
    m_jc_sim = metrics_01(img_cont, sim, mask_exp)
    m_jc_rm_sim = metrics_01(img_cont_rm, sim, mask_exp)
    m_jc_rm_exp = metrics_01(img_cont_rm, exp, mask_exp)
    m_jv_exp = metrics_01(img_vcon, exp, mask_exp) if img_vcon is not None else None
    m_jv_sim = metrics_01(img_vcon, sim, mask_exp) if img_vcon is not None else None
    m_jc_jv = metrics_01(img_cont, img_vcon, mask_exp) if img_vcon is not None else None
    m_jA_exp = metrics_01(img_A, exp, mask_exp)
    m_jB_exp = metrics_01(img_B, exp, mask_exp)
    print(f"  JAX cont (A+B, bulk raw ) vs Exp: R={m_jc_exp['R_quad_01']:.5f}, r={m_jc_exp['r']:+.5f} | vs Sim: R={m_jc_sim['R_quad_01']:.5f}, r={m_jc_sim['r']:+.5f}", flush=True)
    print(f"  JAX cont (A+B, ring-mean) vs Exp: R={m_jc_rm_exp['R_quad_01']:.5f}, r={m_jc_rm_exp['r']:+.5f} | vs Sim: R={m_jc_rm_sim['R_quad_01']:.5f}, r={m_jc_rm_sim['r']:+.5f}", flush=True)
    if m_jv_exp is not None:
        print(f"  JAX vcon (A+B, bulk raw ) vs Exp: R={m_jv_exp['R_quad_01']:.5f}, r={m_jv_exp['r']:+.5f} | vs Sim: R={m_jv_sim['R_quad_01']:.5f}, r={m_jv_sim['r']:+.5f}", flush=True)
    print(f"  JAX cont (A only) vs Exp: r={m_jA_exp['r']:+.5f} | (B only) vs Exp: r={m_jB_exp['r']:+.5f}", flush=True)

    img_edac = project_to_361(edac_res["I_avg"], thetas, phis_full)
    m_ed_exp = metrics_01(img_edac, exp, mask_exp)
    m_ed_sim = metrics_01(img_edac, sim, mask_exp)
    m_ed_jax = metrics_01(img_edac, img_cont, mask_exp)
    print(f"  Fresh EDAC R=8  (bulk raw) vs Exp: R={m_ed_exp['R_quad_01']:.5f}, r={m_ed_exp['r']:+.5f} | vs Sim: R={m_ed_sim['R_quad_01']:.5f}, r={m_ed_sim['r']:+.5f} | vs JAX cont: r={m_ed_jax['r']:+.5f}", flush=True)

    img_edac10 = project_to_361(edac_r10["I_avg"], thetas, phis_full)
    m_ed10_exp = metrics_01(img_edac10, exp, mask_exp)
    m_ed10_sim = metrics_01(img_edac10, sim, mask_exp)
    print(f"  Fresh EDAC R=10 (bulk raw) vs Exp: R={m_ed10_exp['R_quad_01']:.5f}, r={m_ed10_exp['r']:+.5f} | vs Sim: R={m_ed10_sim['R_quad_01']:.5f}, r={m_ed10_sim['r']:+.5f}", flush=True)

    # Ring-by-ring check against Paper Sim (including theta=0-15 center!)
    th_img = 0.5 * rr
    for label, im in [("JAX cont R=8", img_cont), ("Fresh EDAC R=8", img_edac), ("Fresh EDAC R=10", img_edac10)]:
        rings = []
        for lo, hi in [(0, 15), (15, 30), (30, 45), (45, 60), (60, 69)]:
            mr = mask_exp & (th_img >= lo) & (th_img < hi)
            rings.append(f"{lo}-{hi}:{np.corrcoef(im[mr], sim[mr])[0,1]:+.3f}")
        c0 = float(im[mask_exp & (th_img <= 2.0)].mean() / im[mask_exp].mean())
        print(f"  Center I(0)/mean={c0:.3f} (Sim={sim[mask_exp & (th_img<=2.0)].mean()/sim[mask_exp].mean():.3f}) | {label:15s} rings vs Sim: " + "  ".join(rings), flush=True)

    summary = {
        "system": "Boron-doped diamond C 1s (Tomita et al., Nat. Commun. 17, 3482, 2026)",
        "doi": "10.1038/s41467-026-70231-7",
        "params": {
            "a_A": A_DIAM, "E_kin_eV": E_KIN, "V0_eV": V0, "IMFP_A": IMFP,
            "U_iso_A2": U_ISO, "R_clu_A": R_CLU, "z_min_A": Z_MIN, "lmax": LMAX,
            "thlum_deg": -BETA_DEG, "beta_deg": BETA_DEG, "nat_A": len(pos_A), "nat_B": len(pos_B),
            "mode": "bulk sphere (EDAC: cluster surface off; JAXspec: gamma=0, bulk Im(k)=1/(2*IMFP))",
            "polarization": "exact EDAC movable cluster (e_th = th_out - 85 deg) + refraction Jacobian",
            "projection": "azimuthal equidistant r = 2*theta_deg (0.5 deg/px)",
            "hologram_norm": "raw bulk intensity (preserves [111] central star at theta=0)",
            "mask_n_px": int(mask_exp.sum()),
        },
        "exp_vs_paper_sim": m_es,
        "jax_cont": {"phases": jax_cont["phases"], "sites": jax_cont["sites"], "wall_s": jax_cont["wall_s"],
                     "vs_exp": m_jc_exp, "vs_sim": m_jc_sim, "ring_mean_vs_sim": m_jc_rm_sim, "ring_mean_vs_exp": m_jc_rm_exp,
                     "A_vs_exp": m_jA_exp, "B_vs_exp": m_jB_exp},
        "jax_vcon": None if jax_vcon is None else {"phases": jax_vcon["phases"], "sites": jax_vcon["sites"], "wall_s": jax_vcon["wall_s"],
                     "vs_exp": m_jv_exp, "vs_sim": m_jv_sim, "vs_cont": m_jc_jv},
        "edac": {
            "sites": edac_res["sites"], "wall_s": edac_res["wall_s"],
            "vs_exp": m_ed_exp, "vs_sim": m_ed_sim, "vs_jax_cont": m_ed_jax,
        },
        "edac_r10": {
            "sites": edac_r10["sites"], "wall_s": edac_r10["wall_s"],
            "vs_exp": m_ed10_exp, "vs_sim": m_ed10_sim,
        },
        "rotation_check": rot_check,
    }
    json_p = OUT_DIR / "e_real4_bdiamond_forward.json"
    json_p.write_text(json.dumps(summary, indent=2))

    # Plot 4-panel clean azimuthal-equidistant maps
    def norm_img(im):
        out = np.full_like(im, np.nan, dtype=np.float64)
        v = im[mask_exp]
        out[mask_exp] = (v - v.min()) / (v.max() - v.min() + 1e-30)
        return out

    panels = [
        ("Exp. (Tomita 2026 Fig. 2c)", norm_img(exp), "C 1s, 610 eV, BL25SU\n(unpol., 5° grazing)"),
        ("Paper Sim. (TMSP, R=20 Å)", norm_img(sim), f"vs Exp: R={m_es['R_quad_01']:.3f}, r={m_es['r']:+.3f}\n(bulk sphere, IMFP=14 Å)"),
        (f"JAXspec HL cont-MT (R={R_CLU:.0f} Å)", norm_img(img_cont), f"vs Exp: R={m_jc_exp['R_quad_01']:.3f}, r={m_jc_exp['r']:+.3f}\nvs Sim: R={m_jc_sim['R_quad_01']:.3f}, r={m_jc_sim['r']:+.3f}"),
        (f"Fresh EDAC vBH (R=10 Å, bulk)", norm_img(img_edac10), f"vs Exp: R={m_ed10_exp['R_quad_01']:.3f}, r={m_ed10_exp['r']:+.3f}\nvs Sim: R={m_ed10_sim['R_quad_01']:.3f}, r={m_ed10_sim['r']:+.3f}"),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(15.8, 4.5), constrained_layout=True)
    cmap = plt.cm.inferno.copy()
    cmap.set_bad("white")
    for ax, (title, im, badge) in zip(axes, panels):
        h = ax.imshow(im, cmap=cmap, vmin=0.0, vmax=1.0, origin="upper")
        for th_r in [15, 30, 45, 60]:
            ax.add_patch(plt.Circle((180, 180), 2 * th_r, fill=False, color="white", lw=0.55, ls="--", alpha=0.55))
            if th_r in (30, 60):
                ax.text(180 + 2 * th_r * 0.72, 180 - 2 * th_r * 0.72, f"{th_r}°", color="white",
                        fontsize=7, ha="left", va="bottom", alpha=0.88)
        ax.set_xlim(35, 325)
        ax.set_ylim(325, 35)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title, fontsize=10, fontweight="bold", pad=6)
        ax.text(0.5, -0.04, badge, transform=ax.transAxes, ha="center", va="top",
                fontsize=8.2, bbox=dict(boxstyle="round,pad=0.25", fc="#f4f4f6", ec="#bbbbcc", lw=0.7))
    fig.colorbar(h, ax=axes, shrink=0.76, pad=0.015, label="Normalized Intensity [0, 1]")
    fig.suptitle(
        f"Diamond(111) C 1s (610 eV) — Bulk Sphere Fix (Surface Off, Raw I, V0={V0:.0f} eV, JAX–EDAC R=8 Å r={m_ed_jax['r']:+.3f})",
        fontsize=11.0, fontweight="bold"
    )
    fig_p = OUT_DIR / "e_real4_bdiamond_forward.png"
    fig.savefig(fig_p, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {json_p}\nSaved: {fig_p}", flush=True)


if __name__ == "__main__":
    main()
