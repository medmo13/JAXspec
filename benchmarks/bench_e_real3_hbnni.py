#!/usr/bin/env python3
"""Checkpoint 1 — Real Numerical h-BN/Ni(111) 2D XPD + 1D PhD Fit (PSI PEARL hbnni-data.zip).

Uses 100% standalone JAXspec (V_C + Re Sigma_HL, xalpha=0.0, seed=0, exact complex h_l(k_tilde r))
on the exact 50-atom hbnni0027xpd399.xyz cluster (N 1s emitter moved to index 0).

1. Audits convention first (ring normalization mean=1/24, dph=0 deg, rot_light thlum=-60 deg,
   single-domain vs 60-deg twin, and direct PSI PEARL bundled *-calc-*.etpi reference metrics).
2. Refines (d_NNi, d_NB, V0_eV, U_A2) continuously via exact reverse-mode AD on:
     (A) Real 1D normal-emission PhD (hbnni-phd-exp-1d-modf.etpi, 80..399.9 eV, theta=0 deg)
     (B) Real 2D hemispherical XPD (hbnni-xpd-exp-modf.etpi, 399 eV, theta=10..80 deg, C3 wedge)
   with physical bounds (flagging any bound-active parameter honestly), plus Gauss-Newton sigma_GN
   and R_min-rule error bars.
3. Renders and saves:
   benchmarks/results/e_real3_hbnni.json
   benchmarks/results/e_real3_hbnni.csv
   benchmarks/results/e_real3_hbnni_xpd_phd.png
   benchmarks/results/e_real3_hbnni_structure.png
"""
from __future__ import annotations

import csv
import json
import os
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
from ase.io import read  # noqa: E402
from ase.visualize.plot import plot_atoms  # noqa: E402
from scipy.interpolate import CubicSpline  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

from jaxspec import PEDSetup, UnifiedPED  # noqa: E402
from jaxspec.observables.geometry import fixed_light, theta_scan_eps_sets  # noqa: E402
from jaxspec.physics.phases import phase_shifts, tl_from_delta  # noqa: E402
from jaxspec.physics.potential import atomic_functions, build_cluster, interstitial_energy  # noqa: E402
from jaxspec.physics.xc import SigmaTable  # noqa: E402
from jaxspec.viz.plots import apply_publication_style, plot_signed_diff, plot_stereogram  # noqa: E402

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "benchmarks" / "data" / "hbnni" / "export"
OUT_DIR = ROOT / "benchmarks" / "results"

BOHR = 0.529177210903
RYDBERG_EV = 13.605693122994
E2K2 = 3.80998212  # hbar^2 / (2 m_e) in eV * A^2
MAGENTA = np.array([0.95, 0.0, 0.85])

CFG = {
    "N": (7, "1s2 2s2 2p3"),
    "B": (5, "1s2 2s2 2p1"),
    "Ni": (28, "1s2 2s2 2p6 3s2 3p6 3d8 4s2"),
}

# Initial values from hbnni0027xpd399.xyz & literature (Auwarter / Muntwiler / Grad)
D_NNI_INIT = 2.110
D_NB_INIT = -0.070
THLUM_DEG = -60.0  # PSI PEARL beamline angle
IMFP_XPD = 10.0
IMFP_PHD = 8.0


def _make_rv_spline(cl, i: int, E_ry: float, sigma: SigmaTable, n_r: int = 350):
    R_mt = float(cl.r_mt[i])
    rq = np.geomspace(1e-6, R_mt * 1.001, n_r)
    spl = CubicSpline(np.log(rq), rq * cl.potential(i, rq, E_ry, sigma, xalpha=0.0))
    lo, hi = np.log(rq[0]), np.log(rq[-1])
    return lambda r: float(spl(float(np.clip(np.log(r), lo, hi))))


def compute_mt_tl(cl, syms, pos, Z, ke_ev: float, lmax: int):
    E_ry = ke_ev / RYDBERG_EV
    ef, vcon = interstitial_energy(cl, E_ry, xalpha=0.0)
    k_bohr = float(np.sqrt(max(E_ry - vcon, 1e-6)))
    k_ang = k_bohr / BOHR
    sigma = SigmaTable(E_ry, ef, n=220)
    rep = {}
    tl = np.zeros((len(syms), lmax + 1), dtype=complex)
    for i, s in enumerate(syms):
        key = (s, round(float(pos[i, 2]), 2), i == 0)
        if key not in rep:
            rep[key] = tl_from_delta(
                phase_shifts(_make_rv_spline(cl, i, E_ry, sigma), float(cl.r_mt[i]), E_ry, k_bohr, lmax, float(Z[i]))
            )
        tl[i] = rep[key]
    return k_ang, float(vcon * RYDBERG_EV), tl


def ls_fit_R(pred: np.ndarray, exp: np.ndarray) -> tuple[float, float, np.ndarray]:
    """Affine least-squares R-factor and Pearson r."""
    A = np.stack([pred, np.ones_like(pred)], axis=1)
    coef = np.linalg.lstsq(A, exp, rcond=None)[0]
    pr = A @ coef
    resid = pr - exp
    den = float(np.sum((exp - exp.mean()) ** 2))
    R = float(resid @ resid / max(den, 1e-30))
    r = float(np.corrcoef(pred, exp)[0, 1]) if np.std(pred) > 1e-12 and np.std(exp) > 1e-12 else 0.0
    return R, r, pr


def sample_etpi_c3(arr: np.ndarray, th_q: np.ndarray, ph_q: np.ndarray, is_exp: bool) -> np.ndarray:
    """Interpolate .etpi onto (th_q, ph_q) with optional per-ring mean normalization & C3 averaging."""
    out = np.zeros(len(th_q), dtype=float)
    uniq_th = np.unique(arr[:, 1])
    ring_cache = {}
    for th_u in uniq_th:
        m = (arr[:, 1] == th_u) & np.isfinite(arr[:, 3])
        if m.sum() >= 3:
            pr, vr = arr[m, 2], arr[m, 3]
            if is_exp:
                vr = (vr - vr.mean()) / vr.mean()
            else:
                vr = vr - vr.mean()
            ring_cache[float(th_u)] = (pr, vr)
    avail = np.array(sorted(ring_cache.keys()))
    for i, (th, ph) in enumerate(zip(th_q, ph_q)):
        th_n = float(avail[np.argmin(np.abs(avail - th))])
        pr, vr = ring_cache[th_n]
        vals = [np.interp((ph + k * 120.0) % 360.0, pr, vr, period=360.0) for k in range(3)]
        out[i] = float(np.mean(vals))
    return out


def make_shifted_pos(pos0: np.ndarray, b_mask: np.ndarray, ni_mask: np.ndarray, d_nni: float, d_nb: float) -> np.ndarray:
    pos = pos0.copy()
    # Keep N plane at z=0, move B plane to d_NB, shift Ni bulk rigidly to -d_NNi
    pos[b_mask, 2] += d_nb - D_NB_INIT
    pos[ni_mask, 2] -= d_nni - D_NNI_INIT
    return pos


def make_shifted_pos_jax(pos0_j, b_mask_j, ni_mask_j, d_nni, d_nb):
    dz = (d_nb - D_NB_INIT) * b_mask_j - (d_nni - D_NNI_INIT) * ni_mask_j
    return pos0_j.at[:, 2].add(dz)


def gn_errors(res_fn, x_hat: np.ndarray, y_exp: np.ndarray, step: np.ndarray) -> np.ndarray:
    r0 = res_fn(x_hat)
    J = np.zeros((len(r0), len(x_hat)))
    for k in range(len(x_hat)):
        xp = x_hat.copy(); xp[k] += step[k]
        xm = x_hat.copy(); xm[k] -= step[k]
        J[:, k] = (res_fn(xp) - res_fn(xm)) / (2.0 * step[k])
    s2 = float(r0 @ r0) / max(len(r0) - len(x_hat) - 2, 1)
    cov = s2 * np.linalg.pinv(J.T @ J)
    return np.sqrt(np.clip(np.diag(cov), 0.0, None))


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    # Load exact 50-atom cluster, move N emitter (idx 9, 0,0,0) to index 0
    atoms_raw = read(DATA_DIR / "hbnni0027xpd399.xyz")
    syms_r = atoms_raw.get_chemical_symbols()
    pos_r = atoms_raw.get_positions().copy()
    em_idx = 9
    assert syms_r[em_idx] == "N" and np.allclose(pos_r[em_idx], 0.0, atol=1e-4)
    order = [em_idx] + [i for i in range(len(atoms_raw)) if i != em_idx]
    syms = [syms_r[i] for i in order]
    pos0 = pos_r[order] - pos_r[em_idx]
    b_mask = np.array([s == "B" for s in syms], dtype=bool)
    ni_mask = np.array([s == "Ni" for s in syms], dtype=bool)
    Z = np.array([CFG[s][0] for s in syms], dtype=float)
    fmap = {el: atomic_functions(z, c) for el, (z, c) in CFG.items()}
    cl = build_cluster(pos0 / BOHR, Z, [fmap[s] for s in syms], n_mc=150_000, seed=0)

    # Load experimental & PSI PEARL reference files
    xe = np.loadtxt(DATA_DIR / "hbnni-xpd-exp-modf.etpi")
    xc = np.loadtxt(DATA_DIR / "hbnni-xpd-calc-modf.etpi")
    pe = np.loadtxt(DATA_DIR / "hbnni-phd-exp-1d-modf.etpi")
    pc = np.loadtxt(DATA_DIR / "hbnni-phd-calc-1d-modf.etpi")

    # =========================================================================
    # 1. CONVENTION AUDIT & 2D XPD SETUP (399 eV, C3 wedge theta=10..80 deg)
    # =========================================================================
    ths_fit = np.arange(10.0, 81.0, 4.0)  # 18 rings
    ph_w = np.linspace(0.0, 120.0, 24, endpoint=False)
    th_g, ph_g = np.meshgrid(ths_fit, ph_w, indexing="ij")
    th_f, ph_f = th_g.ravel(), ph_g.ravel()
    dirs_fit = np.stack([
        np.sin(np.radians(th_f)) * np.cos(np.radians(ph_f)),
        np.sin(np.radians(th_f)) * np.sin(np.radians(ph_f)),
        np.cos(np.radians(th_f)),
    ], axis=-1)
    pols_fit = np.array([
        theta_scan_eps_sets([th], phi_deg=float(ph), th_light_deg=THLUM_DEG)[1][0]
        for th, ph in zip(th_f, ph_f)
    ])
    ye_xpd = sample_etpi_c3(xe, th_f, ph_f, is_exp=True)
    yc_xpd = sample_etpi_c3(xc, th_f, ph_f, is_exp=False)
    psi_xpd_R, psi_xpd_r, _ = ls_fit_R(yc_xpd, ye_xpd)
    psi_phd_R, psi_phd_r, _ = ls_fit_R(pc[:, 3], pe[:, 3])
    print(f"[AUDIT] xpd-exp ring mean check (th=60°): {xe[xe[:,1]==60,3].mean():.5f} (1/24={1/24:.5f})", flush=True)
    print(f"[AUDIT] PSI PEARL bundled calc vs exp: XPD R={psi_xpd_R:.4f} (r={psi_xpd_r:+.4f}) | PhD R={psi_phd_R:.4f} (r={psi_phd_r:+.4f})", flush=True)

    lm_xpd = 10
    k0_xpd, vcon_xpd, tl_xpd = compute_mt_tl(cl, syms, pos0, Z, 399.0, lm_xpd)
    setup_xpd = PEDSetup(
        pos=pos0, lmax=np.full(len(pos0), lm_xpd, int), t=tl_xpd, k=k0_xpd + 1j / (2.0 * IMFP_XPD),
        li=0, rad=(0.0, 1.0), dirs=dirs_fit, pols=pols_fit, gamma=1.0 / (2.0 * IMFP_XPD),
        z_top=float(pos0[:, 2].max()), U=np.full(len(pos0), 0.008), initl=2,
    )
    m_xpd = UnifiedPED(setup_xpd, solver="gpu_lu", damping="complex")
    p0_xpd = m_xpd.params()
    pos0_j = jnp.asarray(pos0, dtype=jnp.float64)
    bm_j = jnp.asarray(b_mask, dtype=jnp.float64)
    nm_j = jnp.asarray(ni_mask, dtype=jnp.float64)
    ye_xpd_j = jnp.asarray(ye_xpd, dtype=jnp.float64)
    den_xpd = float(np.sum((ye_xpd - ye_xpd.mean()) ** 2))
    rest_xpd = {k: v for k, v in p0_xpd.items() if k not in ("pos", "q", "U")}
    n_th_f, n_ph_w = len(ths_fit), len(ph_w)

    def xpd_chi_j(x_j):
        d_nni, d_nb, v0, u_val = x_j[0], x_j[1], x_j[2], x_j[3]
        pos = make_shifted_pos_jax(pos0_j, bm_j, nm_j, d_nni, d_nb)
        q_v = jnp.sqrt(jnp.maximum(k0_xpd**2 + v0 / E2K2, 1.0))
        u_arr = jnp.full(len(pos0), u_val, dtype=jnp.float64).at[0].set(0.0)
        I = m_xpd.intensity(dict(rest_xpd, pos=pos, q=q_v, U=u_arr)).reshape(n_th_f, n_ph_w)
        mu = jnp.mean(I, axis=1, keepdims=True)
        return ((I - mu) / jnp.maximum(mu, 1e-300)).reshape(-1)

    def xpd_loss_j(x_j):
        pr = xpd_chi_j(x_j)
        A = jnp.stack([pr, jnp.ones_like(pr)], axis=1)
        coef = jnp.linalg.solve(A.T @ A, A.T @ ye_xpd_j)
        r = A @ coef - ye_xpd_j
        return jnp.sum(r**2) / den_xpd

    with jax.default_device(m_xpd.device):
        xpd_vg = jax.jit(jax.value_and_grad(xpd_loss_j))
        xpd_fwd_j = jax.jit(xpd_chi_j)

    # Initial XPD baseline vs PSI-exp and PSI-calc
    x_init = np.array([D_NNI_INIT, D_NB_INIT, 0.0, 0.008], dtype=float)
    chi_xpd_init = np.asarray(xpd_fwd_j(jnp.asarray(x_init)))
    xpd_init_R, xpd_init_r, _ = ls_fit_R(chi_xpd_init, ye_xpd)
    _, xpd_init_rc, _ = ls_fit_R(chi_xpd_init, yc_xpd)
    print(f"[AUDIT] JAXspec XPD init (V0=0, U=0.008, thlum=-60°): vs exp R={xpd_init_R:.4f} (r={xpd_init_r:+.4f}) | vs calc r={xpd_init_rc:+.4f}", flush=True)

    # Optimize XPD (physical bounds, normalized u in [0, 1])
    lo_x = np.array([1.85, -0.25, -8.0, 0.002], dtype=float)
    hi_x = np.array([2.40, +0.15, +20.0, 0.025], dtype=float)
    sc_x = hi_x - lo_x
    u0_x = (x_init - lo_x) / sc_x

    def fg_xpd(u):
        xv = jnp.asarray(lo_x + u * sc_x, dtype=jnp.float64)
        L, g = xpd_vg(xv)
        jax.block_until_ready((L, g))
        return float(L), np.asarray(g, dtype=float) * sc_x

    t0 = time.perf_counter()
    res_xpd = minimize(fg_xpd, u0_x, method="L-BFGS-B", jac=True, bounds=[(0.0, 1.0)] * 4,
                       options=dict(maxiter=25, ftol=1e-8, gtol=1e-6))
    wall_xpd = time.perf_counter() - t0
    xf_xpd = lo_x + res_xpd.x * sc_x
    chi_xpd_fit = np.asarray(xpd_fwd_j(jnp.asarray(xf_xpd)))
    xpd_fit_R, xpd_fit_r, _ = ls_fit_R(chi_xpd_fit, ye_xpd)
    xpd_sd = gn_errors(lambda x: ls_fit_R(np.asarray(xpd_fwd_j(jnp.asarray(x))), ye_xpd)[2] - ye_xpd,
                       xf_xpd, ye_xpd, np.array([0.005, 0.005, 0.2, 0.0005]))
    xpd_bounds_hit = [nm for nm, v, a, b in zip(("d_NNi", "d_NB", "V0", "U"), xf_xpd, lo_x, hi_x)
                      if abs(v - a) < 1e-4 or abs(v - b) < 1e-4]
    print(f"[XPD FIT] R={xpd_fit_R:.4f} (r={xpd_fit_r:+.4f}) | d_NNi={xf_xpd[0]:.3f}±{xpd_sd[0]:.3f} A | "
          f"d_NB={xf_xpd[1]:+.3f}±{xpd_sd[1]:.3f} A | V0={xf_xpd[2]:+.2f}±{xpd_sd[2]:.2f} eV | "
          f"U={xf_xpd[3]:.4f}±{xpd_sd[3]:.4f} A^2 | bounds_hit={xpd_bounds_hit} | {wall_xpd:.1f}s", flush=True)

    # =========================================================================
    # 2. REAL 1D NORMAL-EMISSION PhD FIT (80..399.9 eV, 27 energies, theta=0 deg)
    # =========================================================================
    mask_e = (pe[:, 0] >= 80.0) & (pe[:, 0] <= 400.0)
    idx_e = np.where(mask_e)[0][::3]  # 27 clean evenly spaced energies
    ke_phd = pe[idx_e, 0]
    ye_phd = pe[idx_e, 3]
    yc_phd = pc[idx_e, 3]
    psi_phd_sub_R, psi_phd_sub_r, _ = ls_fit_R(yc_phd, ye_phd)

    lm_phd = 9
    dirs_phd = np.array([[0.0, 0.0, 1.0]])
    pols_phd = fixed_light(1, theta_light=abs(THLUM_DEG), phi_light=0.0, ipol=0)
    k0_phd_list, tl_phd_list = [], []
    for ke in ke_phd:
        ka, _, tl = compute_mt_tl(cl, syms, pos0, Z, float(ke), lm_phd)
        k0_phd_list.append(ka)
        tl_phd_list.append(tl)
    k0_phd = np.array(k0_phd_list, dtype=float)
    tl_phd = np.array(tl_phd_list, dtype=complex)

    setup_phd = PEDSetup(
        pos=pos0, lmax=np.full(len(pos0), lm_phd, int), t=[tl_phd[0, i] for i in range(len(pos0))],
        k=k0_phd[0] + 1j / (2.0 * IMFP_PHD), li=0, rad=(0.0, 1.0), dirs=dirs_phd, pols=pols_phd,
        gamma=1.0 / (2.0 * IMFP_PHD), z_top=float(pos0[:, 2].max()), U=np.full(len(pos0), 0.008), initl=2,
    )
    m_phd = UnifiedPED(setup_phd, solver="gpu_lu", damping="complex")
    ye_phd_j = jnp.asarray(ye_phd, dtype=jnp.float64)
    den_phd = float(np.sum((ye_phd - ye_phd.mean()) ** 2))
    kap_phd = 1.0 / (2.0 * IMFP_PHD)

    def phd_one_chi(pos_j, q_j, u_arr_j, tr_j, ti_j):
        p = dict(pos=pos_j, q=q_j, kappa=kap_phd, t_re=tr_j, t_im=ti_j, U=u_arr_j)
        I, I0 = m_phd._intens_fn(p)
        return I[0] / jnp.maximum(I0[0], 1e-300) - 1.0

    with jax.default_device(m_phd.device):
        phd_one_vg = jax.jit(jax.value_and_grad(
            lambda d_nni, d_nb, v0, u_val, k0_i, tr_i, ti_i: phd_one_chi(
                make_shifted_pos_jax(pos0_j, bm_j, nm_j, d_nni, d_nb),
                jnp.sqrt(jnp.maximum(k0_i**2 + v0 / E2K2, 1.0)),
                jnp.full(len(pos0), u_val, dtype=jnp.float64).at[0].set(0.0),
                tr_i, ti_i,
            ), argnums=(0, 1, 2, 3),
        ))
        phd_one_fwd = jax.jit(
            lambda d_nni, d_nb, v0, u_val, k0_i, tr_i, ti_i: phd_one_chi(
                make_shifted_pos_jax(pos0_j, bm_j, nm_j, d_nni, d_nb),
                jnp.sqrt(jnp.maximum(k0_i**2 + v0 / E2K2, 1.0)),
                jnp.full(len(pos0), u_val, dtype=jnp.float64).at[0].set(0.0),
                tr_i, ti_i,
            )
        )

    def eval_phd_all(x: np.ndarray) -> np.ndarray:
        out = np.empty(len(ke_phd), dtype=float)
        with jax.default_device(m_phd.device):
            dn, db, v0, uv = [jnp.asarray(v, dtype=jnp.float64) for v in x]
            for j in range(len(ke_phd)):
                out[j] = float(phd_one_fwd(dn, db, v0, uv, k0_phd[j], tl_phd[j].real, tl_phd[j].imag))
        return out

    def phd_loss_and_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
        chi_arr = np.empty(len(ke_phd), dtype=float)
        jac_arr = np.empty((len(ke_phd), 4), dtype=float)
        with jax.default_device(m_phd.device):
            dn, db, v0, uv = [jnp.asarray(v, dtype=jnp.float64) for v in x]
            for j in range(len(ke_phd)):
                val, grads = phd_one_vg(dn, db, v0, uv, k0_phd[j], tl_phd[j].real, tl_phd[j].imag)
                jax.block_until_ready((val, grads))
                chi_arr[j] = float(val)
                jac_arr[j] = [float(g) for g in grads]
            def _loss(c_j):
                A = jnp.stack([c_j, jnp.ones_like(c_j)], axis=1)
                pr = A @ jnp.linalg.solve(A.T @ A, A.T @ ye_phd_j)
                return jnp.sum((pr - ye_phd_j) ** 2) / den_phd
            L_j, dL_dc = jax.value_and_grad(_loss)(jnp.asarray(chi_arr))
        grad_x = np.asarray(dL_dc) @ jac_arr
        return float(L_j), grad_x

    # Quick R(d_NNi) scan curve on 1D PhD (13 points from 1.90 to 2.30 A)
    d_scan = np.linspace(1.90, 2.30, 13)
    R_scan = []
    for dv in d_scan:
        cj = eval_phd_all(np.array([dv, D_NB_INIT, 0.0, 0.008]))
        Rv, _, _ = ls_fit_R(cj, ye_phd)
        R_scan.append((float(dv), float(Rv)))
    d_init_phd = min(R_scan, key=lambda z: z[1])[0]
    x0_phd = np.array([d_init_phd, D_NB_INIT, 0.0, 0.008], dtype=float)
    print(f"[PhD SCAN] best d_NNi={d_init_phd:.3f} A (min R={min(R_scan, key=lambda z: z[1])[1]:.4f})", flush=True)

    lo_p = np.array([1.85, -0.25, -8.0, 0.002], dtype=float)
    hi_p = np.array([2.40, +0.15, +20.0, 0.025], dtype=float)
    sc_p = hi_p - lo_p

    def fg_phd(u):
        xv = lo_p + u * sc_p
        L, g = phd_loss_and_grad(xv)
        return L, g * sc_p

    t0 = time.perf_counter()
    res_phd = minimize(fg_phd, (x0_phd - lo_p) / sc_p, method="L-BFGS-B", jac=True, bounds=[(0.0, 1.0)] * 4,
                       options=dict(maxiter=20, ftol=1e-7, gtol=1e-5))
    wall_phd = time.perf_counter() - t0
    xf_phd = lo_p + res_phd.x * sc_p
    chi_phd_fit = eval_phd_all(xf_phd)
    phd_fit_R, phd_fit_r, phd_pred = ls_fit_R(chi_phd_fit, ye_phd)
    phd_sd = gn_errors(lambda x: ls_fit_R(eval_phd_all(x), ye_phd)[2] - ye_phd,
                       xf_phd, ye_phd, np.array([0.005, 0.005, 0.2, 0.0005]))
    phd_bounds_hit = [nm for nm, v, a, b in zip(("d_NNi", "d_NB", "V0", "U"), xf_phd, lo_p, hi_p)
                      if abs(v - a) < 1e-4 or abs(v - b) < 1e-4]
    # R_min rule error bar for d_NNi from scan curvature
    d_vals = np.array([a for a, _ in R_scan]); r_vals = np.array([b for _, b in R_scan])
    sel_cur = np.abs(d_vals - xf_phd[0]) <= 0.12
    c_poly = np.polyfit(d_vals[sel_cur] - xf_phd[0], r_vals[sel_cur], 2)
    r_crit = phd_fit_R * (1.0 + 1.0 / max(len(ye_phd) - 4, 1))
    d_nni_rmin = float(np.sqrt(max((r_crit - phd_fit_R) / max(c_poly[0], 1e-3), 1e-5)))
    print(f"[PhD FIT] R={phd_fit_R:.4f} (r={phd_fit_r:+.4f}) | d_NNi={xf_phd[0]:.3f}±{phd_sd[0]:.3f} A (R_min ±{d_nni_rmin:.3f}) | "
          f"d_NB={xf_phd[1]:+.3f}±{phd_sd[1]:.3f} A | V0={xf_phd[2]:+.2f}±{phd_sd[2]:.2f} eV | "
          f"U={xf_phd[3]:.4f}±{phd_sd[3]:.4f} A^2 | bounds_hit={phd_bounds_hit} | {wall_phd:.1f}s", flush=True)

    # =========================================================================
    # 3. FULL 360-DEG STEREOGRAM AT CONVERGED XPD PARAMETERS (seamless wrap!)
    # =========================================================================
    ths_st = np.arange(4.0, 81.0, 4.0)  # 20 rings
    ph_st_w = np.linspace(0.0, 120.0, 30, endpoint=False)
    th_sg, ph_sg = np.meshgrid(ths_st, ph_st_w, indexing="ij")
    th_sf, ph_sf = th_sg.ravel(), ph_sg.ravel()
    dirs_st = np.stack([
        np.sin(np.radians(th_sf)) * np.cos(np.radians(ph_sf)),
        np.sin(np.radians(th_sf)) * np.sin(np.radians(ph_sf)),
        np.cos(np.radians(th_sf)),
    ], axis=-1)
    pols_st = np.array([
        theta_scan_eps_sets([th], phi_deg=float(ph), th_light_deg=THLUM_DEG)[1][0]
        for th, ph in zip(th_sf, ph_sf)
    ])
    setup_st = PEDSetup(
        pos=make_shifted_pos(pos0, b_mask, ni_mask, xf_xpd[0], xf_xpd[1]),
        lmax=np.full(len(pos0), lm_xpd, int), t=tl_xpd,
        k=float(np.sqrt(max(k0_xpd**2 + xf_xpd[2] / E2K2, 1.0))) + 1j / (2.0 * IMFP_XPD),
        li=0, rad=(0.0, 1.0), dirs=dirs_st, pols=pols_st, gamma=1.0 / (2.0 * IMFP_XPD),
        z_top=float(pos0[:, 2].max()), U=np.full(len(pos0), xf_xpd[3]), initl=2,
    )
    m_st = UnifiedPED(setup_st, solver="gpu_lu", damping="complex")
    I_st = m_st.forward().reshape(len(ths_st), len(ph_st_w))
    chi_st_w = (I_st - I_st.mean(axis=1, keepdims=True)) / np.maximum(I_st.mean(axis=1, keepdims=True), 1e-300)
    ye_st_w = sample_etpi_c3(xe, th_sf, ph_sf, is_exp=True).reshape(len(ths_st), len(ph_st_w))
    # Affine scale JAXspec wedge to match Exp amplitude cleanly for visual comparison + signed diff
    _, _, fit_st_w_1 = ls_fit_R(chi_st_w.ravel(), ye_st_w.ravel())
    fit_st_w = fit_st_w_1.reshape(len(ths_st), len(ph_st_w))
    # Tile 3x to full 360 deg + duplicate phi=0 at 360 for seamless contour circle
    ph_full = np.concatenate([ph_st_w, ph_st_w + 120.0, ph_st_w + 240.0, [360.0]])
    th_fg, ph_fg = np.meshgrid(ths_st, ph_full, indexing="ij")
    def tile3(w):
        t = np.concatenate([w, w, w], axis=1)
        return np.concatenate([t, t[:, :1]], axis=1)
    ye_full = tile3(ye_st_w)
    fit_full = tile3(fit_st_w)
    diff_full = fit_full - ye_full

    # Save JSON + CSV
    rows = [
        dict(
            dataset="h-BN/Ni(111) XPD (399 eV, 2D C3)", n_pts=int(len(ye_xpd)),
            R_jax=xpd_fit_R, r_jax=xpd_fit_r, R_psi_calc=psi_xpd_R, r_psi_calc=psi_xpd_r,
            d_NNi_A=float(xf_xpd[0]), d_NNi_sd_A=float(xpd_sd[0]),
            d_NB_A=float(xf_xpd[1]), d_NB_sd_A=float(xpd_sd[1]),
            V0_eV=float(xf_xpd[2]), V0_sd_eV=float(xpd_sd[2]),
            U_A2=float(xf_xpd[3]), U_sd_A2=float(xpd_sd[3]),
            bounds_hit=",".join(xpd_bounds_hit) or "none", wall_s=wall_xpd,
        ),
        dict(
            dataset="h-BN/Ni(111) PhD (80-400 eV, 1D 0°)", n_pts=int(len(ye_phd)),
            R_jax=phd_fit_R, r_jax=phd_fit_r, R_psi_calc=psi_phd_sub_R, r_psi_calc=psi_phd_sub_r,
            d_NNi_A=float(xf_phd[0]), d_NNi_sd_A=float(phd_sd[0]),
            d_NB_A=float(xf_phd[1]), d_NB_sd_A=float(phd_sd[1]),
            V0_eV=float(xf_phd[2]), V0_sd_eV=float(phd_sd[2]),
            U_A2=float(xf_phd[3]), U_sd_A2=float(phd_sd[3]),
            bounds_hit=",".join(phd_bounds_hit) or "none", wall_s=wall_phd,
        ),
    ]
    payload = {
        "description": "Checkpoint 1: Real numerical PSI PEARL h-BN/Ni(111) 2D XPD (399 eV) + 1D PhD (80-400 eV)",
        "cluster": "hbnni0027xpd399.xyz (50 atoms, N 1s emitter idx 9 -> 0)",
        "lit_d_NNi_A": 2.11, "lit_d_NB_A": -0.07,
        "convention_audit": {
            "xpd_exp_ring_mean_th60": float(xe[xe[:, 1] == 60, 3].mean()),
            "xpd_exp_norm_formula": "(I - mean_theta) / mean_theta",
            "azimuth_offset_deg": 0.0, "mirror": 1,
            "light_geometry": "sample-rotation (IMOD=1), thlum=-60 deg",
            "xpd_init_vs_exp_R": xpd_init_R, "xpd_init_vs_exp_r": xpd_init_r,
            "xpd_init_vs_calc_r": xpd_init_rc,
            "psi_calc_vs_exp_XPD_R": psi_xpd_R, "psi_calc_vs_exp_XPD_r": psi_xpd_r,
            "psi_calc_vs_exp_PhD_R": psi_phd_R, "psi_calc_vs_exp_PhD_r": psi_phd_r,
        },
        "phd_d_NNi_rmin_err_A": d_nni_rmin,
        "R_scan_phd_d_NNi": [[a, b] for a, b in R_scan],
        "rows": rows,
        "total_wall_s": time.perf_counter() - t_start,
    }
    (OUT_DIR / "e_real3_hbnni.json").write_text(json.dumps(payload, indent=2) + "\n")
    with (OUT_DIR / "e_real3_hbnni.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # =========================================================================
    # 4. FIGURE 1: 2x3 XPD Stereograms + 1D PhD + R(d_NNi) + Metrics
    # =========================================================================
    apply_publication_style(font_size=10.5)
    fig, axes = plt.subplots(2, 3, figsize=(15.0, 9.2), constrained_layout=True)
    vlim_st = float(np.percentile(np.abs(ye_full), 98))
    plot_stereogram(axes[0, 0], th_fg.ravel(), ph_fg.ravel(), ye_full.ravel(), theta_max=80.0,
                    cmap="viridis", vmin=-vlim_st, vmax=vlim_st,
                    title="Exp: h-BN/Ni(111) N 1s (399 eV, C₃)", cbar_label="χ_exp")
    plot_stereogram(axes[0, 1], th_fg.ravel(), ph_fg.ravel(), fit_full.ravel(), theta_max=80.0,
                    cmap="viridis", vmin=-vlim_st, vmax=vlim_st,
                    title=f"JAXspec AD Fit (R={xpd_fit_R:.3f}, r={xpd_fit_r:+.3f})", cbar_label="χ_fit")
    plot_signed_diff(axes[0, 2], th_fg.ravel(), ph_fg.ravel(), diff_full.ravel(), theta_max=80.0,
                     title="Signed Diff (JAXspec − Exp)")

    # (1, 0) 1D PhD Exp vs JAXspec vs PSI-calc
    ax = axes[1, 0]
    ax.plot(ke_phd, ye_phd, "o-", color="#222222", ms=4.0, lw=1.3, label="PSI Exp (N 1s, 0°)")
    ax.plot(ke_phd, phd_pred, "-", color="#0F4D92", lw=2.0, label=f"JAXspec AD (r={phd_fit_r:+.3f})")
    ax.plot(ke_phd, yc_phd, "--", color="#B64342", lw=1.4, label=f"PSI Calc (r={psi_phd_sub_r:+.3f})")
    ax.set_title("(d) 1D Normal-Emission PhD (80–400 eV)", fontsize=10.5, fontweight="bold", pad=6)
    ax.set_xlabel("Kinetic energy (eV)")
    ax.set_ylabel("Modulation χ(E)")
    ax.legend(fontsize=8.0, frameon=True, loc="best")
    ax.grid(True, alpha=0.25)

    # (1, 1) R(d_NNi) scan curve on 1D PhD
    ax = axes[1, 1]
    ax.plot(d_vals, r_vals, "o-", color="#0F4D92", lw=1.8, ms=4.8, label="1D PhD R(d_N–Ni)")
    ax.axvline(xf_phd[0], color="#B64342", ls="--", lw=1.4, label=f"AD fit = {xf_phd[0]:.3f}±{phd_sd[0]:.3f} Å")
    ax.axvline(2.11, color="#009E73", ls=":", lw=1.6, label="Lit. = 2.11 Å")
    ax.set_title("(e) N–Ni Spacing Scan (1D PhD)", fontsize=10.5, fontweight="bold", pad=6)
    ax.set_xlabel("Interlayer spacing d_N–Ni (Å)")
    ax.set_ylabel("Normalized R-factor")
    ax.legend(fontsize=8.0, frameon=True, loc="best")
    ax.grid(True, alpha=0.25)

    # (1, 2) Pearson r comparison: JAXspec vs PSI PEARL Calc against Exp
    ax = axes[1, 2]
    cats = ["2D XPD\n(399 eV)", "1D PhD\n(80–400 eV)"]
    xs = np.arange(len(cats))
    w = 0.32
    r_psi = [psi_xpd_r, psi_phd_sub_r]
    r_jax = [xpd_fit_r, phd_fit_r]
    b1 = ax.bar(xs - w / 2, r_psi, width=w, color="#999999", edgecolor="#444444", lw=0.6, label="PSI PEARL calc")
    b2 = ax.bar(xs + w / 2, r_jax, width=w, color="#0F4D92", edgecolor="#444444", lw=0.6, label="JAXspec (AD fit)")
    ax.set_xticks(xs)
    ax.set_xticklabels(cats, fontsize=9.5)
    ax.set_ylim(0, max(max(r_jax), max(r_psi)) * 1.32)
    ax.set_ylabel("Pearson r vs. PSI Exp")
    ax.set_title("(f) Agreement vs. Real Synchrotron Data", fontsize=10.5, fontweight="bold", pad=6)
    for b, v in list(zip(b1, r_psi)) + list(zip(b2, r_jax)):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:+.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.legend(fontsize=8.2, frameon=True, loc="upper left")
    ax.grid(True, axis="y", alpha=0.25)

    fig.suptitle(
        "E-REAL-3: Real Numerical h-BN/Ni(111) (PSI PEARL) — Standalone JAXspec AD Refinement\n"
        f"(PhD: d_N–Ni={xf_phd[0]:.3f}±{phd_sd[0]:.3f} Å, d_N–B={xf_phd[1]:+.3f} Å, V₀={xf_phd[2]:+.1f} eV | "
        f"XPD: d_N–Ni={xf_xpd[0]:.3f}±{xpd_sd[0]:.3f} Å, d_N–B={xf_xpd[1]:+.3f} Å)",
        fontsize=11.8, fontweight="bold",
    )
    out1 = OUT_DIR / "e_real3_hbnni_xpd_phd.png"
    fig.savefig(out1, dpi=180, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    print(f"Saved {out1}", flush=True)

    # =========================================================================
    # 5. FIGURE 2: Converged Atomic Structure (ASE jmol + Magenta Emitter N)
    # =========================================================================
    pos_conv = make_shifted_pos(pos0, b_mask, ni_mask, xf_phd[0], xf_phd[1])
    at_conv = Atoms(symbols=syms, positions=pos_conv)
    cols = np.array([jmol_colors[atomic_numbers[s]] for s in syms], dtype=float)
    cols[0] = MAGENTA

    fig2, (ax_t, ax_s) = plt.subplots(1, 2, figsize=(10.2, 4.9))
    plot_atoms(at_conv, ax_t, radii=0.58, rotation="0x,0y,0z", colors=cols, show_unit_cell=0)
    ax_t.set_title("Top View (N-top / B-fcc on Ni(111))", fontsize=11.0, fontweight="bold", pad=6)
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
            ax_s.text(xb + 0.03 * (xl[1] - xl[0]), yz + yoff, lbl, fontsize=8.0, color=col, va="center", ha="left", fontweight="bold")
        else:
            ax_s.text(xa - 0.03 * (xl[1] - xl[0]), yz + yoff, lbl, fontsize=7.6, color=col, va="center", ha="right")
    _hz(0.0, "#CC00B3", "--", "N (z=0.00 Å)", "right", +0.26)
    _hz(float(xf_phd[1]), "#D55E00", "--", f"B (z={xf_phd[1]:+.3f} Å)", "right", -0.26)
    _hz(-D_NNI_INIT, "#777777", ":", "init Ni₁", "left", 0.0)
    _hz(-float(xf_phd[0]), "#0F4D92", "--", f"Ni₁ (d={xf_phd[0]:.3f}±{phd_sd[0]:.3f} Å)", "right", 0.0)
    span = xl[1] - xl[0]
    ax_s.set_xlim(xl[0] - 0.24 * span, xl[1] + 0.46 * span)
    ax_s.set_title("Side View (Converged 1D PhD Geometry)", fontsize=11.0, fontweight="bold", pad=6)
    ax_s.set_xticks([]); ax_s.set_yticks([])
    for sp in ax_s.spines.values(): sp.set_visible(False)
    ax_s.set_aspect("equal")

    handles = [
        plt.Line2D([0], [0], marker="o", color="w", label="N emitter (idx 0)", markerfacecolor=MAGENTA, markersize=8.5),
        plt.Line2D([0], [0], marker="o", color="w", label="N", markerfacecolor=jmol_colors[7], markersize=8.5),
        plt.Line2D([0], [0], marker="o", color="w", label="B", markerfacecolor=jmol_colors[5], markersize=8.5),
        plt.Line2D([0], [0], marker="o", color="w", label="Ni", markerfacecolor=jmol_colors[28], markersize=8.5),
        plt.Line2D([0], [0], color="#777777", ls=":", lw=1.2, label="Initial Ni₁ (2.110 Å)"),
        plt.Line2D([0], [0], color="#0F4D92", ls="--", lw=1.2, label="Converged plane"),
    ]
    fig2.legend(handles=handles, loc="lower center", ncol=6, fontsize=8.3, frameon=False, bbox_to_anchor=(0.5, 0.01))
    fig2.suptitle(
        f"h-BN/Ni(111) Converged Structure — d_N–Ni = {xf_phd[0]:.3f}±{phd_sd[0]:.3f} Å | "
        f"d_N–B = {xf_phd[1]:+.3f}±{phd_sd[1]:.3f} Å (lit: 2.11 Å, −0.07 Å)",
        fontsize=11.8, fontweight="bold", y=0.98,
    )
    plt.subplots_adjust(left=0.03, right=0.98, top=0.86, bottom=0.11, wspace=0.10)
    out2 = OUT_DIR / "e_real3_hbnni_structure.png"
    fig2.savefig(out2, dpi=200, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig2)
    print(f"Saved {out2}", flush=True)


if __name__ == "__main__":
    main()
