#!/usr/bin/env python3
"""System 4 — Boron-Doped Diamond(111) C 1s (610 eV) End-to-End AD Refinement.

Paper: H. Tomita et al., Nat. Commun. 17, 3482 (2026), DOI 10.1038/s41467-026-70231-7.
Uses standalone JAXspec (HL, mt_zero='continuous', gmres_gpu, bulk sphere gamma=0,
movable_cluster_geometry, exact reverse-mode AD via L-BFGS-B).

Refined parameters (4 free, interior-bounded):
  - V0_eV    : inner potential [eV] (AD wrt q(V0) + outer Snell refresh)
  - IMFP_A   : inelastic mean free path [A] (cross-checks Tomita 2026's 14 A)
  - U_iso_A2 : isotropic Debye-Waller MSD [A^2]
  - strain   : isotropic lattice strain a = 3.567 * (1 + strain)

After AD refinement on R=8.0 A, lmax=9 (202/216 atoms), evaluates the converged
parameters at R=10.0 A, lmax=10 (379/405 atoms, n_max=49,005) via chunked RTR
(chunk_size=4096) on the 4 GiB RTX A500 GPU!

Saves:
  benchmarks/results/e_real4_bdiamond_ad.json
  benchmarks/results/e_real4_bdiamond_ad.png
"""
from __future__ import annotations

import gc
import json
import os
import time
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import jax
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize

from jaxspec import PEDSetup, UnifiedPED
from jaxspec.observables.geometry import movable_cluster_geometry
from jaxspec.physics.atoms import solve_atom
from jaxspec.physics.phases import phase_shifts, radial_dipole_integrals, tl_from_delta
from jaxspec.physics.potential import BOHR, atomic_functions, build_cluster, interstitial_energy
from jaxspec.physics.xc import SigmaTable

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "benchmarks" / "data" / "bdiamond"
OUT_DIR = ROOT / "benchmarks" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

RY = 13.605693122994
A_DIAM = 3.567
E_KIN = 610.0
BETA_DEG = 85.0
Z_MIN = -0.5
R_OPT = 8.0
LMAX_OPT = 9
R_BIG = 10.0
LMAX_BIG = 10
TH_MAX = 70.0
TH_STEP_OPT = 4.0   # 18 pts -> fast AD iterations
PH_STEP_OPT = 4.0   # 16 pts in [30..90] -> 288 dirs/site (blazing fast GMRES AD!)
TH_STEP_EVAL = 2.0  # 36 pts for final high-res evaluation & plotting
PH_STEP_EVAL = 2.0  # 31 pts in [30..90]
C_CFG = (6, "[He] 2s2 2p2")

PARAM_NAMES = ["V0_eV", "IMFP_A", "U_iso_A2", "strain"]
X_INIT = np.array([10.0, 14.0, 0.0020, 0.0], dtype=np.float64)
BOUNDS = [(0.5, 35.0), (6.0, 28.0), (0.0002, 0.020), (-0.05, 0.05)]
SCALES = np.array([5.0, 4.0, 0.003, 0.01], dtype=np.float64)


def build_diamond_111_cluster(site: str, radius: float, z_min: float = Z_MIN):
    a = A_DIAM
    lat_vecs = np.array([[0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]]) * a
    basis = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]) * a
    z_hat = np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0)
    y_hat = np.array([1.0, 1.0, -2.0]) / np.sqrt(6.0)
    x_hat = np.cross(y_hat, z_hat)
    R_mat = np.vstack([x_hat, y_hat, z_hat])
    origin = basis[0] if site == "A" else basis[1]
    pts = []
    nlim = int(radius / 2.0) + 3
    for i in range(-nlim, nlim + 1):
        for j in range(-nlim, nlim + 1):
            for k in range(-nlim, nlim + 1):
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


def compute_diamond_phases(v0_ev: float, lmax: int):
    pos_bulk = build_diamond_111_cluster("A", radius=5.5, z_min=-5.5)
    c_fn = atomic_functions(*C_CFG)
    cl = build_cluster(pos_bulk / BOHR, np.full(len(pos_bulk), 6.0), [c_fn] * len(pos_bulk), n_mc=100_000, seed=0)
    E_ry = (E_KIN + v0_ev) / RY
    ef, vcon = interstitial_energy(cl, E_ry, xalpha=0.0, xc="hl")
    sig = SigmaTable(E_ry, ef, n=220)
    kb = float(np.sqrt(max(E_ry - vcon, 1e-6)))
    R = float(cl.r_mt[0])
    rq = np.geomspace(1e-6, R * 1.001, 350)
    sp = CubicSpline(np.log(rq), rq * cl.potential(0, rq, E_ry, sig, xalpha=0.0, xc="hl", mt_zero="continuous"))
    lo, hi = np.log(rq[0]), np.log(rq[-1])
    rv_c = lambda r: float(sp(float(np.clip(np.log(r), lo, hi))))
    d_c = phase_shifts(rv_c, R, E_ry, kb, lmax, 6.0)
    c_atom = solve_atom(*C_CFG)
    _, r_p = radial_dipole_integrals(c_atom.r, c_atom.orbitals["1s"], rv_c, R, E_ry, kb, 0, 6.0)
    return tl_from_delta(d_c), (0.0, float(r_p)), kb / BOHR, float(vcon * RY)


def unfold_c3v_jax(I_w, phis_w, phis_full, phi_mirror=90.0):
    d = (phis_full - phi_mirror + 60.0) % 120.0 - 60.0
    pf = phi_mirror - np.abs(d)
    dphi = float(phis_w[1] - phis_w[0])
    fp = np.clip((pf - phis_w[0]) / dphi, 0.0, len(phis_w) - 1.0 - 1e-9)
    ip0 = np.floor(fp).astype(int)
    wp = fp - ip0
    ip1 = np.minimum(ip0 + 1, len(phis_w) - 1)
    return (1.0 - wp)[None, :] * I_w[:, ip0] + wp[None, :] * I_w[:, ip1]


def make_projector_jax(thetas, phis_full, mask_bool):
    """Differentiable bilinear projector directly onto masked 361x361 pixels."""
    yy, xx = np.where(mask_bool)
    dx = xx - 180.0
    dy = -(yy - 180.0)
    th = np.clip(0.5 * np.hypot(dx, dy), thetas[0], thetas[-1] - 1e-9)
    ph = np.degrees(np.arctan2(dy, dx)) % 360.0
    dth = float(thetas[1] - thetas[0])
    dph = float(phis_full[1] - phis_full[0])
    n_th, n_ph = len(thetas), len(phis_full)
    ft = (th - thetas[0]) / dth
    fp = ph / dph
    it0 = np.clip(np.floor(ft).astype(int), 0, n_th - 2)
    ip0 = np.floor(fp).astype(int) % n_ph
    it1 = it0 + 1
    ip1 = (ip0 + 1) % n_ph
    wt = ft - it0
    wp = fp - np.floor(fp)
    w00 = (1.0 - wt) * (1.0 - wp)
    w01 = (1.0 - wt) * wp
    w10 = wt * (1.0 - wp)
    w11 = wt * wp

    def proj(I_full):
        return (
            w00 * I_full[it0, ip0]
            + w01 * I_full[it0, ip1]
            + w10 * I_full[it1, ip0]
            + w11 * I_full[it1, ip1]
        )

    return proj


def n01_np(v):
    return (v - v.min()) / max(v.max() - v.min(), 1e-30)


def n01_jax(v):
    lo = jnp.min(v)
    hi = jnp.max(v)
    return (v - lo) / jnp.maximum(hi - lo, 1e-30)


def metrics_01(pred, ref):
    p01 = n01_np(pred)
    q01 = n01_np(ref)
    rq = float(np.sum((p01 - q01) ** 2) / max(np.sum(p01**2 + q01**2), 1e-30))
    r = float(np.corrcoef(pred, ref)[0, 1])
    return {"R_quad_01": rq, "r": r}


def build_diamond_solvers(radius, lmax, t_c, rad_t, k_mt, imfp0, u0, thetas, phis_w, v0_ev, chunk_size=None):
    th_g, ph_g = np.meshgrid(thetas, phis_w, indexing="ij")
    dirs, pols, trans = movable_cluster_geometry(th_g, ph_g, beta_deg=BETA_DEG, v0_ev=v0_ev, e_kin_ev=E_KIN)
    trans_2d = jnp.asarray(trans.reshape(th_g.shape))
    kap = 1.0 / (2.0 * imfp0)
    solvers = []
    for site in ["A", "B"]:
        pos = build_diamond_111_cluster(site, radius, Z_MIN)
        nat = len(pos)
        u_arr = np.full(nat, u0, float)
        u_arr[0] = 0.0
        s = PEDSetup(
            pos=pos,
            lmax=np.full(nat, lmax, int),
            t=[t_c] * nat,
            k=k_mt + 1j * kap,
            li=0,
            rad=rad_t,
            dirs=dirs,
            pols=pols,
            gamma=0.0,
            z_top=0.0,
            U=u_arr,
            initl=0,
            rad_convention="exact",
        )
        m = UnifiedPED(s, solver="gmres_gpu", damping="complex", tol=1e-8, chunk_size=chunk_size)
        solvers.append({
            "site": site,
            "pos0": jnp.asarray(pos),
            "em_mask": jnp.asarray(np.r_[0.0, np.ones(nat - 1)]),
            "model": m,
            "p0": m.params(),
            "nat": nat,
        })
    return solvers, trans_2d, th_g.shape


def main():
    t_all = time.perf_counter()
    exp_img = np.load(DATA_DIR / "fig2c_exp.npy")[2:, 2:]
    sim_img = np.load(DATA_DIR / "fig2c_sim.npy")[2:, 2:]
    y, x = np.mgrid[0:361, 0:361]
    rr = np.hypot(x - 180.0, y - 180.0)
    mask_exp = (exp_img > 0) & np.isfinite(exp_img) & (rr <= 138.0)
    exp_v = exp_img[mask_exp]
    sim_v = sim_img[mask_exp]
    exp_01_j = jnp.asarray(n01_np(exp_v))

    t_c0, rad_t0, k_mt0, vcon0 = compute_diamond_phases(X_INIT[0], LMAX_OPT)
    print(f"=== System 4: Diamond(111) C 1s AD Refinement (vcon={vcon0:.2f} eV, k0={k_mt0:.4f} A^-1) ===", flush=True)

    thetas_opt = np.arange(0.0, TH_MAX + 1e-9, TH_STEP_OPT)
    phis_w_opt = np.arange(30.0, 90.0 + 1e-9, PH_STEP_OPT)
    phis_f_opt = np.arange(0.0, 360.0, PH_STEP_OPT)
    proj_opt = make_projector_jax(thetas_opt, phis_f_opt, mask_exp)

    thetas_ev = np.arange(0.0, TH_MAX + 1e-9, TH_STEP_EVAL)
    phis_w_ev = np.arange(30.0, 90.0 + 1e-9, PH_STEP_EVAL)
    phis_f_ev = np.arange(0.0, 360.0, PH_STEP_EVAL)
    proj_ev = make_projector_jax(thetas_ev, phis_f_ev, mask_exp)

    solvers_opt, trans_opt, shape_opt = build_diamond_solvers(
        R_OPT, LMAX_OPT, t_c0, rad_t0, k_mt0, X_INIT[1], X_INIT[2], thetas_opt, phis_w_opt, X_INIT[0]
    )

    def predict_grid(x_vec, solvers, trans_2d, shape_2d, phis_w, phis_f, vcon_ref):
        v0, imfp, u_iso, strain = x_vec[0], x_vec[1], x_vec[2], x_vec[3]
        q_val = jnp.sqrt(jnp.maximum((E_KIN + v0 - vcon_ref) / RY, 1e-6)) / BOHR
        kap_val = 1.0 / (2.0 * imfp)
        I_acc = jnp.zeros((shape_2d[0], len(phis_f)), dtype=jnp.float64)
        for entry in solvers:
            p0 = entry["p0"]
            pos_new = (1.0 + strain) * entry["pos0"]
            u_new = u_iso * entry["em_mask"]
            p = dict(p0, pos=pos_new, q=q_val, kappa=kap_val, U=u_new)
            Iw = entry["model"].intensity(p).reshape(shape_2d) * trans_2d
            I_acc = I_acc + 0.5 * unfold_c3v_jax(Iw, phis_w, phis_f, 90.0)
        return I_acc

    def loss_fn(x_vec):
        Ig = predict_grid(x_vec, solvers_opt, trans_opt, shape_opt, phis_w_opt, phis_f_opt, vcon0)
        pv = proj_opt(Ig)
        p01 = n01_jax(pv)
        return jnp.sum((p01 - exp_01_j) ** 2) / jnp.maximum(jnp.sum(p01**2 + exp_01_j**2), 1e-30)

    vg = jax.jit(jax.value_and_grad(loss_fn))
    f_only = jax.jit(loss_fn)

    # 1. Exact reverse-mode AD vs central FD verification
    x0_j = jnp.asarray(X_INIT)
    val0, g0 = vg(x0_j)
    jax.block_until_ready((val0, g0))
    g0_np = np.asarray(g0, float)
    fd_checks = {}
    max_rel_err = 0.0
    print(f"  Initial loss R_quad_01 (4 deg grid) = {float(val0):.6f}; AD vs central FD check:", flush=True)
    for i, (nm, sc) in enumerate(zip(PARAM_NAMES, SCALES)):
        h = 1e-4 * sc
        xp, xm = X_INIT.copy(), X_INIT.copy()
        xp[i] += h; xm[i] -= h
        fd = (float(f_only(jnp.asarray(xp))) - float(f_only(jnp.asarray(xm)))) / (2.0 * h)
        rel = abs(g0_np[i] - fd) / max(abs(fd), 1e-10)
        max_rel_err = max(max_rel_err, rel)
        fd_checks[nm] = {"ad": float(g0_np[i]), "fd": float(fd), "rel_err": float(rel)}
        print(f"    {nm:10s}: AD={g0_np[i]:+.6e}  FD={fd:+.6e}  rel_err={rel:.2e}", flush=True)
    assert max_rel_err < 1e-3, f"AD vs FD check failed: max_rel_err={max_rel_err:.2e}"

    # 2. L-BFGS-B optimization
    history = []
    def obj(u):
        x = u * SCALES
        v, g = vg(jnp.asarray(x))
        jax.block_until_ready((v, g))
        vf = float(v)
        gf = np.asarray(g, float) * SCALES
        history.append({"iter": len(history), "R_quad_01": vf, "x": [float(z) for z in x]})
        print(f"  [iter {len(history)-1:2d}] R_01={vf:.5f}  V0={x[0]:5.2f}  IMFP={x[1]:5.2f}  U={x[2]:.5f}  strain={x[3]:+.5f}", flush=True)
        return vf, gf

    u_bounds = [(lo / s, hi / s) for (lo, hi), s in zip(BOUNDS, SCALES)]
    res_opt = minimize(obj, X_INIT / SCALES, method="L-BFGS-B", jac=True, bounds=u_bounds,
                       options={"maxiter": 10, "ftol": 1e-7, "gtol": 1e-5})
    x_fit = res_opt.x * SCALES
    bounds_hit = []
    for nm, val, (lo, hi) in zip(PARAM_NAMES, x_fit, BOUNDS):
        if val <= lo + 1e-6 * (hi - lo) or val >= hi - 1e-6 * (hi - lo):
            bounds_hit.append(nm)
    print(f"  Converged in {len(history)} evals ({res_opt.message}); bounds_hit={bounds_hit}", flush=True)

    # 3. Gauss-Newton 1-sigma uncertainties at x_fit (reusing warm solvers_opt)
    def eval_opt_v(xv):
        return np.asarray(proj_opt(predict_grid(jnp.asarray(xv), solvers_opt, trans_opt, shape_opt, phis_w_opt, phis_f_opt, vcon0)), float)

    resid = n01_np(eval_opt_v(x_fit)) - n01_np(exp_v)
    J_cols = []
    for i, sc in enumerate(SCALES):
        h = 1e-3 * sc
        xp, xm = x_fit.copy(), x_fit.copy()
        xp[i] = min(xp[i] + h, BOUNDS[i][1])
        xm[i] = max(xm[i] - h, BOUNDS[i][0])
        J_cols.append((n01_np(eval_opt_v(xp)) - n01_np(eval_opt_v(xm))) / (xp[i] - xm[i]))
    J = np.column_stack(J_cols)
    s2 = float(np.sum(resid**2) / max(len(resid) - len(x_fit), 1))
    cov = s2 * np.linalg.pinv(J.T @ J)
    sigma = np.sqrt(np.maximum(np.diag(cov), 0.0))

    for entry in solvers_opt:
        del entry["model"]
    gc.collect(); jax.clear_caches()

    # 4. High-res evaluation (2 deg grid) at R=8 A (init & fit) and scaled-up R=10 A, lmax=10 (chunk_size=4096)!
    t_c_fit8, rad_fit8, k_fit8, vcon_fit8 = compute_diamond_phases(float(x_fit[0]), LMAX_OPT)
    # Forward baseline (V0=0, IMFP=14, U=0.002, strain=0)
    t_c_f0, rad_f0, k_f0, vcon_f0 = compute_diamond_phases(0.0, LMAX_OPT)
    s_fwd, tr_fwd, sh_fwd = build_diamond_solvers(R_OPT, LMAX_OPT, t_c_f0, rad_f0, k_f0, 14.0, 0.0020, thetas_ev, phis_w_ev, 0.0)
    I_fwd_2d = np.asarray(predict_grid(jnp.array([0.0, 14.0, 0.0020, 0.0]), s_fwd, tr_fwd, sh_fwd, phis_w_ev, phis_f_ev, vcon_f0), float)
    for e in s_fwd:
        del e["model"]
    gc.collect(); jax.clear_caches()

    s_fit8, tr_fit8, sh_fit8 = build_diamond_solvers(R_OPT, LMAX_OPT, t_c_fit8, rad_fit8, k_fit8, float(x_fit[1]), float(x_fit[2]), thetas_ev, phis_w_ev, float(x_fit[0]))
    I_fit8_2d = np.asarray(predict_grid(jnp.asarray(x_fit), s_fit8, tr_fit8, sh_fit8, phis_w_ev, phis_f_ev, vcon_fit8), float)
    for e in s_fit8:
        del e["model"]
    gc.collect(); jax.clear_caches()

    t_c_fit10, rad_fit10, k_fit10, vcon_fit10 = compute_diamond_phases(float(x_fit[0]), LMAX_BIG)
    ts10 = time.perf_counter()
    s_fit10, tr_fit10, sh_fit10 = build_diamond_solvers(
        R_BIG, LMAX_BIG, t_c_fit10, rad_fit10, k_fit10, float(x_fit[1]), float(x_fit[2]),
        thetas_ev, phis_w_ev, float(x_fit[0]), chunk_size=4096
    )
    I_fit10_2d = np.asarray(predict_grid(jnp.asarray(x_fit), s_fit10, tr_fit10, sh_fit10, phis_w_ev, phis_f_ev, vcon_fit10), float)
    dt_r10 = time.perf_counter() - ts10
    n_max_10 = max(e["nat"] for e in s_fit10) * (LMAX_BIG + 1) ** 2
    for e in s_fit10:
        del e["model"]
    gc.collect(); jax.clear_caches()

    pv_fwd = np.asarray(proj_ev(jnp.asarray(I_fwd_2d)), float)
    pv_fit8 = np.asarray(proj_ev(jnp.asarray(I_fit8_2d)), float)
    pv_fit10 = np.asarray(proj_ev(jnp.asarray(I_fit10_2d)), float)

    m_es = metrics_01(sim_v, exp_v)
    m_fwd_e = metrics_01(pv_fwd, exp_v); m_fwd_s = metrics_01(pv_fwd, sim_v)
    m_f8_e = metrics_01(pv_fit8, exp_v); m_f8_s = metrics_01(pv_fit8, sim_v)
    m_f10_e = metrics_01(pv_fit10, exp_v); m_f10_s = metrics_01(pv_fit10, sim_v)

    a_fit = A_DIAM * (1.0 + float(x_fit[3]))
    print(f"\n=== FINAL DIAMOND(111) C 1s AD REFINEMENT SUMMARY (wall={time.perf_counter()-t_all:.1f}s) ===", flush=True)
    print(f"  Paper Sim (TMSP, R=20 A)  vs Exp: R_01={m_es['R_quad_01']:.4f}, r={m_es['r']:+.4f}")
    print(f"  JAXspec Forward (R=8,l=9) vs Exp: R_01={m_fwd_e['R_quad_01']:.4f}, r={m_fwd_e['r']:+.4f} | vs Sim: r={m_fwd_s['r']:+.4f}")
    print(f"  JAXspec AD Fit  (R=8,l=9) vs Exp: R_01={m_f8_e['R_quad_01']:.4f}, r={m_f8_e['r']:+.4f} | vs Sim: r={m_f8_s['r']:+.4f}")
    print(f"  JAXspec AD Fit (R=10,l=10)vs Exp: R_01={m_f10_e['R_quad_01']:.4f}, r={m_f10_e['r']:+.4f} | vs Sim: r={m_f10_s['r']:+.4f} (n={n_max_10}, {dt_r10:.1f}s)")
    print(f"  Refined parameters (bounds_hit={bounds_hit}):")
    for nm, v, sg in zip(PARAM_NAMES, x_fit, sigma):
        print(f"    {nm:10s} = {v:+.5f} +/- {sg:.5f}")
    print(f"    a_fit      = {a_fit:.4f} +/- {A_DIAM*sigma[3]:.4f} A (lit: {A_DIAM:.4f} A)")

    out_json = {
        "system": "Boron-doped diamond C 1s (Tomita et al., Nat. Commun. 17, 3482, 2026)",
        "doi": "10.1038/s41467-026-70231-7",
        "wall_s": round(time.perf_counter() - t_all, 2),
        "r10_eval_wall_s": round(dt_r10, 2),
        "r10_n_max": int(n_max_10),
        "n_evals": len(history),
        "converged": bool(res_opt.success),
        "message": str(res_opt.message),
        "bounds_hit": bounds_hit,
        "ad_vs_fd": fd_checks,
        "max_ad_fd_rel_err": float(max_rel_err),
        "params_init": dict(zip(PARAM_NAMES, [float(v) for v in X_INIT])),
        "params_fit": dict(zip(PARAM_NAMES, [float(v) for v in x_fit])),
        "params_sigma": dict(zip(PARAM_NAMES, [float(v) for v in sigma])),
        "a_fit_A": float(a_fit),
        "a_sigma_A": float(A_DIAM * sigma[3]),
        "metrics": {
            "paper_sim_vs_exp": m_es,
            "jax_fwd_r8_vs_exp": m_fwd_e, "jax_fwd_r8_vs_sim": m_fwd_s,
            "jax_ad_r8_vs_exp": m_f8_e, "jax_ad_r8_vs_sim": m_f8_s,
            "jax_ad_r10_vs_exp": m_f10_e, "jax_ad_r10_vs_sim": m_f10_s,
        },
        "history": history,
    }
    json_p = OUT_DIR / "e_real4_bdiamond_ad.json"
    json_p.write_text(json.dumps(out_json, indent=2))

    # Build 361x361 images for plotting
    def fill_img(pv):
        im = np.full_like(exp_img, np.nan, dtype=np.float64)
        im[mask_exp] = n01_np(pv)
        return im

    fig = plt.figure(figsize=(18.2, 4.7), constrained_layout=True)
    gs = fig.add_gridspec(1, 5, width_ratios=[1.0, 1.0, 1.0, 1.0, 0.95])
    cmap = plt.cm.inferno.copy(); cmap.set_bad("white")
    panels = [
        (0, "Exp. (Tomita 2026 Fig. 2c)", fill_img(exp_v), "C 1s, 610 eV, BL25SU\n(unpol., 5° grazing)"),
        (1, "Paper Sim. (TMSP, R=20 Å)", fill_img(sim_v), f"vs Exp: R={m_es['R_quad_01']:.3f}, r={m_es['r']:+.3f}\n(bulk sphere, IMFP=14 Å)"),
        (2, "JAXspec Forward (R=8 Å, l=9)", fill_img(pv_fwd), f"vs Exp: R={m_fwd_e['R_quad_01']:.3f}, r={m_fwd_e['r']:+.3f}\nvs Sim: r={m_fwd_s['r']:+.3f} (V₀=0)"),
        (3, "JAXspec AD Fit (R=10 Å, l=10)", fill_img(pv_fit10), f"vs Exp: R={m_f10_e['R_quad_01']:.3f}, r={m_f10_e['r']:+.3f}\nvs Sim: r={m_f10_s['r']:+.3f} (n={n_max_10:,})"),
    ]
    for col, title, im, badge in panels:
        ax = fig.add_subplot(gs[0, col])
        h = ax.imshow(im, cmap=cmap, vmin=0.0, vmax=1.0, origin="upper")
        for th_r in [15, 30, 45, 60]:
            ax.add_patch(plt.Circle((180, 180), 2 * th_r, fill=False, color="white", lw=0.52, ls="--", alpha=0.55))
            if th_r in (30, 60):
                ax.text(180 + 2 * th_r * 0.72, 180 - 2 * th_r * 0.72, f"{th_r}°", color="white", fontsize=6.8, ha="left", va="bottom", alpha=0.88)
        ax.set_xlim(35, 325); ax.set_ylim(325, 35); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(title, fontsize=9.6, fontweight="bold", pad=6)
        ax.text(0.5, -0.04, badge, transform=ax.transAxes, ha="center", va="top",
                fontsize=7.6, bbox=dict(boxstyle="round,pad=0.22", fc="#f4f4f6", ec="#bbbbcc", lw=0.7))

    # Side-view converged diamond(111) structure panel
    ax_s = fig.add_subplot(gs[0, 4])
    pos_A_fit = build_diamond_111_cluster("A", 5.5, -0.5) * (1.0 + float(x_fit[3]))
    sl = np.abs(pos_A_fit[:, 1]) < 2.2
    for j in np.where(sl)[0]:
        col_a = "#e03be0" if j == 0 else "#4a5568"
        sz = 180 if j == 0 else 95
        ax_s.scatter(pos_A_fit[j, 0], pos_A_fit[j, 2], s=sz, c=col_a, edgecolors="k", linewidths=0.5, zorder=3 if j == 0 else 2)
    ax_s.set_xlim(-5.2, 5.2); ax_s.set_ylim(-0.8, 5.6)
    ax_s.set_xlabel("x [Å]", fontsize=8.5); ax_s.set_ylabel("z [Å] ([111])", fontsize=8.5)
    ax_s.set_title("Converged Structure\n(Diamond(111), side view)", fontsize=9.6, fontweight="bold", pad=6)
    ax_s.text(0.5, -0.04, f"V₀={x_fit[0]:.1f}±{sigma[0]:.1f} eV | IMFP={x_fit[1]:.1f}±{sigma[1]:.1f} Å\na={a_fit:.3f}±{A_DIAM*sigma[3]:.3f} Å | U={x_fit[2]:.4f} Å²",
              transform=ax_s.transAxes, ha="center", va="top",
              fontsize=7.2, bbox=dict(boxstyle="round,pad=0.22", fc="#f4f4f6", ec="#bbbbcc", lw=0.7))

    fig.colorbar(h, ax=fig.axes[:4], shrink=0.76, pad=0.012, label="Normalized Intensity [0, 1]")
    fig.suptitle(
        f"System 4: Diamond(111) C 1s (610 eV) — AD Refinement & Chunked-RTR Scale-Up (R_01: {m_fwd_e['R_quad_01']:.3f} → {m_f10_e['R_quad_01']:.3f}, r={m_f10_e['r']:+.3f})",
        fontsize=11.1, fontweight="bold"
    )
    fig_p = OUT_DIR / "e_real4_bdiamond_ad.png"
    fig.savefig(fig_p, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {json_p}\nSaved: {fig_p}", flush=True)


if __name__ == "__main__":
    main()
