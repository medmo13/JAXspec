#!/usr/bin/env python3
"""Benchmark D (v0.4.2) — Real 2D Synchrotron PhD: h-BN/Ni(111) (P = 12, Dead-Free, Leak-Free CV).

Fixes in v0.4.2:
  - Removes dead zero-sensitivity parameters (``d23_Ni``, ``dy_shift``) -> P = 12, asserts
    ``||B[p]|| > 0`` for every structural basis vector.
  - Zero-leakage 81/19 energy-block holdout CV (3 highest energies held out; ``gaussian_1d_alpha``
    operates strictly within each fixed energy row so validation energies never leak into training).
  - Uses library ``UnifiedPhD``, ``pair_distance_prior``, and ``fisher_eigenspectrum``.
  - Logs ``mt_zero='continuous'`` vs ``'vcon'`` init comparison honestly in JSON.
  - Fixes duplicate ``eval_all`` calls in the FD check and aligns docstring with ``gaussian_1d_alpha``.

Saves:
  benchmarks/results/e_real6_hbnni_phd2d_ad.json
  benchmarks/results/e_real6_hbnni_phd2d_ad.png
"""
from __future__ import annotations

import gc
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
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from ase.io import read
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize

from jaxspec.inverse import fisher_eigenspectrum, pair_distance_prior
from jaxspec.observables import PEDSetup, UnifiedPhD, fixed_light
from jaxspec.physics.phases import phase_shifts, tl_from_delta
from jaxspec.physics.potential import BOHR, atomic_functions, build_cluster, interstitial_energy
from jaxspec.physics.xc import SigmaTable

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "benchmarks" / "data" / "hbnni" / "export"
OUT_DIR = ROOT / "benchmarks" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

RY = 13.605693122994
CFG = {
    "N": (7, "1s2 2s2 2p3"),
    "B": (5, "1s2 2s2 2p1"),
    "Ni": (28, "1s2 2s2 2p6 3s2 3p6 3d8 4s2"),
}
D_NNI_INIT, D_NB_INIT = 2.110, -0.070
THLUM_DEG, IMFP_BASE, LMAX = 60.0, 8.0, 7
REG_COEFF = 3e-4

PARAM_NAMES = [
    "d_NNi", "d_NB", "dr_B1", "dz_N2", "dz_Ni1_buck", "dr_Ni1_ring", "d12_Ni",
    "dx_shift", "V0_eV", "IMFP_scale", "U_iso_A2", "fwhm_deg",
]
N_STRUCT = 8
X_INIT = np.array([D_NNI_INIT, D_NB_INIT, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 10.0, 1.0, 0.008, 3.0], float)
SCALES = np.array([0.08, 0.08, 0.08, 0.08, 0.08, 0.08, 0.08, 0.08, 4.0, 0.25, 0.004, 2.0], float)
BOUNDS = [
    (1.90, 2.35), (-0.22, 0.12), (-0.18, 0.18), (-0.18, 0.18), (-0.20, 0.20),
    (-0.18, 0.18), (-0.20, 0.20), (-0.20, 0.20),
    (2.0, 20.0), (0.50, 2.00), (0.001, 0.025), (0.5, 10.0),
]


def _make_rv_spline(cl, i: int, E_ry: float, sigma: SigmaTable, mt_zero: str = "vcon", n_r: int = 350):
    R_mt = float(cl.r_mt[i])
    rq = np.geomspace(1e-6, R_mt * 1.001, n_r)
    spl = CubicSpline(np.log(rq), rq * cl.potential(i, rq, E_ry, sigma, xalpha=0.0, xc="hl", mt_zero=mt_zero))
    lo, hi = np.log(rq[0]), np.log(rq[-1])
    return lambda r: float(spl(float(np.clip(np.log(r), lo, hi))))


def compute_mt_tl(cl, syms, pos, Z, ke_ev: float, lmax: int, mt_zero: str = "vcon"):
    E_ry = ke_ev / RY
    ef, vcon = interstitial_energy(cl, E_ry, xalpha=0.0, xc="hl")
    kb = float(np.sqrt(max(E_ry - (0.0 if mt_zero == "continuous" else vcon), 1e-6)))
    sigma = SigmaTable(E_ry, ef, n=220)
    rep = {}
    tl = np.zeros((len(syms), lmax + 1), dtype=complex)
    for i, s in enumerate(syms):
        key = (s, round(float(pos[i, 2]), 2), i == 0)
        if key not in rep:
            rep[key] = tl_from_delta(phase_shifts(_make_rv_spline(cl, i, E_ry, sigma, mt_zero=mt_zero), float(cl.r_mt[i]), E_ry, kb, lmax, float(Z[i]), relativistic=True))
        tl[i] = rep[key]
    return kb / BOHR, tl


def build_nonredundant_basis(pos0, syms):
    """Dead-free non-redundant (8, nat, 3) basis (drops zero-norm d23_Ni and mirror-silent dy_shift)."""
    nat = len(syms)
    B = np.zeros((N_STRUCT, nat, 3), dtype=np.float64)
    rr = np.linalg.norm(pos0, axis=1)
    r_xy = np.hypot(pos0[:, 0], pos0[:, 1])
    r_hat_xy = np.zeros_like(pos0); nz = r_xy > 1e-6
    r_hat_xy[nz, 0], r_hat_xy[nz, 1] = pos0[nz, 0] / r_xy[nz], pos0[nz, 1] / r_xy[nz]
    for j in range(1, nat):
        s, z = syms[j], pos0[j, 2]
        if s == "Ni":
            B[0, j, 2] = -1.0   # d_NNi shifts ALL Ni rigidly
            B[7, j, 0] = -1.0   # dx_shift
            if z > -2.6:
                if r_xy[j] < 0.4:
                    B[4, j, 2] = 1.0  # dz_Ni1_buck (top Ni ONLY relative to Ni1 ring!)
                else:
                    B[5, j, :] = r_hat_xy[j]  # dr_Ni1_ring
            else:
                B[6, j, 2] = -1.0  # d12_Ni shifts Ni2 relative to Ni1
        elif s == "B":
            B[1, j, 2] = 1.0  # d_NB
            if rr[j] < 1.8:
                B[2, j, :] = r_hat_xy[j]
        elif s == "N":
            B[3, j, 2] = 1.0  # dz_N2
    for p_idx in range(N_STRUCT):
        assert np.linalg.norm(B[p_idx]) > 1e-12, f"Dead basis vector {PARAM_NAMES[p_idx]}!"
    return B


def gaussian_1d_alpha(chi_2d, al_deg, fwhm_deg):
    sig = jnp.maximum(fwhm_deg, 1e-6) / 2.3548200450309493
    da = al_deg[:, None] - al_deg[None, :]
    K = jnp.exp(-0.5 * (da / sig) ** 2)
    K = K / jnp.maximum(jnp.sum(K, axis=1, keepdims=True), 1e-30)
    return chi_2d @ K.T


def honest_metrics(pred, exp):
    a, b = exp.ravel(), pred.ravel()
    rq_raw = float(np.sum((a - b) ** 2) / max(np.sum(a**2 + b**2), 1e-30))
    sc = max(float(np.sum(a * b) / max(np.sum(b * b), 1e-30)), 0.0)
    bs = sc * b
    rq_sc = float(np.sum((a - bs) ** 2) / max(np.sum(a**2 + bs**2), 1e-30))
    r = float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 1e-12 and np.std(b) > 1e-12 else 0.0
    return {"R_quad_raw": rq_raw, "R_quad_sc": rq_sc, "scale": sc, "r": r}


def main():
    t_all = time.perf_counter()
    atoms_raw = read(DATA_DIR / "hbnni0027xpd399.xyz")
    syms_r, pos_r = atoms_raw.get_chemical_symbols(), atoms_raw.get_positions().copy()
    order = [9] + [i for i in range(len(atoms_raw)) if i != 9]
    syms = [syms_r[i] for i in order]
    pos0 = pos_r[order] - pos_r[9]
    Z = np.array([CFG[s][0] for s in syms], float)
    fmap = {el: atomic_functions(z, c) for el, (z, c) in CFG.items()}
    cl = build_cluster(pos0 / BOHR, Z, [fmap[s] for s in syms], n_mc=150_000, seed=0)
    B_struct = build_nonredundant_basis(pos0, syms)
    B_j, pos0_j = jnp.asarray(B_struct), jnp.asarray(pos0)

    e2 = np.loadtxt(DATA_DIR / "hbnni-phd-exp-2d-modf.etpai")
    c2 = np.loadtxt(DATA_DIR / "hbnni-phd-calc-2d-modf.etpai")
    es_all, al_all = np.unique(e2[:, 0]), np.unique(e2[:, 3])
    E_full, C_full = e2[:, 4].reshape(len(es_all), len(al_all)), c2[:, 4].reshape(len(es_all), len(al_all))

    e_idx = np.where(es_all >= 83.0)[0][::5]  # 16 energies
    a_idx = np.linspace(0, len(al_all) - 1, 17).round().astype(int)
    ke_sub, al_sub = es_all[e_idx], al_all[a_idx]
    al_sub_j = jnp.asarray(al_sub)
    ye_2d, yc_2d = E_full[np.ix_(e_idx, a_idx)], C_full[np.ix_(e_idx, a_idx)]

    # Zero-leakage 81/19 energy-block holdout: hold out the 3 highest energies
    # (gaussian_1d_alpha acts strictly within each fixed energy row -> zero leakage!)
    val_mask = np.zeros_like(ye_2d, dtype=bool)
    val_mask[-3:, :] = True
    train_mask = ~val_mask
    tr_j = jnp.asarray(train_mask, dtype=jnp.float64)

    # Check mt_zero='continuous' vs 'vcon' honestly at init
    k0_c, tl_c = zip(*[compute_mt_tl(cl, syms, pos0, Z, float(ke), LMAX, mt_zero="continuous") for ke in ke_sub])
    k0_c, tl_c = np.array(k0_c, float), np.array(tl_c, complex)
    dirs_2d = np.stack([np.sin(np.radians(al_sub)), np.zeros_like(al_sub), np.cos(np.radians(al_sub))], axis=-1)
    pols_2d = fixed_light(len(al_sub), theta_light=THLUM_DEG, phi_light=0.0, ipol=0)
    from jaxspec.algorithms import lu_gpu as _lg
    use_solver = "gpu_lu" if (_lg.lib_path().exists() and any(d.platform == "gpu" for d in jax.devices())) else "lu"
    setup_c = PEDSetup(
        pos=pos0, lmax=np.full(len(pos0), LMAX, int), t=[tl_c[0, i] for i in range(len(pos0))],
        k=k0_c[0] + 1j / (2.0 * IMFP_BASE), li=0, rad=(0.0, 1.0), dirs=dirs_2d, pols=pols_2d,
        gamma=1.0 / (2.0 * IMFP_BASE), z_top=float(pos0[:, 2].max()), U=np.full(len(pos0), 0.008), initl=2,
    )
    phd_c = UnifiedPhD(setup_c, k0_c, tl_c, solver=use_solver, damping="complex", imfp_base=IMFP_BASE)
    chi_cont_init = np.asarray(gaussian_1d_alpha(jnp.asarray(phd_c.chi(pos0, float(X_INIT[8]), 1.0, float(X_INIT[10]))), al_sub_j, float(X_INIT[11])), float)
    m_cont_init = honest_metrics(chi_cont_init, ye_2d)
    m_cont_pmsco = honest_metrics(chi_cont_init, yc_2d)
    del phd_c; gc.collect(); jax.clear_caches()

    k0_arr, tl_arr = zip(*[compute_mt_tl(cl, syms, pos0, Z, float(ke), LMAX, mt_zero="vcon") for ke in ke_sub])
    k0_arr, tl_arr = np.array(k0_arr, float), np.array(tl_arr, complex)

    setup = PEDSetup(
        pos=pos0, lmax=np.full(len(pos0), LMAX, int), t=[tl_arr[0, i] for i in range(len(pos0))],
        k=k0_arr[0] + 1j / (2.0 * IMFP_BASE), li=0, rad=(0.0, 1.0), dirs=dirs_2d, pols=pols_2d,
        gamma=1.0 / (2.0 * IMFP_BASE), z_top=float(pos0[:, 2].max()), U=np.full(len(pos0), 0.008), initl=2,
    )
    phd = UnifiedPhD(setup, k0_arr, tl_arr, solver=use_solver, damping="complex", imfp_base=IMFP_BASE)
    ye_2d_j = jnp.asarray(ye_2d)

    def outer_loss(chi_raw_j, fwhm_j):
        chi_b = gaussian_1d_alpha(chi_raw_j, al_sub_j, fwhm_j)
        a, b = ye_2d_j, chi_b
        sc = jnp.maximum(jnp.sum(tr_j * a * b) / jnp.maximum(jnp.sum(tr_j * b * b), 1e-30), 0.0)
        bs = sc * b
        return jnp.sum(tr_j * (a - bs) ** 2) / jnp.maximum(jnp.sum(tr_j * (a**2 + bs**2)), 1e-30)

    outer_vg = jax.jit(jax.value_and_grad(outer_loss, argnums=(0, 1)))
    prior_vg = jax.jit(jax.value_and_grad(
        lambda dx_sec: pair_distance_prior(
            pos0_j + jnp.einsum("p,pjc->jc", dx_sec, B_j[2:]), pos0_j, r_cut=2.6, r_min_clash=1.2, sigma_bond=0.15
        )
    ))

    def eval_all(x: np.ndarray, need_grad: bool = False):
        dx = x[:N_STRUCT].copy(); dx[0] -= D_NNI_INIT; dx[1] -= D_NB_INIT
        pos = pos0 + np.einsum("p,pjc->jc", dx, B_struct)
        chi_raw = phd.chi(pos, float(x[8]), float(x[9]), float(x[10]))
        chi_b = np.asarray(gaussian_1d_alpha(jnp.asarray(chi_raw), al_sub_j, float(x[11])), float)
        pv, pg = prior_vg(jnp.asarray(x[2:N_STRUCT]))
        reg = REG_COEFF * float(pv)
        if not need_grad:
            m_tr = honest_metrics(chi_b[train_mask], ye_2d[train_mask])
            return chi_b, m_tr["R_quad_sc"], reg
        L_j, (ct_chi, g_fwhm) = outer_vg(jnp.asarray(chi_raw), jnp.asarray(float(x[11])))
        gp, gv, gs, gu = phd.pullback(pos, float(x[8]), float(x[9]), float(x[10]), np.asarray(ct_chi, float))
        g = np.zeros(len(PARAM_NAMES), float)
        for pi in range(N_STRUCT):
            g[pi] = float(np.sum(gp * B_struct[pi]))
        g[2:N_STRUCT] += REG_COEFF * np.asarray(pg, float)
        g[8], g[9], g[10], g[11] = gv, gs, gu, float(g_fwhm)
        return chi_b, float(L_j) + reg, reg, g

    m_pmsco = honest_metrics(yc_2d, ye_2d)
    chi_init, _, _ = eval_all(X_INIT, False)
    m_i_all, m_i_tr, m_i_va = honest_metrics(chi_init, ye_2d), honest_metrics(chi_init[train_mask], ye_2d[train_mask]), honest_metrics(chi_init[val_mask], ye_2d[val_mask])
    print(f"=== Benchmark D (v0.4.2 UnifiedPhD, dead-free P=12, SR, FWHM, leak-free 81/19 E-block CV, solver={use_solver}) ===", flush=True)
    print(f"  mt_zero='continuous' init: R_sc={m_cont_init['R_quad_sc']:.4f} ({m_cont_init['r']:+.4f}) vs PMSCO r={m_cont_pmsco['r']:+.4f}", flush=True)
    print(f"  mt_zero='vcon'       init: R_sc={m_i_all['R_quad_sc']:.4f} ({m_i_all['r']:+.4f}) | PMSCO vs Exp={m_pmsco['R_quad_sc']:.4f} ({m_pmsco['r']:+.4f})", flush=True)

    _, _, _, g0 = eval_all(X_INIT, True)
    ad_fd, max_rel = {}, 0.0
    for i in [0, 1, 4, 8, 10, 11]:
        h = 1e-4 * SCALES[i]; xp, xm = X_INIT.copy(), X_INIT.copy(); xp[i] += h; xm[i] -= h
        _, lp, rgp = eval_all(xp, False)
        _, lm, rgm = eval_all(xm, False)
        fd = ((lp + rgp) - (lm + rgm)) / (2.0 * h)
        rel = abs(g0[i] - fd) / max(abs(fd), 1e-10)
        max_rel = max(max_rel, rel)
        ad_fd[PARAM_NAMES[i]] = {"ad": float(g0[i]), "fd": float(fd), "rel_err": float(rel)}
        print(f"  [AD/FD] {PARAM_NAMES[i]:12s}: rel={rel:.2e}", flush=True)
    assert max_rel < 1e-3

    history = []; t_opt = time.perf_counter()
    def obj(u):
        x = u * SCALES
        _, tot, rg, g = eval_all(x, True)
        history.append({"eval": len(history), "loss_total": float(tot), "R_train_sc": float(tot - rg), "reg": float(rg)})
        print(f"  [opt {len(history)-1:2d}] R_tr={tot-rg:.5f} reg={rg:.2e} d_NNi={x[0]:.3f} d_NB={x[1]:+.3f} V0={x[8]:4.1f} U={x[10]:.4f} fwhm={x[11]:4.2f}", flush=True)
        return float(tot), g * SCALES

    u_bounds = [(lo / s, hi / s) for (lo, hi), s in zip(BOUNDS, SCALES)]
    res = minimize(obj, X_INIT / SCALES, method="L-BFGS-B", jac=True, bounds=u_bounds, options={"maxiter": 20, "maxfun": 26, "ftol": 1e-7, "gtol": 1e-5})
    x_fit = res.x * SCALES
    bh = [nm for nm, v, (lo, hi) in zip(PARAM_NAMES, x_fit, BOUNDS) if v <= lo + 1e-6 * (hi - lo) or v >= hi - 1e-6 * (hi - lo)]

    chi_fit, _, _ = eval_all(x_fit, False)
    m_f_all = honest_metrics(chi_fit, ye_2d)
    m_f_tr, m_f_va = honest_metrics(chi_fit[train_mask], ye_2d[train_mask]), honest_metrics(chi_fit[val_mask], ye_2d[val_mask])
    m_fp = honest_metrics(chi_fit, yc_2d)
    sc_fit = m_f_all["scale"]
    r0 = (sc_fit * chi_fit - ye_2d).ravel()
    J = np.zeros((len(r0), len(PARAM_NAMES)), float)
    for i, sc in enumerate(SCALES):
        h = 1e-3 * sc; xp = x_fit.copy()
        if xp[i] + h <= BOUNDS[i][1]:
            xp[i] += h; J[:, i] = sc_fit * (eval_all(xp, False)[0] - chi_fit).ravel() / (xp[i] - x_fit[i])
        else:
            xp[i] -= h; J[:, i] = sc_fit * (chi_fit - eval_all(xp, False)[0]).ravel() / (x_fit[i] - xp[i])
    s_obs = float(np.sqrt(np.sum(r0**2) / max(len(r0) - len(PARAM_NAMES), 1)))
    f8 = fisher_eigenspectrum(J[:, :N_STRUCT], s_obs)
    sigma = np.sqrt(np.maximum(np.diag(np.linalg.pinv(J.T @ J / (s_obs**2))), 0.0))

    print(f"\n=== FINAL BENCHMARK D (v0.4.2) SUMMARY (wall={time.perf_counter()-t_all:.1f}s) ===", flush=True)
    print(f"  PMSCO vs Exp     : all R_sc={m_pmsco['R_quad_sc']:.4f} ({m_pmsco['r']:+.4f})")
    print(f"  JAXspec P=12 Fit : all R_sc={m_f_all['R_quad_sc']:.4f} ({m_f_all['r']:+.4f}) | tr={m_f_tr['R_quad_sc']:.4f} | val={m_f_va['R_quad_sc']:.4f}")
    print(f"  d_NNi={x_fit[0]:.3f}+/-{sigma[0]:.3f} A | d_NB={x_fit[1]:+.3f}+/-{sigma[1]:.3f} A | V0={x_fit[8]:.2f} | U={x_fit[10]:.4f} | fwhm={x_fit[11]:.2f} | rank={f8['eff_rank']}/{N_STRUCT} | bh={bh}")

    out_json = {
        "version": "0.4.2", "system": "h-BN/Ni(111) 2D PhD (UnifiedPhD, dead-free P=12, SR, FWHM, leak-free 81/19 E-block CV)",
        "P": len(PARAM_NAMES), "wall_s": round(time.perf_counter() - t_all, 2), "n_evals": len(history),
        "bounds_hit": bh, "max_ad_fd_rel_err": max_rel, "ad_vs_fd": ad_fd,
        "mt_zero_ablation_init": {"continuous_vs_exp": m_cont_init, "continuous_vs_pmsco": m_cont_pmsco, "vcon_vs_exp": m_i_all},
        "metrics": {"pmsco_vs_exp": m_pmsco, "jax_init_vs_exp": m_i_all, "jax_p12_vs_exp": m_f_all, "jax_p12_vs_pmsco": m_fp,
                    "cv_init_train": m_i_tr, "cv_init_val": m_i_va, "cv_fit_train": m_f_tr, "cv_fit_val": m_f_va},
        "params_fit": dict(zip(PARAM_NAMES, [float(v) for v in x_fit])),
        "params_sigma": dict(zip(PARAM_NAMES, [float(v) for v in sigma])),
        "fisher_8d": {"eff_rank_1e3": int(f8["eff_rank"]), "eigvals": [float(v) for v in f8["eigvals"]]},
        "history": history,
    }
    (OUT_DIR / "e_real6_hbnni_phd2d_ad.json").write_text(json.dumps(out_json, indent=2))

    # Smooth high-res forward re-evaluation (40x31) for publication-grade plot
    del phd; gc.collect(); jax.clear_caches()
    em = es_all >= 80.0; es_hi = es_all[em]; ye_hi, yc_hi = E_full[em, :], C_full[em, :]
    ke_j = es_hi[::2]; a_idx_hi = np.linspace(0, len(al_all) - 1, 31).round().astype(int); al_j = al_all[a_idx_hi]
    dirs_hi = np.stack([np.sin(np.radians(al_j)), np.zeros_like(al_j), np.cos(np.radians(al_j))], axis=-1)
    pols_hi = fixed_light(len(al_j), theta_light=THLUM_DEG, phi_light=0.0, ipol=0)
    k0_h, tl_h = zip(*[compute_mt_tl(cl, syms, pos0, Z, float(ke), LMAX) for ke in ke_j])
    setup_h = PEDSetup(pos=pos0, lmax=np.full(len(pos0), LMAX, int), t=[tl_h[0][i] for i in range(len(pos0))],
                       k=k0_h[0] + 1j / (2.0 * IMFP_BASE), li=0, rad=(0.0, 1.0), dirs=dirs_hi, pols=pols_hi,
                       gamma=1.0 / (2.0 * IMFP_BASE), z_top=float(pos0[:, 2].max()), U=np.full(len(pos0), 0.008), initl=2)
    phd_h = UnifiedPhD(setup_h, np.array(k0_h), np.array(tl_h), solver=use_solver, damping="complex", imfp_base=IMFP_BASE)
    dx_f = x_fit[:N_STRUCT].copy(); dx_f[0] -= D_NNI_INIT; dx_f[1] -= D_NB_INIT
    pos_f = pos0 + np.einsum("p,pjc->jc", dx_f, B_struct)
    chi_init_hi = np.asarray(gaussian_1d_alpha(jnp.asarray(phd_h.chi(pos0, float(X_INIT[8]), 1.0, float(X_INIT[10]))), jnp.asarray(al_j), float(X_INIT[11])), float)
    chi_fit_hi = np.asarray(gaussian_1d_alpha(jnp.asarray(phd_h.chi(pos_f, float(x_fit[8]), float(x_fit[9]), float(x_fit[10]))), jnp.asarray(al_j), float(x_fit[11])), float)
    del phd_h; gc.collect(); jax.clear_caches()

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.2, "axes.spines.top": False, "axes.spines.right": False, "mathtext.fontset": "dejavusans"})
    sc_p, sc_i, sc_f = m_pmsco["scale"], m_i_all["scale"], m_f_all["scale"]
    ext_f = [float(al_all[0]), float(al_all[-1]), float(es_hi[0]), float(es_hi[-1])]
    ext_j = [float(al_j[0]), float(al_j[-1]), float(ke_j[0]), float(ke_j[-1])]
    fig = plt.figure(figsize=(16.2, 8.2), constrained_layout=True)
    gs = fig.add_gridspec(2, 4, height_ratios=[1.08, 0.96])
    maps = [
        (0, "Exp. 2D PhD (PSI PEARL)\nN 1s, 80–400 eV (80×91)", ye_hi, ext_f),
        (1, f"PMSCO Ref. (bundled)\n$R_{{\\mathrm{{sc}}}}={m_pmsco['R_quad_sc']:.3f}$,  $r={m_pmsco['r']:+.3f}$", sc_p * yc_hi, ext_f),
        (2, f"JAXspec Init (SR, HL)\nval={m_i_va['R_quad_sc']:.3f} | $r={m_i_all['r']:+.3f}$", sc_i * chi_init_hi, ext_j),
        (3, f"JAXspec P=12 (E-block CV)\ntrain={m_f_tr['R_quad_sc']:.3f} | val={m_f_va['R_quad_sc']:.3f} ($r={m_f_all['r']:+.3f}$)", sc_f * chi_fit_hi, ext_j),
    ]
    for col, title, Zm, ext in maps:
        ax = fig.add_subplot(gs[0, col])
        im = ax.imshow(Zm, origin="lower", extent=ext, aspect="auto", interpolation="bicubic", cmap="RdBu_r", vmin=-0.34, vmax=0.34)
        ax.set_xlabel(r"Deflection Angle $\alpha$ [deg]")
        if col == 0: ax.set_ylabel(r"Kinetic Energy $E_{\mathrm{kin}}$ [eV]")
        else: ax.set_yticklabels([])
        ax.spines["top"].set_visible(True); ax.spines["right"].set_visible(True)
        ax.set_title(title, fontsize=9.4, fontweight="bold", pad=7)
    fig.colorbar(im, ax=fig.axes[:4], shrink=0.80, pad=0.015).set_label(r"Modulation $\chi(E, \alpha)$")

    for col, (atgt, lbl) in enumerate([(-15.0, r"$\alpha = -15^\circ$"), (0.0, r"$\alpha = 0^\circ$ (normal)"), (15.0, r"$\alpha = +15^\circ$")]):
        ia_e, ia_j = int(np.argmin(np.abs(al_all - atgt))), int(np.argmin(np.abs(al_j - atgt)))
        ax = fig.add_subplot(gs[1, col])
        ax.axhline(0.0, color="#999999", lw=0.7, ls=":")
        ax.plot(es_hi, ye_hi[:, ia_e], "k-", lw=1.35, alpha=0.88, label="Exp. (80 pts)")
        ax.plot(es_hi, sc_p * yc_hi[:, ia_e], "--", color="#6d5acd", lw=1.45, label="PMSCO")
        ax.plot(ke_j, sc_f * chi_fit_hi[:, ia_j], "-", color="#d95f02", lw=2.1, label="JAXspec P=12")
        ax.set_xlabel(r"Kinetic Energy $E_{\mathrm{kin}}$ [eV]")
        if col == 0: ax.set_ylabel(r"Modulation $\chi(E)$")
        ax.set_title(f"1D Cut at {lbl}", fontweight="bold", pad=6); ax.grid(alpha=0.28, ls="--"); ax.legend(fontsize=7.6)

    ax_s = fig.add_subplot(gs[1, 3])
    ni_top = int(np.argmin(np.hypot(pos_f[:, 0], pos_f[:, 1]) + np.where([s == "Ni" for s in syms], 0.0, 99.0)))
    ax_s.plot([0.0, pos_f[ni_top, 0]], [0.0, pos_f[ni_top, 2]], color="#4b5563", lw=1.4, zorder=1)
    for j_i in range(1, len(syms)):
        if syms[j_i] == "B" and np.linalg.norm(pos_f[j_i]) < 1.8:
            ax_s.plot([0.0, pos_f[j_i, 0]], [0.0, pos_f[j_i, 2]], color="#6b7280", lw=1.0, zorder=1)
    for j_i, s in enumerate(syms):
        ax_s.scatter(pos_f[j_i, 0], pos_f[j_i, 2], s=180 if j_i == 0 else (120 if s == "Ni" else 78),
                     c="#e03be0" if j_i == 0 else ("#2b6cb0" if s == "N" else ("#f6ad55" if s == "B" else "#68d391")),
                     edgecolors="k", lw=0.5, zorder=3 if j_i == 0 else 2)
    ax_s.axhline(0.0, color="#2b6cb0", ls=":", lw=0.85, alpha=0.7); ax_s.axhline(-x_fit[0], color="#2f855a", ls="--", lw=1.0, alpha=0.8)
    ax_s.text(4.8, 0.12, "h-BN", fontsize=7.6, color="#2b6cb0", ha="right", fontweight="bold")
    ax_s.text(4.8, -x_fit[0] + 0.18, f"Ni$_1$ ({x_fit[0]:.2f}±{sigma[0]:.2f} Å)", fontsize=7.2, color="#2f855a", ha="right", fontweight="bold")
    handles = [Line2D([0], [0], marker="o", color="w", markerfacecolor=c, markeredgecolor="k", ms=s, label=l)
               for c, s, l in [("#e03be0", 7, "N em."), ("#2b6cb0", 6, "N"), ("#f6ad55", 6, "B"), ("#68d391", 7, "Ni")]]
    ax_s.legend(handles=handles, ncol=2, fontsize=6.9, loc="lower left", framealpha=0.92)
    ax_s.set_xlim(-5.1, 5.1); ax_s.set_ylim(-4.4, 0.55); ax_s.set_xlabel(r"$x$ [Å]"); ax_s.set_ylabel(r"$z$ [Å] (N em. = 0)")
    ax_s.set_title("Converged h-BN/Ni(111)\n(dead-free P=12)", fontsize=9.4, fontweight="bold", pad=6); ax_s.grid(alpha=0.22, ls="--")

    fig.suptitle(
        rf"Benchmark D (v0.4.2 UnifiedPhD, Dead-Free P=12) — h-BN/Ni(111) (val $R_{{\mathrm{{sc}}}}$: {m_i_va['R_quad_sc']:.3f} $\rightarrow$ {m_f_va['R_quad_sc']:.3f}, $r={m_f_all['r']:+.3f}$)",
        fontsize=11.6, fontweight="bold",
    )
    fig.savefig(OUT_DIR / "e_real6_hbnni_phd2d_ad.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved updated h-BN/Ni 2D PhD JSON & PNG.", flush=True)


if __name__ == "__main__":
    main()
