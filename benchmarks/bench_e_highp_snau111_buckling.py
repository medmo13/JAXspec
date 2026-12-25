#!/usr/bin/env python3
"""Benchmark B (v0.4.2) — Sn/Au(111) Rec(26 x sqrt(3)) 7-Emitter Buckling Wave (P = 30).

Fixes in v0.4.2:
  - Consistent internal wavevector (subtracts vcon_ev in both phase shifts and _fwd!).
  - Differentiates V0 through snell_refract_jax inside _fwd.
  - Zero-leakage CV: holds out whole polar rings (2::5 -> 2/12 rings = 17%) BEFORE C3v
    symmetrization (C3v acts strictly within each fixed theta ring -> zero leakage!).
  - 1 outer T(V0) phase-shift refresh when |V0_fit - V0_INIT| > 1.5 eV.
  - Auto-detects solver (gpu_lu when CUDA + libdmsgpu.so available, else lu).

Saves:
  benchmarks/results/e_highp_snau111_buckling.json
  benchmarks/results/e_highp_snau111_buckling.png
"""
from __future__ import annotations

import gc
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
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import CubicSpline, RectBivariateSpline
from scipy.optimize import minimize

from jaxspec import PEDSetup, UnifiedPED
from jaxspec.inverse import fisher_eigenspectrum, pair_distance_prior
from jaxspec.observables.geometry import movable_cluster_geometry, snell_refract_jax
from jaxspec.physics.atoms import solve_atom
from jaxspec.physics.phases import phase_shifts, radial_dipole_integrals, tl_from_delta
from jaxspec.physics.potential import atomic_functions, build_cluster, interstitial_energy
from jaxspec.physics.xc import SigmaTable

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "benchmarks" / "data" / "snau111"
CACHE_DIR = ROOT / ".cache" / "snau111_best"
OUT_DIR = ROOT / "benchmarks" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

BOHR = 0.529177210903
RY = 13.605693122994
E2K2 = 3.80998212

CFG = {
    "Au": (79, "1s2 2s2 2p6 3s2 3p6 3d10 4s2 4p6 4d10 4f14 5s2 5p6 5d10 6s1"),
    "Sn": (50, "1s2 2s2 2p6 3s2 3p6 3d10 4s2 4p6 4d10 5s2 5p2"),
}

KE_EV = 211.7
V0_INIT = 15.7
Z_SURF_MS = 14.12728500366211
IMFP = 7.0
BETA_DEG = 55.0

R_FULL, LMAX_FULL = 9.0, 8
N_EM = 7
P_TOTAL = 4 * N_EM + 2  # 30
REG_COEFF = 5e-4

PARAM_NAMES = [f"{nm}_e{k+1}" for k in range(N_EM) for nm in ("dz_Sn", "dz_Au1", "dr_Au1", "dz_sub")] + [
    "V0_eV", "U_iso_A2"
]
X_INIT = np.array([0.0] * (4 * N_EM) + [V0_INIT, 0.003], dtype=np.float64)
SCALES = np.array([0.10] * (4 * N_EM) + [4.0, 0.005], dtype=np.float64)
BOUNDS = [(-0.30, 0.30)] * (4 * N_EM) + [(6.0, 22.0), (0.0002, 0.025)]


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


def r_quad_metrics(exp: np.ndarray, sim: np.ndarray) -> dict:
    a, b = exp.ravel(), sim.ravel()
    rq_raw = float(np.sum((a - b) ** 2) / max(np.sum(a**2 + b**2), 1e-30))
    sc = max(float(np.sum(a * b) / max(np.sum(b * b), 1e-30)), 0.0)
    bs = sc * b
    rq_sc = float(np.sum((a - bs) ** 2) / max(np.sum(a**2 + bs**2), 1e-30))
    r = float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 1e-12 and np.std(b) > 1e-12 else 0.0
    return {"R_quad_raw": rq_raw, "R_quad_sc": rq_sc, "scale": sc, "r": r}


def compute_snau_phases(syms_all, pos_all, em_ref, v0_ev, lmax, relativistic: bool = True):
    sn_atom = solve_atom(*CFG["Sn"])
    fmap = {el: atomic_functions(Z, c) for el, (Z, c) in CFG.items()}
    keep0 = np.where(np.linalg.norm(pos_all - pos_all[em_ref], axis=1) <= 6.5)[0]
    ord0 = [em_ref] + [int(i) for i in keep0 if i != em_ref]
    syms0 = [str(syms_all[i]) for i in ord0]
    pos0 = pos_all[ord0] - pos_all[em_ref]
    Z0 = np.array([CFG[s][0] for s in syms0], dtype=float)
    cl0 = build_cluster(pos0 / BOHR, Z0, [fmap[s] for s in syms0], n_mc=120_000, seed=0)
    E_ry = (KE_EV + v0_ev) / RY
    ef, vcon = interstitial_energy(cl0, E_ry, xalpha=0.0)
    k_bohr = float(np.sqrt(max(E_ry - vcon, 1e-6)))
    k_int_ang = k_bohr / BOHR  # consistent with phase shifts & radial integrals (includes vcon!)
    vcon_ev = float(vcon * RY)
    sigma = SigmaTable(E_ry, ef, n=220)
    au_idx0 = int(np.where([s == "Au" for s in syms0])[0][0])
    d_au = phase_shifts(_make_rv_spline(cl0, au_idx0, E_ry, sigma), float(cl0.r_mt[au_idx0]), E_ry, k_bohr, lmax, 79.0, relativistic=relativistic)
    d_sn = phase_shifts(_make_rv_spline(cl0, 0, E_ry, sigma), float(cl0.r_mt[0]), E_ry, k_bohr, lmax, 50.0, relativistic=relativistic)
    r_p, r_f = radial_dipole_integrals(
        sn_atom.r, sn_atom.orbitals["4d"], _make_rv_spline(cl0, 0, E_ry, sigma),
        float(cl0.r_mt[0]), E_ry, k_bohr, 2, 50.0, relativistic=relativistic,
    )
    return tl_from_delta(d_sn), tl_from_delta(d_au), (float(r_p), float(r_f)), k_int_ang, d_au, d_sn, vcon_ev


def build_em_clusters(syms_all, pos_all, pick, radius, lmax, t_sn, t_au, rad_t, k_int, ths, phs, v0_ev, vcon_ev):
    th_g, ph_g = np.meshgrid(ths, phs, indexing="ij")
    th_out_rad_j = jnp.asarray(np.radians(th_g.ravel()), dtype=jnp.float64)
    ph_out_rad_j = jnp.asarray(np.radians(ph_g.ravel()), dtype=jnp.float64)
    dirs, pols, _ = movable_cluster_geometry(th_g, ph_g, beta_deg=BETA_DEG, v0_ev=v0_ev, e_kin_ev=KE_EV)
    pols = pols[:, :1, :]  # exact 0039.ms LPx only
    from jaxspec.algorithms import lu_gpu as _lg
    use_solver = "gpu_lu" if (_lg.lib_path().exists() and any(d.platform == "gpu" for d in jax.devices())) else "lu"
    clusters = []
    for k, em in enumerate(pick):
        keep = np.where(np.linalg.norm(pos_all - pos_all[em], axis=1) <= radius)[0]
        order = [em] + [int(i) for i in keep if i != em]
        syms = [str(syms_all[i]) for i in order]
        pos = pos_all[order] - pos_all[em]
        z_world = pos_all[order, 2]
        nat = len(pos)
        rr = np.linalg.norm(pos, axis=1)
        r_hat = np.zeros_like(pos)
        nz = rr > 1e-6
        r_hat[nz] = pos[nz] / rr[nz, None]
        B_loc = np.zeros((4, nat, 3), dtype=np.float64)
        B_loc[0, 1:, 2] = -1.0
        for j in range(1, nat):
            d, zw = rr[j], z_world[j]
            if syms[j] == "Au" and zw > 13.0 and d < 3.6:
                B_loc[1, j, 2] = 1.0
                B_loc[2, j, :] = r_hat[j]
            elif syms[j] == "Au" and 10.5 <= zw <= 13.0 and d < 4.5:
                B_loc[3, j, 2] = 1.0
        for p_idx in range(4):
            assert np.linalg.norm(B_loc[p_idx]) > 1e-12, f"Dead basis vector p={p_idx} on emitter {k+1}!"
        tl = [t_au if s == "Au" else t_sn for s in syms]
        setup = PEDSetup(
            pos=pos, lmax=np.full(nat, lmax, int), t=tl, k=k_int + 1j / (2.0 * IMFP),
            li=2, rad=rad_t, dirs=dirs, pols=pols,
            gamma=1.0 / (2.0 * IMFP), z_top=Z_SURF_MS - float(pos_all[em, 2]),
            U=np.zeros(nat), initl=2, rad_convention="exact",
        )
        m = UnifiedPED(setup, solver=use_solver, damping="complex")
        p0 = m.params()
        rest = {key: v for key, v in p0.items() if key not in ("pos", "q", "U")}
        pos_ref_j = jnp.asarray(pos, dtype=jnp.float64)
        B_j = jnp.asarray(B_loc, dtype=jnp.float64)
        with jax.default_device(m.device):
            def _fwd(pos_j, v0_j, u_j, _m=m, _rest=rest, _vc=vcon_ev, _th=th_out_rad_j, _ph=ph_out_rad_j):
                q_j = jnp.sqrt(jnp.maximum((KE_EV + v0_j - _vc) / E2K2, 1.0))
                dirs_j, _ = snell_refract_jax(_th, _ph, v0_j, KE_EV)
                return _m.backend.intensities(dict(_rest, pos=pos_j, q=q_j, U=u_j, dirs=dirs_j))[0]
            def _dot(pos_j, v0_j, u_j, ct_j, _f=_fwd):
                return jnp.dot(_f(pos_j, v0_j, u_j), ct_j)
            def _prior_vg(xk_j, _pr=pos_ref_j, _Bj=B_j):
                return jax.value_and_grad(
                    lambda z: pair_distance_prior(_pr + jnp.einsum("p,pjc->jc", z, _Bj), _pr, r_cut=3.4, r_min_clash=2.0, sigma_bond=0.15)
                )(xk_j)
            fwd_jit = jax.jit(_fwd)
            dot_grad = jax.jit(jax.grad(_dot, argnums=(0, 1, 2)))
            prior_vg = jax.jit(_prior_vg)
        clusters.append({
            "k": k, "em": em, "syms": syms, "pos": pos, "nat": nat,
            "z_init_world": float(pos_all[em, 2]), "B_loc": B_loc,
            "model": m, "dev": m.device, "fwd_jit": fwd_jit, "dot_grad": dot_grad, "prior_vg": prior_vg,
        })
    return clusters


def free_clusters(clusters):
    for c in clusters:
        del c["model"], c["fwd_jit"], c["dot_grad"], c["prior_vg"]
    from jaxspec.algorithms import lu_gpu as _lg
    if _lg.lib_path().exists():
        try:
            _lg.free_all()
        except Exception:
            pass
    gc.collect()
    jax.clear_caches()


def upsample_polar_with_center(grid, ths, phs, n_th=140, n_ph=360):
    th_ext = np.concatenate([[0.0], ths])
    g_ext = np.vstack([np.full((1, grid.shape[1]), float(np.mean(grid[0, :]))), grid])
    ph_ext = np.concatenate([phs - 360.0, phs, phs + 360.0])
    g_pad = np.concatenate([g_ext, g_ext, g_ext], axis=1)
    spl = RectBivariateSpline(th_ext, ph_ext, g_pad, kx=3, ky=3)
    th_hi = np.linspace(0.0, float(ths[-1]), n_th)
    ph_hi = np.linspace(0.0, 360.0, n_ph + 1)
    g_hi = spl(th_hi, ph_hi)
    g_hi[0, :] = float(np.mean(g_hi[0, :]))
    return th_hi, ph_hi, g_hi


def main():
    t_all = time.perf_counter()
    syms_all, pos_all, ems_ms = parse_0039_ms(CACHE_DIR / "best" / "0039.ms")
    pick = [int(np.argmin(np.linalg.norm(pos_all - ep, axis=1))) for ep in ems_ms]
    z_world_init = np.array([float(pos_all[i, 2]) for i in pick])
    exp_full = np.loadtxt(DATA_DIR / "expdata_Sn4d.a2d")
    edac_full = np.loadtxt(DATA_DIR / "sn_s.a2d")

    th_idx = np.arange(0, 34, 3)  # 12 rings (2..68 deg)
    ph_idx = np.arange(0, 200, 5)  # 40 phi pts
    ths_fit = 2.0 + 2.0 * th_idx
    phs_fit = 1.8 * ph_idx
    exp_s = exp_full[np.ix_(th_idx, ph_idx)]
    edac_s = edac_full[np.ix_(th_idx, ph_idx)]

    # Zero-leakage CV: hold out 2 whole polar rings (2::5 -> 10 train / 2 val rings)
    # C3v symmetrization acts strictly within each fixed polar ring -> ZERO leakage!
    val_mask = np.zeros_like(exp_s, dtype=bool)
    val_mask[2::5, :] = True
    train_mask = ~val_mask
    train_mask_j = jnp.asarray(train_mask, dtype=jnp.float64)

    # 1. Forward NR vs Koelling-Harmon SR check at exact 0039.ms (R=9.0 A, lmax=8, consistent vcon!)
    t_sn_nr, t_au_nr, rad_nr, k_nr, d_au_nr, d_sn_nr, vc_nr = compute_snau_phases(syms_all, pos_all, pick[2], V0_INIT, LMAX_FULL, relativistic=False)
    t_sn_sr, t_au_sr, rad_sr, k_sr, d_au_sr, d_sn_sr, vc_sr = compute_snau_phases(syms_all, pos_all, pick[2], V0_INIT, LMAX_FULL, relativistic=True)
    print(f"[SR vs NR] Au delta_0: NR={d_au_nr[0]:+.4f} -> SR={d_au_sr[0]:+.4f} rad | vcon NR={vc_nr:.2f} SR={vc_sr:.2f} eV", flush=True)

    clu_nr = build_em_clusters(syms_all, pos_all, pick, R_FULL, LMAX_FULL, t_sn_nr, t_au_nr, rad_nr, k_nr, ths_fit, phs_fit, V0_INIT, vc_nr)
    def eval_simple(clus, xv):
        I_tot = np.zeros_like(exp_s)
        for c in clus:
            u_arr = np.full(c["nat"], float(xv[-1])); u_arr[0] = 0.0
            with jax.default_device(c["dev"]):
                I_tot += np.asarray(c["fwd_jit"](jnp.asarray(c["pos"]), jnp.asarray(float(xv[-2])), jnp.asarray(u_arr)), float).reshape(exp_s.shape)
        mu = np.maximum(I_tot.mean(axis=1, keepdims=True), 1e-300)
        return sym_c3v((I_tot - mu) / mu, phs_fit)

    chi_nr0 = eval_simple(clu_nr, X_INIT)
    m_nr0 = r_quad_metrics(exp_s, chi_nr0)
    free_clusters(clu_nr)

    clusters = build_em_clusters(syms_all, pos_all, pick, R_FULL, LMAX_FULL, t_sn_sr, t_au_sr, rad_sr, k_sr, ths_fit, phs_fit, V0_INIT, vc_sr)
    chi_sr0 = eval_simple(clusters, X_INIT)
    m_sr0 = r_quad_metrics(exp_s, chi_sr0)
    print(f"=== Benchmark B (v0.4.2, consistent vcon + Snell AD + polar-ring CV, R={R_FULL} A, l={LMAX_FULL}) ===", flush=True)
    print(f"  [FWD NR init] R_raw={m_nr0['R_quad_raw']:.4f}, R_sc={m_nr0['R_quad_sc']:.4f}, r={m_nr0['r']:+.4f}", flush=True)
    print(f"  [FWD SR init] R_raw={m_sr0['R_quad_raw']:.4f}, R_sc={m_sr0['R_quad_sc']:.4f}, r={m_sr0['r']:+.4f}", flush=True)

    # Pure-JAX C3v symmetrization + masked 80% training loss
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
        return jnp.sum(train_mask_j * (a - b) ** 2) / jnp.maximum(jnp.sum(train_mask_j * (a**2 + b**2)), 1e-30)

    outer_vg = jax.jit(jax.value_and_grad(outer_loss))

    def eval_chi_and_opt(x: np.ndarray, need_grad: bool = False):
        v0, u_val = float(x[-2]), float(x[-1])
        I_tot = np.zeros_like(exp_s)
        inputs = []
        reg_tot = 0.0
        g_reg = np.zeros(P_TOTAL, dtype=float)
        for c in clusters:
            k = c["k"]
            xk = x[4 * k : 4 * (k + 1)]
            pos = c["pos"] + np.einsum("p,pjc->jc", xk, c["B_loc"])
            u_arr = np.full(c["nat"], u_val, dtype=float); u_arr[0] = 0.0
            pj, vj, uj = jnp.asarray(pos), jnp.asarray(v0), jnp.asarray(u_arr)
            inputs.append((pj, vj, uj))
            with jax.default_device(c["dev"]):
                I_tot += np.asarray(c["fwd_jit"](pj, vj, uj), float).reshape(exp_s.shape)
                pv, pg = c["prior_vg"](jnp.asarray(xk))
                reg_tot += (REG_COEFF / N_EM) * float(pv)
                g_reg[4 * k : 4 * (k + 1)] = (REG_COEFF / N_EM) * np.asarray(pg, float)
        mu = np.maximum(I_tot.mean(axis=1, keepdims=True), 1e-300)
        chi = sym_c3v((I_tot - mu) / mu, phs_fit)
        rq_tr = float(np.sum(train_mask * (exp_s - chi) ** 2) / max(np.sum(train_mask * (exp_s**2 + chi**2)), 1e-30))
        if not need_grad:
            return chi, rq_tr, reg_tot
        L_j, ct_I = outer_vg(jnp.asarray(I_tot))
        ct_flat = jnp.asarray(np.asarray(ct_I, float).reshape(-1))
        g = g_reg.copy()
        for c, (pj, vj, uj) in zip(clusters, inputs):
            k = c["k"]
            with jax.default_device(c["dev"]):
                gp_j, gv_j, gu_j = c["dot_grad"](pj, vj, uj, ct_flat)
                jax.block_until_ready((gp_j, gv_j, gu_j))
            gp = np.asarray(gp_j, float)
            for p_i in range(4):
                g[4 * k + p_i] += float(np.sum(gp * c["B_loc"][p_i]))
            g[-2] += float(gv_j)
            g[-1] += float(np.sum(np.asarray(gu_j, float)[1:]))
        return chi, float(L_j) + reg_tot, reg_tot, g

    # AD vs central FD check on 5 representative parameters
    _, _, _, g0 = eval_chi_and_opt(X_INIT, True)
    check_idx = [0, 1, 2, 12, 28, 29]
    ad_fd = {}
    max_rel = 0.0
    for i in check_idx:
        h = 1e-4 * SCALES[i]
        xp, xm = X_INIT.copy(), X_INIT.copy()
        xp[i] += h; xm[i] -= h
        _, rqp, rgp = eval_chi_and_opt(xp, False)
        _, rqm, rgm = eval_chi_and_opt(xm, False)
        fd = ((rqp + rgp) - (rqm + rgm)) / (2.0 * h)
        rel = abs(g0[i] - fd) / max(abs(fd), 1e-10)
        max_rel = max(max_rel, rel)
        ad_fd[PARAM_NAMES[i]] = {"ad": float(g0[i]), "fd": float(fd), "rel_err": float(rel)}
        print(f"  [AD/FD] {PARAM_NAMES[i]:12s}: AD={g0[i]:+.5e}  FD={fd:+.5e}  rel={rel:.2e}", flush=True)
    assert max_rel < 1e-3, f"Sn/Au SR AD/FD failed: {max_rel:.2e}"

    # Direct R=9.0 A, lmax=8 optimization
    history = []
    t_opt = time.perf_counter()

    def obj(u):
        x = u * SCALES
        _, tot, rg, g = eval_chi_and_opt(x, True)
        rq_tr = tot - rg
        history.append({"eval": len(history), "loss_total": float(tot), "R_train_raw": float(rq_tr), "reg": float(rg)})
        print(f"  [opt {len(history)-1:2d}] R_tr={rq_tr:.5f} reg={rg:.2e} V0={x[-2]:5.2f} U={x[-1]:.4f}", flush=True)
        return float(tot), g * SCALES

    u_bounds = [(lo / s, hi / s) for (lo, hi), s in zip(BOUNDS, SCALES)]
    res = minimize(obj, X_INIT / SCALES, method="L-BFGS-B", jac=True, bounds=u_bounds,
                   options={"maxiter": 16, "maxfun": 22, "ftol": 1e-6, "gtol": 1e-5})
    x_fit = res.x * SCALES
    # 1 outer T(V0) phase-shift refresh if |V0_fit - V0_INIT| > 1.5 eV
    outer_refreshed = False
    if abs(float(x_fit[-2]) - V0_INIT) > 1.5:
        v0_ref = float(x_fit[-2])
        print(f"  [OUTER REFRESH] Recomputing SR T(V0={v0_ref:.2f} eV) and polishing...", flush=True)
        outer_refreshed = True
        free_clusters(clusters)
        t_sn_r, t_au_r, rad_r, k_r, _, _, vc_r = compute_snau_phases(syms_all, pos_all, pick[2], v0_ref, LMAX_FULL, relativistic=True)
        clusters = build_em_clusters(syms_all, pos_all, pick, R_FULL, LMAX_FULL, t_sn_r, t_au_r, rad_r, k_r, ths_fit, phs_fit, v0_ref, vc_r)
        res2 = minimize(obj, x_fit / SCALES, method="L-BFGS-B", jac=True, bounds=u_bounds,
                        options={"maxiter": 6, "maxfun": 8, "ftol": 1e-6, "gtol": 1e-5})
        x_fit = res2.x * SCALES
    dt_opt = time.perf_counter() - t_opt
    bh = [nm for nm, v, (lo, hi) in zip(PARAM_NAMES, x_fit, BOUNDS) if v <= lo + 1e-6 * (hi - lo) or v >= hi - 1e-6 * (hi - lo)]

    # Final evaluation + 80/20 CV + 30x30 Gauss-Newton & Fisher spectrum
    chi_fit, _, _ = eval_chi_and_opt(x_fit, False)
    r0 = (chi_fit - exp_s).ravel()
    J = np.zeros((len(r0), P_TOTAL), dtype=float)
    for i, sc in enumerate(SCALES):
        h = 1e-3 * sc
        xp = x_fit.copy()
        if xp[i] + h <= BOUNDS[i][1]:
            xp[i] += h
            J[:, i] = (eval_chi_and_opt(xp, False)[0].ravel() - chi_fit.ravel()) / (xp[i] - x_fit[i])
        else:
            xp[i] -= h
            J[:, i] = (chi_fit.ravel() - eval_chi_and_opt(xp, False)[0].ravel()) / (x_fit[i] - xp[i])
    s_obs = float(np.sqrt(np.sum(r0**2) / max(len(r0) - P_TOTAL, 1)))
    f30 = fisher_eigenspectrum(J, s_obs)
    sigma = np.sqrt(np.maximum(np.diag(np.linalg.pinv(J.T @ J / (s_obs**2))), 0.0))
    f28 = fisher_eigenspectrum(J[:, : 4 * N_EM], s_obs)
    free_clusters(clusters)

    m_edac = r_quad_metrics(exp_s, edac_s)
    m_fit_all = r_quad_metrics(exp_s, chi_fit)
    m_init_tr = r_quad_metrics(exp_s[train_mask], chi_sr0[train_mask])
    m_init_va = r_quad_metrics(exp_s[val_mask], chi_sr0[val_mask])
    m_fit_tr = r_quad_metrics(exp_s[train_mask], chi_fit[train_mask])
    m_fit_va = r_quad_metrics(exp_s[val_mask], chi_fit[val_mask])

    print(f"\n=== FINAL BENCHMARK B (v0.4.2 SR, CONSISTENT vcon, RING CV, outer_ref={outer_refreshed}) SUMMARY (wall={time.perf_counter()-t_all:.1f}s) ===", flush=True)
    print(f"  NR Init  (R=9, l=8)     : R_raw={m_nr0['R_quad_raw']:.4f}, R_sc={m_nr0['R_quad_sc']:.4f}, r={m_nr0['r']:+.4f}")
    print(f"  SR Init  (R=9, l=8)     : R_raw={m_sr0['R_quad_raw']:.4f}, R_sc={m_sr0['R_quad_sc']:.4f}, r={m_sr0['r']:+.4f}  (val R_sc={m_init_va['R_quad_sc']:.4f})")
    print(f"  SR P=30 Fit (R=9, l=8)  : R_raw={m_fit_all['R_quad_raw']:.4f}, R_sc={m_fit_all['R_quad_sc']:.4f}, r={m_fit_all['r']:+.4f}")
    print(f"    80/20 CV (train/val)  : train R_sc={m_fit_tr['R_quad_sc']:.4f} ({m_fit_tr['r']:+.4f}) | val R_sc={m_fit_va['R_quad_sc']:.4f} ({m_fit_va['r']:+.4f})")
    print(f"  V0={x_fit[-2]:.2f}+/-{sigma[-2]:.2f} eV | U={x_fit[-1]:.4f}+/-{sigma[-1]:.4f} A^2 | eff_rank={f28['eff_rank']}/28 | bounds_hit={bh}")

    dz_sn = x_fit[0 : 4 * N_EM : 4]; dz_sn_sd = sigma[0 : 4 * N_EM : 4]
    dz_au1 = x_fit[1 : 4 * N_EM : 4]; dz_au1_sd = sigma[1 : 4 * N_EM : 4]
    dr_au1 = x_fit[2 : 4 * N_EM : 4]
    z_sn_fit = z_world_init + dz_sn

    out_json = {
        "version": "0.4.2",
        "system": "Sn/Au(111) Au2Sn Rec(26xsqrt3) 7-Emitter Moire Buckling Wave (P=30, SR, consistent vcon, Snell AD, polar-ring CV)",
        "outer_refreshed": outer_refreshed,
        "relativistic": "Koelling-Harmon scalar-relativistic",
        "P": P_TOTAL, "reg_coeff": REG_COEFF, "wall_s": round(time.perf_counter() - t_all, 2),
        "opt_wall_s": round(dt_opt, 2), "n_evals": len(history), "bounds_hit": bh,
        "max_ad_fd_rel_err": float(max_rel), "ad_vs_fd": ad_fd,
        "metrics": {
            "edac_12x40": m_edac, "nr_init_r9": m_nr0, "sr_init_r9": m_sr0, "sr_p30_r9": m_fit_all,
            "cv_init_train": m_init_tr, "cv_init_val": m_init_va,
            "cv_fit_train": m_fit_tr, "cv_fit_val": m_fit_va,
        },
        "params_fit": dict(zip(PARAM_NAMES, [float(v) for v in x_fit])),
        "params_sigma": dict(zip(PARAM_NAMES, [float(v) for v in sigma])),
        "buckling_wave": {
            "z_init_A": [float(v) for v in z_world_init],
            "dz_Sn_A": [float(v) for v in dz_sn], "dz_Sn_sigma_A": [float(v) for v in dz_sn_sd],
            "z_Sn_fit_A": [float(v) for v in z_sn_fit],
            "dz_Au1_A": [float(v) for v in dz_au1], "dz_Au1_sigma_A": [float(v) for v in dz_au1_sd],
            "dr_Au1_A": [float(v) for v in dr_au1],
        },
        "fisher_28d": {"eff_rank_1e3": int(f28["eff_rank"]), "eigvals": [float(v) for v in f28["eigvals"]]},
        "history": history,
    }
    (OUT_DIR / "e_highp_snau111_buckling.json").write_text(json.dumps(out_json, indent=2))

    # Publication-grade plot
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.2, "axes.spines.top": False, "axes.spines.right": False, "mathtext.fontset": "dejavusans"})
    ths_exp = 2.0 + 2.0 * np.arange(34); phs_exp = 1.8 * np.arange(200)
    th_e, ph_e, g_exp = upsample_polar_with_center(exp_full[:34, :], ths_exp, phs_exp)
    th_j, ph_j, g_init = upsample_polar_with_center(chi_sr0, ths_fit, phs_fit)
    _, _, g_fit = upsample_polar_with_center(chi_fit, ths_fit, phs_fit)
    r_max = np.tan(np.radians(68.0 / 2.0))

    fig = plt.figure(figsize=(15.8, 8.2), constrained_layout=True)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.12, 0.92])
    panels = [
        (0, "Experiment (Sn 4d, 211.7 eV)\nHochhaus 2025, CC BY 4.0 (36×200)", th_e, ph_e, g_exp),
        (1, f"JAXspec SR Init (0039.ms, R=9 Å)\n$R_{{\\mathrm{{sc}}}}={m_sr0['R_quad_sc']:.4f}$,  $r={m_sr0['r']:+.4f}$ (NR: {m_nr0['R_quad_sc']:.3f})", th_j, ph_j, g_init),
        (2, f"JAXspec SR P=30 Fit (R=9 Å, ring CV)\ntrain={m_fit_tr['R_quad_sc']:.3f} | val={m_fit_va['R_quad_sc']:.3f} ($r={m_fit_all['r']:+.3f}$)", th_j, ph_j, g_fit),
    ]
    for col, title, th_h, ph_h, g_h in panels:
        ax = fig.add_subplot(gs[0, col])
        tg, pg = np.meshgrid(th_h, ph_h, indexing="ij")
        rr = np.tan(np.radians(tg / 2.0))
        pm = ax.pcolormesh(rr * np.cos(np.radians(pg)), rr * np.sin(np.radians(pg)), g_h, shading="gouraud", cmap="viridis", vmin=-0.12, vmax=0.35, rasterized=True)
        for deg in [15, 30, 45, 60]:
            rd = np.tan(np.radians(deg / 2.0))
            ax.add_patch(plt.Circle((0, 0), rd, fill=False, color="white", lw=0.55, ls="--", alpha=0.58))
            if deg in (30, 60):
                ax.text(rd * 0.74, rd * 0.67, f"{deg}°", color="white", fontsize=7.0, fontweight="bold")
        ax.add_patch(plt.Circle((0, 0), r_max, fill=False, color="#222222", lw=1.0))
        ax.set_xlim(-r_max - 0.04, r_max + 0.04); ax.set_ylim(-r_max - 0.04, r_max + 0.04)
        ax.set_aspect("equal"); ax.axis("off"); ax.set_title(title, fontsize=9.5, fontweight="bold", pad=8)
    cb = fig.colorbar(pm, ax=fig.axes[:3], shrink=0.80, pad=0.018)
    cb.set_label(r"Anisotropy $\chi(\theta, \varphi)$")

    sites = np.arange(1, 8)
    ax0 = fig.add_subplot(gs[1, 0])
    ax0.plot(sites, z_world_init - z_world_init.mean(), "o:", color="#6b7280", lw=1.4, label="0039.ms initial")
    ax0.errorbar(sites, z_sn_fit - z_world_init.mean(), yerr=dz_sn_sd, fmt="s-", color="#d95f02", lw=2.0, capsize=3.5, label=r"SR AD Fit ($\pm 1\sigma$)")
    ax0.set_xticks(sites); ax0.set_xlabel("Inequivalent Sn Emitter Site (1–7)"); ax0.set_ylabel(r"$z_{\mathrm{Sn}} - \langle z_0 \rangle$ [Å]")
    ax0.set_title("7-Emitter Sn Buckling Wave", fontweight="bold", pad=6); ax0.grid(alpha=0.28, ls="--"); ax0.legend(fontsize=8.2)

    ax1 = fig.add_subplot(gs[1, 1])
    ax1.errorbar(sites - 0.08, dz_au1, yerr=dz_au1_sd, fmt="o-", color="#1b9e77", lw=1.9, capsize=3.2, label=r"$\Delta z_{\mathrm{Au}_1}$")
    ax1.plot(sites + 0.08, dr_au1, "^--", color="#7570b3", lw=1.6, label=r"$\Delta r_{\mathrm{Au}_1}$")
    ax1.axhline(0.0, color="#333333", lw=0.8); ax1.set_xticks(sites)
    ax1.set_xlabel("Inequivalent Sn Emitter Site (1–7)"); ax1.set_ylabel("1st-Shell Au Relaxation [Å]")
    ax1.set_title("Per-Site 1st-Shell Au Relaxation", fontweight="bold", pad=6); ax1.grid(alpha=0.28, ls="--"); ax1.legend(fontsize=8.2)

    ev28 = f28["eigvals"]
    ax2 = fig.add_subplot(gs[1, 2])
    ax2.plot(np.arange(1, len(ev28) + 1), np.log10(ev28), "o-", color="#1f4e79", lw=1.8, ms=4.2)
    ax2.axhline(np.log10(1e-3 * ev28[0]), color="crimson", ls="--", lw=1.1, label=f"Eff. rank = {f28['eff_rank']}/28")
    ax2.set_xlabel(r"Fisher Eigenmode Index $k$ (28D struct.)"); ax2.set_ylabel(r"$\log_{10}(\lambda_k)$ [Å$^{-2}$]")
    ax2.set_title("28D Structural Fisher Spectrum", fontweight="bold", pad=6); ax2.grid(alpha=0.28, ls="--"); ax2.legend(fontsize=8.2)

    fig.suptitle(
        rf"Benchmark B (v0.4.2 SR) — Sn/Au(111) Direct $R=9$ Å $P=30$ Fit (val $R_{{\mathrm{{sc}}}}$: {m_init_va['R_quad_sc']:.3f} $\rightarrow$ {m_fit_va['R_quad_sc']:.3f}, $r={m_fit_all['r']:+.3f}$)",
        fontsize=11.8, fontweight="bold",
    )
    fig.savefig(OUT_DIR / "e_highp_snau111_buckling.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved updated JSON & PNG.", flush=True)


if __name__ == "__main__":
    main()
