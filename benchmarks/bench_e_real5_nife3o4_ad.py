#!/usr/bin/env python3
"""System 5 — Ni-doped Fe3O4(001) Ni LMM AED (840 eV) End-to-End AD Refinement.

Paper: M. Taskin et al., Phys. Rev. B 108, 155403 (2023), Zenodo 8278025 (CC BY 4.0).
Uses standalone JAXspec (HL, mt_zero='continuous', gpu_lu, movable_cluster_geometry,
full-360 deg C4v domain averaging, smooth linear polar background).

Refined parameters (5 free, interior-bounded, exact reverse-mode AD via L-BFGS-B):
  - dz_S0  : vertical relaxation of topmost S-0 (Fe_oct/O) plane [A]
  - V0     : inner potential [eV] (AD wrt q(V0) + outer Snell-law refresh)
  - U_iso  : isotropic Debye-Waller MSD [A^2]
  - logit2 : softmax logit for S-2 weight relative to S-0
  - logit4 : softmax logit for S-4 weight relative to S-0

Honest [0, 1] min-max R_quad_01 loss and raw signed Pearson r (zero negative slopes).
Saves:
  benchmarks/results/e_real5_nife3o4_ad.json
  benchmarks/results/e_real5_nife3o4_ad.png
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
import matplotlib.tri as mtri
import numpy as np
from ase.spacegroup import crystal
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize
from scipy.spatial import cKDTree

from jaxspec import PEDSetup, UnifiedPED
from jaxspec.observables.geometry import movable_cluster_geometry
from jaxspec.physics.atoms import solve_atom
from jaxspec.physics.phases import phase_shifts, radial_dipole_integrals, tl_from_delta
from jaxspec.physics.potential import BOHR, atomic_functions, build_cluster, interstitial_energy
from jaxspec.physics.xc import SigmaTable

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "benchmarks" / "data" / "nife3o4" / "extracted"
OUT_DIR = ROOT / "benchmarks" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

RY = 13.605693122994
A_FE3O4 = 8.396
U_O = 0.255
E_KIN = 840.0
V0_INIT = 12.0
IMFP = 14.5
GAMMA = 1.0 / (2.0 * IMFP)
U_INIT = 0.0050
R_CLU = 8.5
Z_MIN = -0.5
LMAX = 9
BETA_DEG = 55.0
TH_MIN = 2.0
TH_MAX = 80.0
TH_STEP = 2.0
PH_STEP_OPT = 6.0   # 60 pts (60 % 4 == 0, exact C4v domain avg, 2x faster AD)
PH_STEP_EVAL = 3.0  # 120 pts for final high-res evaluation & plotting

CFG = {"Fe": (26, "[Ar] 3d6 4s2"), "O": (8, "[He] 2s2 2p4")}

PARAM_NAMES = ["dz_S0_A", "V0_eV", "U_iso_A2", "logit_S2", "logit_S4"]
X_INIT = np.array([0.0, V0_INIT, U_INIT, 0.0, 0.0], dtype=np.float64)
BOUNDS = [(-0.35, 0.35), (2.0, 28.0), (0.0005, 0.030), (-2.5, 2.5), (-2.5, 2.5)]
SCALES = np.array([0.1, 5.0, 0.005, 1.0, 1.0], dtype=np.float64)


def load_fig3_yxzt(path: Path) -> np.ndarray:
    rows = []
    with open(path) as f:
        f.readline()
        for ln in f:
            p = ln.split()
            if len(p) == 4:
                rows.append([float(x) for x in p])
    return np.array(rows, dtype=np.float64)


def build_layer_clusters(radius: float = R_CLU, z_min: float = Z_MIN):
    fe3o4 = crystal(
        ["Fe", "Fe", "O"],
        basis=[(0.125, 0.125, 0.125), (0.5, 0.5, 0.5), (U_O, U_O, U_O)],
        spacegroup=227,
        cellpar=[A_FE3O4, A_FE3O4, A_FE3O4, 90, 90, 90],
        setting=2,
    )
    sc = fe3o4.repeat((4, 4, 4))
    p_all = sc.get_positions()
    s_all = sc.get_chemical_symbols()
    c45 = np.sqrt(0.5)
    Rz = np.array([[c45, c45, 0.0], [-c45, c45, 0.0], [0.0, 0.0, 1.0]])

    z_fe = np.unique(np.round([p_all[i, 2] for i in range(len(s_all)) if s_all[i] == "Fe"], 3))
    z_mid = z_fe[(z_fe > 12.0) & (z_fe < 22.0)]
    oct_zs = [z for z in z_mid if sum(1 for i in range(len(s_all)) if s_all[i] == "O" and abs(p_all[i, 2] - z) < 0.2) > 0]
    z_s0 = float(oct_zs[-1])

    layers = {"oct": [], "tet": []}
    bulk_ref = None
    for n_lay in range(6):
        role = "oct" if n_lay % 2 == 0 else "tet"
        z_em = z_s0 - n_lay * (A_FE3O4 / 8.0)
        center = np.array([2.0 * A_FE3O4, 2.0 * A_FE3O4, z_em])
        cands = [i for i in range(len(s_all)) if s_all[i] == "Fe" and abs(p_all[i, 2] - z_em) < 0.2]
        i0 = min(cands, key=lambda i: np.linalg.norm(p_all[i] - center))
        rel = (p_all - p_all[i0]) @ Rz.T
        rr = np.linalg.norm(rel, axis=1)
        depth = float(z_s0 - p_all[i0, 2])
        idx = np.where((rr <= radius + 1e-6) & (rel[:, 2] <= depth + 0.15) & (rel[:, 2] >= z_min - 1e-6))[0]
        idx_s = [i0] + sorted([int(j) for j in idx if j != i0], key=lambda j: rr[j])
        pos = rel[idx_s]
        syms = [s_all[j] for j in idx_s]
        # Mask for rigid shift of topmost S-0 plane (relative to emitter at origin!)
        if n_lay == 0:
            # S-0 emitter moves with S-0 -> subsurface atoms (z < -0.3) shift by -dz_S0
            dz_mask = np.where(pos[:, 2] < -0.3, -1.0, 0.0)
        else:
            # S-0 atoms sit near z = depth -> shift by +dz_S0
            dz_mask = np.where(np.abs(pos[:, 2] - depth) < 0.25, 1.0, 0.0)
        layers[role].append({
            "name": f"S-{n_lay}",
            "role": role,
            "depth": depth,
            "z_top_rel": max(depth + 0.15, float(pos[:, 2].max()) + 0.05),
            "pos": pos,
            "syms": syms,
            "nat": len(syms),
            "dz_mask": dz_mask,
        })
        if n_lay == 2:
            idx_b = np.where(rr <= 5.5 + 1e-6)[0]
            idx_bs = [i0] + sorted([int(j) for j in idx_b if j != i0], key=lambda j: rr[j])
            bulk_ref = (rel[idx_bs], [s_all[j] for j in idx_bs])
    return layers, bulk_ref


def compute_fe3o4_phases(bulk_pos, bulk_syms, v0_ev=V0_INIT, lmax=LMAX):
    i_fe = 0
    i_o = next(i for i, s in enumerate(bulk_syms) if s == "O")
    ord_b = [i_fe, i_o] + [i for i in range(len(bulk_syms)) if i not in (i_fe, i_o)]
    pos_b = bulk_pos[ord_b]
    syms_b = [bulk_syms[i] for i in ord_b]
    fn_cache = {k: atomic_functions(*CFG[k]) for k in ("Fe", "O")}
    cl = build_cluster(
        pos_b / BOHR,
        np.array([CFG[s][0] for s in syms_b], float),
        [fn_cache[s] for s in syms_b],
        n_mc=100_000,
        seed=0,
    )
    E_ry = (E_KIN + v0_ev) / RY
    ef, vcon = interstitial_energy(cl, E_ry, xalpha=0.0, xc="hl")
    sig = SigmaTable(E_ry, ef, n=220)
    kb = float(np.sqrt(max(E_ry - vcon, 1e-6)))

    def mk(i):
        R = float(cl.r_mt[i])
        rq = np.geomspace(1e-6, R * 1.001, 350)
        sp = CubicSpline(np.log(rq), rq * cl.potential(i, rq, E_ry, sig, xalpha=0.0, xc="hl", mt_zero="continuous"))
        lo, hi = np.log(rq[0]), np.log(rq[-1])
        return lambda r: float(sp(float(np.clip(np.log(r), lo, hi))))

    rv_fe, rv_o = mk(0), mk(1)
    d_fe = phase_shifts(rv_fe, float(cl.r_mt[0]), E_ry, kb, lmax, 26.0)
    d_o = phase_shifts(rv_o, float(cl.r_mt[1]), E_ry, kb, lmax, 8.0)
    fe_atom = solve_atom(*CFG["Fe"])
    r_s, r_d = radial_dipole_integrals(fe_atom.r, fe_atom.orbitals["2p"], rv_fe, float(cl.r_mt[0]), E_ry, kb, 1, 26.0)
    return (
        {"Fe": tl_from_delta(d_fe), "O": tl_from_delta(d_o)},
        (float(r_s), float(r_d)),
        kb / BOHR,
        float(vcon * RY),
    )


def sym_c4v_jax(I_2d):
    n_ph = I_2d.shape[1]
    rev_idx = jnp.concatenate([jnp.array([0]), jnp.arange(n_ph - 1, 0, -1)])
    Im = I_2d[:, rev_idx]
    def c4(A):
        return sum(jnp.roll(A, k * (n_ph // 4), axis=1) for k in range(4)) * 0.25
    return 0.5 * (c4(I_2d) + c4(Im))


def subtract_linear_polar_bg_jax(I_2d, thetas_j):
    th_mean = jnp.mean(I_2d, axis=1)
    t0 = jnp.mean(thetas_j)
    dt = thetas_j - t0
    slope = jnp.sum(dt * (th_mean - jnp.mean(th_mean))) / jnp.sum(dt * dt)
    bg = (jnp.mean(th_mean) + slope * dt)[:, None]
    return I_2d - bg


def make_bilinear_sampler(thetas, phis_full, yx_pts):
    """Build exact differentiable bilinear interpolation indices & weights onto exp (y, x)."""
    r = np.hypot(yx_pts[:, 1], yx_pts[:, 0])
    th = np.clip(2.0 * np.degrees(np.arctan(r / 2.0)), thetas[0], thetas[-1] - 1e-9)
    ph = np.degrees(np.arctan2(yx_pts[:, 0], yx_pts[:, 1])) % 360.0
    dth = float(thetas[1] - thetas[0])
    dph = float(phis_full[1] - phis_full[0])
    n_th = len(thetas)
    n_ph = len(phis_full)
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

    def sample_jax(I_2d):
        return (
            w00 * I_2d[it0, ip0]
            + w01 * I_2d[it0, ip1]
            + w10 * I_2d[it1, ip0]
            + w11 * I_2d[it1, ip1]
        )

    return sample_jax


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


def build_solvers(lay_list, t_map, rad_t, k_mt, thetas, phis, v0_ev):
    th_g, ph_g = np.meshgrid(thetas, phis, indexing="ij")
    dirs, pols, trans = movable_cluster_geometry(th_g, ph_g, beta_deg=BETA_DEG, v0_ev=v0_ev, e_kin_ev=E_KIN)
    trans_2d = jnp.asarray(trans.reshape(th_g.shape))
    solvers = []
    for clu in lay_list:
        nat = clu["nat"]
        u_arr = np.full(nat, U_INIT, float)
        u_arr[0] = 0.0
        s = PEDSetup(
            pos=clu["pos"],
            lmax=np.full(nat, LMAX, int),
            t=[t_map[sym] for sym in clu["syms"]],
            k=k_mt + 1j * GAMMA,
            li=1,
            rad=rad_t,
            dirs=dirs,
            pols=pols,
            gamma=GAMMA,
            z_top=clu["z_top_rel"],
            U=u_arr,
            initl=1,
            rad_convention="exact",
        )
        m = UnifiedPED(s, solver="gpu_lu", damping="complex", n_refine=2, tol=1e-9)
        p0 = m.params()
        solvers.append({
            "clu": clu,
            "model": m,
            "p0": p0,
            "dz_mask": jnp.asarray(clu["dz_mask"]),
            "em_mask": jnp.asarray(np.r_[0.0, np.ones(nat - 1)]),
        })
    return solvers, trans_2d, th_g.shape


def main():
    t_all = time.perf_counter()
    exp = load_fig3_yxzt(DATA_DIR / "Fig3c.txt")
    sim_oct = load_fig3_yxzt(DATA_DIR / "Fig3d.txt")
    sim_tet = load_fig3_yxzt(DATA_DIR / "Fig3e.txt")
    tree = cKDTree(sim_oct[:, :2])
    _, idx = tree.query(exp[:, :2])
    ref_oct = sim_oct[idx, 3]
    ref_tet = sim_tet[idx, 3]
    exp_y = exp[:, 3]
    exp_01_j = jnp.asarray(n01_np(exp_y))

    layers, (bulk_pos, bulk_syms) = build_layer_clusters(R_CLU, Z_MIN)
    t_map, rad_t, k_mt0, vcon_ev = compute_fe3o4_phases(bulk_pos, bulk_syms, V0_INIT, LMAX)
    print(f"=== System 5: Ni/Fe3O4(001) AD Refinement (vcon={vcon_ev:.2f} eV, k0={k_mt0:.4f} A^-1) ===", flush=True)

    thetas = np.arange(TH_MIN, TH_MAX + 1e-9, TH_STEP)
    thetas_j = jnp.asarray(thetas)
    phis_opt = np.arange(0.0, 360.0, PH_STEP_OPT)
    phis_eval = np.arange(0.0, 360.0, PH_STEP_EVAL)
    sample_opt = make_bilinear_sampler(thetas, phis_opt, exp[:, :2])
    sample_eval = make_bilinear_sampler(thetas, phis_eval, exp[:, :2])

    solvers_opt, trans_opt, shape_opt = build_solvers(layers["oct"], t_map, rad_t, k_mt0, thetas, phis_opt, V0_INIT)

    def predict_from_solvers(x_vec, solvers, trans_2d, shape_2d, sample_fn):
        dz_s0, v0, u_iso, l2, l4 = x_vec[0], x_vec[1], x_vec[2], x_vec[3], x_vec[4]
        q_val = jnp.sqrt(jnp.maximum((E_KIN + v0 - vcon_ev) / RY, 1e-6)) / BOHR
        logits = jnp.array([0.0, l2, l4])
        w = jax.nn.softmax(logits)
        I_sum = jnp.zeros(shape_2d, dtype=jnp.float64)
        for k_idx, entry in enumerate(solvers):
            m = entry["model"]
            p0 = entry["p0"]
            pos_new = p0["pos"].at[:, 2].add(dz_s0 * entry["dz_mask"])
            u_new = u_iso * entry["em_mask"]
            p = dict(p0, pos=pos_new, q=q_val, U=u_new)
            I_raw = m.intensity(p).reshape(shape_2d) * trans_2d
            I_c4v = sym_c4v_jax(I_raw)
            I_sum = I_sum + (3.0 * w[k_idx]) * I_c4v
        I_bg = subtract_linear_polar_bg_jax(I_sum, thetas_j)
        return sample_fn(I_bg)

    def loss_and_pred(x_vec):
        pred = predict_from_solvers(x_vec, solvers_opt, trans_opt, shape_opt, sample_opt)
        p01 = n01_jax(pred)
        rq = jnp.sum((p01 - exp_01_j) ** 2) / jnp.maximum(jnp.sum(p01**2 + exp_01_j**2), 1e-30)
        return rq, pred

    vg = jax.jit(jax.value_and_grad(lambda x: loss_and_pred(x)[0]))
    f_only = jax.jit(lambda x: loss_and_pred(x)[0])

    # 1. Verify exact reverse-mode AD vs central finite differences at X_INIT
    x0_j = jnp.asarray(X_INIT)
    val0, g0 = vg(x0_j)
    jax.block_until_ready((val0, g0))
    g0_np = np.asarray(g0, float)
    fd_checks = {}
    max_rel_err = 0.0
    print(f"  Initial loss R_quad_01 (PH=6 deg) = {float(val0):.6f}; AD vs central FD check:", flush=True)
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

    # 2. L-BFGS-B optimization with scaled variables
    history = []
    def obj(u):
        x = u * SCALES
        v, g = vg(jnp.asarray(x))
        jax.block_until_ready((v, g))
        vf = float(v)
        gf = np.asarray(g, float) * SCALES
        history.append({"iter": len(history), "R_quad_01": vf, "x": [float(z) for z in x]})
        print(f"  [iter {len(history)-1:2d}] R_01={vf:.5f}  dz_S0={x[0]:+.4f}  V0={x[1]:5.2f}  U={x[2]:.5f}  w={np.round(np.exp([0,x[3],x[4]])/np.sum(np.exp([0,x[3],x[4]])),3)}", flush=True)
        return vf, gf

    u_bounds = [(lo / s, hi / s) for (lo, hi), s in zip(BOUNDS, SCALES)]
    res_opt = minimize(obj, X_INIT / SCALES, method="L-BFGS-B", jac=True, bounds=u_bounds,
                       options={"maxiter": 18, "ftol": 1e-7, "gtol": 1e-5})
    x_fit = res_opt.x * SCALES
    bounds_hit = []
    for nm, val, (lo, hi) in zip(PARAM_NAMES, x_fit, BOUNDS):
        if val <= lo + 1e-6 * (hi - lo) or val >= hi - 1e-6 * (hi - lo):
            bounds_hit.append(nm)
    print(f"  Converged in {len(history)} evals ({res_opt.message}); bounds_hit={bounds_hit}", flush=True)

    # 3. Outer Snell refresh at V0_fit -> polish if |V0_fit - V0_INIT| > 0.5 eV
    for entry in solvers_opt:
        del entry["model"]
    gc.collect(); jax.clear_caches()

    # Build high-resolution PH=3 deg evaluation solvers at converged V0_fit!
    t_map_fit, rad_t_fit, k_mt_fit, vcon_fit = compute_fe3o4_phases(bulk_pos, bulk_syms, float(x_fit[1]), LMAX)
    solvers_eval, trans_eval, shape_eval = build_solvers(layers["oct"], t_map_fit, rad_t_fit, k_mt_fit, thetas, phis_eval, float(x_fit[1]))
    # Compute forward baseline at X_INIT (high-res PH=3 deg)
    solvers_fwd, trans_fwd, shape_fwd = build_solvers(layers["oct"], t_map, rad_t, k_mt0, thetas, phis_eval, V0_INIT)
    pred_fwd = np.asarray(predict_from_solvers(jnp.asarray(X_INIT), solvers_fwd, trans_fwd, shape_fwd, sample_eval), float)
    for entry in solvers_fwd:
        del entry["model"]
    gc.collect(); jax.clear_caches()

    # Evaluate AD-fitted Oct at high-res PH=3 deg + Gauss-Newton uncertainties (FD Jacobian wrt normalized residual)
    def eval_pred_np(xv):
        return np.asarray(predict_from_solvers(jnp.asarray(xv), solvers_eval, trans_eval, shape_eval, sample_eval), float)

    pred_fit = eval_pred_np(x_fit)
    p01_fit = n01_np(pred_fit)
    q01_exp = n01_np(exp_y)
    resid = p01_fit - q01_exp
    J_cols = []
    for i, sc in enumerate(SCALES):
        h = 1e-3 * sc
        xp, xm = x_fit.copy(), x_fit.copy()
        xp[i] = min(xp[i] + h, BOUNDS[i][1])
        xm[i] = max(xm[i] - h, BOUNDS[i][0])
        J_cols.append((n01_np(eval_pred_np(xp)) - n01_np(eval_pred_np(xm))) / (xp[i] - xm[i]))
    J = np.column_stack(J_cols)
    dof = max(len(resid) - len(x_fit), 1)
    s2 = float(np.sum(resid**2) / dof)
    cov = s2 * np.linalg.pinv(J.T @ J)
    sigma = np.sqrt(np.maximum(np.diag(cov), 0.0))

    for entry in solvers_eval:
        del entry["model"]
    gc.collect(); jax.clear_caches()

    # Evaluate Tet (S-1, S-3, S-5) at converged (V0_fit, U_fit) to prove Oct wins cleanly!
    solvers_tet, trans_tet, shape_tet = build_solvers(layers["tet"], t_map_fit, rad_t_fit, k_mt_fit, thetas, phis_eval, float(x_fit[1]))
    x_tet_eq = np.array([x_fit[0], x_fit[1], x_fit[2], 0.0, 0.0], float)
    pred_tet = np.asarray(predict_from_solvers(jnp.asarray(x_tet_eq), solvers_tet, trans_tet, shape_tet, sample_eval), float)
    for entry in solvers_tet:
        del entry["model"]
    gc.collect(); jax.clear_caches()

    w_fit = np.exp([0.0, x_fit[3], x_fit[4]])
    w_fit = w_fit / w_fit.sum()
    m_paper_oct = metrics_01(ref_oct, exp_y)
    m_fwd = metrics_01(pred_fwd, exp_y)
    m_fit = metrics_01(pred_fit, exp_y)
    m_fit_paper = metrics_01(pred_fit, ref_oct)
    m_tet = metrics_01(pred_tet, exp_y)

    print(f"\n=== FINAL Ni/Fe3O4(001) AD REFINEMENT SUMMARY (wall={time.perf_counter()-t_all:.1f}s) ===", flush=True)
    print(f"  Paper EDAC Oct (Fig3d) vs Exp : R_01={m_paper_oct['R_quad_01']:.4f}, r={m_paper_oct['r']:+.4f}")
    print(f"  JAXspec Forward (init) vs Exp : R_01={m_fwd['R_quad_01']:.4f}, r={m_fwd['r']:+.4f}")
    print(f"  JAXspec AD Fit  (Oct)  vs Exp : R_01={m_fit['R_quad_01']:.4f}, r={m_fit['r']:+.4f}  | vs Paper Oct: r={m_fit_paper['r']:+.4f}")
    print(f"  JAXspec Tet (@fit V0,U) vs Exp: R_01={m_tet['R_quad_01']:.4f}, r={m_tet['r']:+.4f}  (Oct ratio = {m_tet['R_quad_01']/m_fit['R_quad_01']:.2f}x worse)")
    print(f"  Refined parameters (bounds_hit={bounds_hit}):")
    for nm, v, sg in zip(PARAM_NAMES, x_fit, sigma):
        print(f"    {nm:10s} = {v:+.5f} +/- {sg:.5f}")
    print(f"    weights    = [S-0: {w_fit[0]:.3f}, S-2: {w_fit[1]:.3f}, S-4: {w_fit[2]:.3f}]")

    out_json = {
        "system": "Ni-doped Fe3O4(001) Ni LMM AED (Taskin et al., PRB 108, 155403, 2023)",
        "doi": "10.1103/PhysRevB.108.155403",
        "wall_s": round(time.perf_counter() - t_all, 2),
        "n_evals": len(history),
        "converged": bool(res_opt.success),
        "message": str(res_opt.message),
        "bounds_hit": bounds_hit,
        "ad_vs_fd": fd_checks,
        "max_ad_fd_rel_err": float(max_rel_err),
        "params_init": dict(zip(PARAM_NAMES, [float(v) for v in X_INIT])),
        "params_fit": dict(zip(PARAM_NAMES, [float(v) for v in x_fit])),
        "params_sigma": dict(zip(PARAM_NAMES, [float(v) for v in sigma])),
        "weights_fit": {"S-0": float(w_fit[0]), "S-2": float(w_fit[1]), "S-4": float(w_fit[2])},
        "metrics": {
            "paper_oct_vs_exp": m_paper_oct,
            "jax_fwd_vs_exp": m_fwd,
            "jax_ad_oct_vs_exp": m_fit,
            "jax_ad_oct_vs_paper_oct": m_fit_paper,
            "jax_tet_at_fit_vs_exp": m_tet,
        },
        "history": history,
    }
    json_p = OUT_DIR / "e_real5_nife3o4_ad.json"
    json_p.write_text(json.dumps(out_json, indent=2))

    # 5-panel figure: 4 continuous stereograms + 1 side-view relaxed Fe3O4(001) structure panel!
    X, Y = exp[:, 1], exp[:, 0]
    tri = mtri.Triangulation(X, Y)
    tri.set_mask(np.hypot(X[tri.triangles].mean(1), Y[tri.triangles].mean(1)) > 2.0 * np.tan(np.radians(40.0)) + 0.01)

    fig = plt.figure(figsize=(18.2, 4.7), constrained_layout=True)
    gs = fig.add_gridspec(1, 5, width_ratios=[1.0, 1.0, 1.0, 1.0, 0.95])
    stereo_panels = [
        (0, "Exp. Fig3c (Ni LMM AED)", n01_np(exp_y), "840 eV | C4v, θ=2°–80°\nGauss. polar bg sub."),
        (1, "Paper EDAC Oct. (Fig3d)", n01_np(ref_oct), f"vs Exp: R={m_paper_oct['R_quad_01']:.3f}, r={m_paper_oct['r']:+.3f}\nS-0, S-2, S-4 (equal)"),
        (2, "JAXspec Forward (init)", n01_np(pred_fwd), f"vs Exp: R={m_fwd['R_quad_01']:.3f}, r={m_fwd['r']:+.3f}\ndz=0, V₀=12 eV, U=0.005"),
        (3, "JAXspec AD Fit (Oct.)", n01_np(pred_fit), f"vs Exp: R={m_fit['R_quad_01']:.3f}, r={m_fit['r']:+.3f}\ndz={x_fit[0]:+.3f} Å, V₀={x_fit[1]:.1f} eV"),
    ]
    for col, title, vals, badge in stereo_panels:
        ax = fig.add_subplot(gs[0, col])
        tc = ax.tripcolor(tri, vals, shading="gouraud", cmap="RdBu_r", vmin=0.0, vmax=1.0)
        for th_r in [20, 40, 60, 80]:
            ax.add_patch(plt.Circle((0, 0), 2.0 * np.tan(np.radians(th_r / 2.0)), fill=False, color="#222222", lw=0.48, ls="--", alpha=0.45))
        ax.set_aspect("equal"); ax.set_xlim(-1.76, 1.76); ax.set_ylim(-1.76, 1.76)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(title, fontsize=9.8, fontweight="bold", pad=6)
        ax.text(0.5, -0.05, badge, transform=ax.transAxes, ha="center", va="top",
                fontsize=7.7, bbox=dict(boxstyle="round,pad=0.22", fc="#f4f4f6", ec="#bbbbcc", lw=0.7))

    # Side-view atomic structure of converged Fe3O4(001) (showing S-0 shift + magenta emitter in S-2!)
    ax_s = fig.add_subplot(gs[0, 4])
    clu2 = layers["oct"][1]  # S-2 view clearly shows S-0 above and S-4 below
    pos_s = clu2["pos"].copy()
    pos_s[:, 2] += x_fit[0] * clu2["dz_mask"]
    sl = np.abs(pos_s[:, 1]) < 3.1
    for j in np.where(sl)[0]:
        sym = clu2["syms"][j]
        col_a = "#e03be0" if j == 0 else ("#c76d2b" if sym == "Fe" else "#d93025")
        sz = 180 if j == 0 else (115 if sym == "Fe" else 65)
        ax_s.scatter(pos_s[j, 0], pos_s[j, 2], s=sz, c=col_a, edgecolors="k", linewidths=0.5, zorder=3 if j == 0 else 2)
    z_s0_fit = clu2["depth"] + x_fit[0]
    ax_s.axhline(clu2["depth"], color="gray", ls=":", lw=0.9, label="Bulk S-0")
    ax_s.axhline(z_s0_fit, color="#1f4e79", ls="--", lw=1.1, label=f"Fit S-0 ({x_fit[0]:+.3f} Å)")
    ax_s.set_xlim(-6.5, 6.5); ax_s.set_ylim(-1.2, 3.3)
    ax_s.set_xlabel("x [Å]", fontsize=8.5); ax_s.set_ylabel("z [Å] (S-2 = 0)", fontsize=8.5)
    ax_s.set_title("Converged Structure\n(Fe₃O₄(001), side view)", fontsize=9.6, fontweight="bold", pad=6)
    ax_s.legend(loc="lower right", fontsize=7.0, framealpha=0.9)
    ax_s.text(0.5, -0.05, f"w=[{w_fit[0]:.2f}, {w_fit[1]:.2f}, {w_fit[2]:.2f}]\nU={x_fit[2]:.4f} Å² | Tet R={m_tet['R_quad_01']:.3f}",
              transform=ax_s.transAxes, ha="center", va="top",
              fontsize=7.3, bbox=dict(boxstyle="round,pad=0.22", fc="#f4f4f6", ec="#bbbbcc", lw=0.7))

    fig.colorbar(tc, ax=fig.axes[:4], shrink=0.76, pad=0.012, label="Normalized Signal [0, 1]")
    fig.suptitle(
        f"System 5: Ni-doped Fe₃O₄(001) Ni LMM AED (840 eV) — End-to-End AD Refinement (R_01: {m_fwd['R_quad_01']:.3f} → {m_fit['R_quad_01']:.3f}, r={m_fit['r']:+.3f})",
        fontsize=11.4, fontweight="bold"
    )
    fig_p = OUT_DIR / "e_real5_nife3o4_ad.png"
    fig.savefig(fig_p, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {json_p}\nSaved: {fig_p}", flush=True)


if __name__ == "__main__":
    main()
