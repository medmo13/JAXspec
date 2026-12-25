#!/usr/bin/env python3
"""Benchmarks A + C (v0.4.2) — Ni-doped Fe3O4(001) Angular-Broadened Oxide Rumpling (P=20)
& Free-Atom 3D Local Cluster Tomography (P=61) + Leak-Free CV + Outer T(V0) Refresh + Race + Fisher.

Fixes in v0.4.2:
  - Removes dead zero-norm parameter ``dz_O_ap_bot`` (P = 20) and asserts ``||B[p]|| > 0``.
  - Zero-leakage CV: holds out outer polar band ``theta >= 68 deg`` (C4v-invariant)
    and normalizes predictions/targets using TRAIN-only min/max statistics.
  - Differentiates ``V0`` through ``snell_refract_jax`` inside ``predict_A`` and ``predict_C``.
  - Uses ``has_aux=True`` to eliminate duplicate forward evaluations per optimizer step.
  - Applies ``pair_distance_prior`` to all 3 layers (S-0, S-2, S-4) in Part A.
  - Adds 1 outer ``T(V0)`` phase-shift refresh when ``|V0_fit - V0_INIT| > 1.5 eV``.
  - Auto-detects solver (``gpu_lu`` when CUDA + ``libdmsgpu.so`` available, else ``lu``).

Saves:
  benchmarks/results/e_highp_fe3o4_tomography.json
  benchmarks/results/e_highp_fe3o4_tomography.png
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
from matplotlib.lines import Line2D
import numpy as np
from ase.spacegroup import crystal
from scipy.interpolate import CubicSpline
from scipy.optimize import differential_evolution, minimize
from scipy.spatial import cKDTree

from jaxspec import PEDSetup, UnifiedPED
from jaxspec.inverse import fisher_eigenspectrum, pair_distance_prior
from jaxspec.observables import (
    gaussian_angular_broaden,
    movable_cluster_geometry,
    snell_refract_jax,
    subtract_linear_polar_bg_jax,
    sym_c4v_jax,
)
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
IMFP_INIT = 14.5
U_INIT = 0.0050
FWHM_INIT = 3.0
BETA_DEG = 55.0
Z_MIN = -0.5

R_OPT, LMAX_OPT, PH_STEP_OPT = 6.5, 8, 6.0
R_EVAL, LMAX_EVAL, PH_STEP_EVAL = 8.5, 9, 3.0
TH_MIN, TH_MAX, TH_STEP = 2.0, 80.0, 2.0
CFG = {"Fe": (26, "[Ar] 3d6 4s2"), "O": (8, "[He] 2s2 2p4")}

# Part A (P = 20): 14 dead-free structural + (V0, U_iso, IMFP, fwhm_deg, logit_S2, logit_S4)
A_NAMES = [
    "dz_Fe_S0", "dz_O_S0", "dz_Fe_S1", "dz_Fe_S2", "dz_O_S2", "dz_Fe_S3", "dz_Fe_S4", "dz_O_S4",
    "dr_O_eq", "dz_O_ap_top", "dr_Fe_oct_1nn", "dz_Fe_oct_1nn", "dr_Fe_tet_1nn", "dz_Fe_tet_1nn",
    "V0_eV", "U_iso_A2", "IMFP_A", "fwhm_deg", "logit_S2", "logit_S4",
]
N_A_STRUCT = 14
A_INIT = np.array([0.0] * N_A_STRUCT + [V0_INIT, U_INIT, IMFP_INIT, FWHM_INIT, 0.0, 0.0], dtype=np.float64)
A_SCALES = np.array([0.10] * N_A_STRUCT + [4.0, 0.005, 4.0, 2.0, 1.0, 1.0], dtype=np.float64)
A_BOUNDS = [(-0.28, 0.28)] * N_A_STRUCT + [(8.0, 22.0), (0.0005, 0.030), (6.0, 28.0), (0.5, 10.0), (-2.5, 2.5), (-2.5, 2.5)]
REG_A = 3e-4

# Part C (P = 61): 19 free S-2 atoms (57 coords) + (V0, U_iso, fwhm_deg, dz_S0)
N_FREE_ATOMS = 19
C_NAMES = [f"a{i}_{c}" for i in range(1, N_FREE_ATOMS + 1) for c in ("dx", "dy", "dz")] + [
    "V0_eV", "U_iso_A2", "fwhm_deg", "dz_S0"
]
C_SCALES = np.array([0.10] * (3 * N_FREE_ATOMS) + [4.0, 0.005, 2.0, 0.10], dtype=np.float64)
C_BOUNDS = [(-0.28, 0.28)] * (3 * N_FREE_ATOMS) + [(8.0, 22.0), (0.0005, 0.030), (0.5, 10.0), (-0.28, 0.28)]
REG_C = 1.2e-3


def load_fig3_yxzt(path: Path) -> np.ndarray:
    rows = []
    with open(path) as f:
        f.readline()
        for ln in f:
            p = ln.split()
            if len(p) == 4:
                rows.append([float(x) for x in p])
    return np.array(rows, dtype=np.float64)


def build_layer_clusters(radius: float, z_min: float = Z_MIN):
    fe3o4 = crystal(
        ["Fe", "Fe", "O"],
        basis=[(0.125, 0.125, 0.125), (0.5, 0.5, 0.5), (U_O, U_O, U_O)],
        spacegroup=227, cellpar=[A_FE3O4, A_FE3O4, A_FE3O4, 90, 90, 90], setting=2,
    )
    sc = fe3o4.repeat((4, 4, 4))
    p_all, s_all = sc.get_positions(), sc.get_chemical_symbols()
    c45 = np.sqrt(0.5)
    Rz = np.array([[c45, c45, 0.0], [-c45, c45, 0.0], [0.0, 0.0, 1.0]])
    z_fe = np.unique(np.round([p_all[i, 2] for i in range(len(s_all)) if s_all[i] == "Fe"], 3))
    z_mid = z_fe[(z_fe > 12.0) & (z_fe < 22.0)]
    z_s0 = float([z for z in z_mid if sum(1 for i in range(len(s_all)) if s_all[i] == "O" and abs(p_all[i, 2] - z) < 0.2) > 0][-1])
    dz_lay = A_FE3O4 / 8.0
    oct_list, bulk_ref = [], None
    for n_lay in (0, 2, 4):
        z_em = z_s0 - n_lay * dz_lay
        center = np.array([2.0 * A_FE3O4, 2.0 * A_FE3O4, z_em])
        cands = [i for i in range(len(s_all)) if s_all[i] == "Fe" and abs(p_all[i, 2] - z_em) < 0.2]
        i0 = min(cands, key=lambda i: np.linalg.norm(p_all[i] - center))
        rel = (p_all - p_all[i0]) @ Rz.T
        rr = np.linalg.norm(rel, axis=1)
        depth = float(z_s0 - p_all[i0, 2])
        idx = np.where((rr <= radius + 1e-6) & (rel[:, 2] <= depth + 0.15) & (rel[:, 2] >= z_min - 1e-6))[0]
        idx_s = [i0] + sorted([int(j) for j in idx if j != i0], key=lambda j: rr[j])
        pos, syms = rel[idx_s], [s_all[j] for j in idx_s]
        nat = len(syms)
        lay_idx = np.rint((depth - pos[:, 2]) / dz_lay).astype(int)
        B = np.zeros((N_A_STRUCT, nat, 3), dtype=np.float64)
        for p_idx, l_tgt, sym_tgt in [(0, 0, "Fe"), (1, 0, "O"), (2, 1, "Fe"), (3, 2, "Fe"), (4, 2, "O"), (5, 3, "Fe"), (6, 4, "Fe"), (7, 4, "O")]:
            for j in range(nat):
                if lay_idx[j] == l_tgt and syms[j] == sym_tgt:
                    B[p_idx, j, 2] = 1.0
            if B[p_idx, 0, 2] != 0.0:
                B[p_idx, :, 2] -= B[p_idx, 0, 2]
        r_len = np.linalg.norm(pos, axis=1)
        r_hat = np.zeros_like(pos); nz = r_len > 1e-6; r_hat[nz] = pos[nz] / r_len[nz, None]
        for j in range(1, nat):
            d, dz = r_len[j], pos[j, 2]
            if syms[j] == "O" and d < 2.35:
                if abs(dz) < 0.5: B[8, j, :] = r_hat[j]
                elif dz > 0.5: B[9, j, 2] = 1.0
            elif syms[j] == "Fe" and 2.7 < d < 3.2:
                B[10, j, :] = r_hat[j]; B[11, j, 2] = 1.0
            elif syms[j] == "Fe" and 3.2 <= d < 3.85:
                B[12, j, :] = r_hat[j]; B[13, j, 2] = 1.0
        dz_s0_mask = np.where(pos[:, 2] < -0.3, -1.0, 0.0) if n_lay == 0 else np.where(np.abs(pos[:, 2] - depth) < 0.25, 1.0, 0.0)
        oct_list.append({
            "name": f"S-{n_lay}", "depth": depth, "z_top_rel": max(depth + 0.15, float(pos[:, 2].max()) + 0.05),
            "pos": pos, "syms": syms, "nat": nat, "B_struct": B, "dz_s0_mask": dz_s0_mask, "r_hat": r_hat,
        })
        if n_lay == 2:
            idx_b = np.where(rr <= 5.5 + 1e-6)[0]
            idx_bs = [i0] + sorted([int(j) for j in idx_b if j != i0], key=lambda j: rr[j])
            bulk_ref = (rel[idx_bs], [s_all[j] for j in idx_bs])
    for p_idx in range(N_A_STRUCT):
        assert sum(np.linalg.norm(c["B_struct"][p_idx]) for c in oct_list) > 1e-12, f"Dead basis vector {A_NAMES[p_idx]}!"
    return oct_list, bulk_ref


def compute_fe3o4_phases(bulk_pos, bulk_syms, v0_ev, lmax):
    i_o = next(i for i, s in enumerate(bulk_syms) if s == "O")
    ord_b = [0, i_o] + [i for i in range(len(bulk_syms)) if i not in (0, i_o)]
    pos_b, syms_b = bulk_pos[ord_b], [bulk_syms[i] for i in ord_b]
    fn_cache = {k: atomic_functions(*CFG[k]) for k in ("Fe", "O")}
    cl = build_cluster(pos_b / BOHR, np.array([CFG[s][0] for s in syms_b], float), [fn_cache[s] for s in syms_b], n_mc=100_000, seed=0)
    E_ry = (E_KIN + v0_ev) / RY
    ef, vcon = interstitial_energy(cl, E_ry, xalpha=0.0, xc="hl")
    sig = SigmaTable(E_ry, ef, n=220)
    kb = float(np.sqrt(max(E_ry - vcon, 1e-6)))
    def mk(i):
        R = float(cl.r_mt[i]); rq = np.geomspace(1e-6, R * 1.001, 350)
        sp = CubicSpline(np.log(rq), rq * cl.potential(i, rq, E_ry, sig, xalpha=0.0, xc="hl", mt_zero="continuous"))
        lo, hi = np.log(rq[0]), np.log(rq[-1])
        return lambda r: float(sp(float(np.clip(np.log(r), lo, hi))))
    rv_fe, rv_o = mk(0), mk(1)
    d_fe = phase_shifts(rv_fe, float(cl.r_mt[0]), E_ry, kb, lmax, 26.0, relativistic=True)
    d_o = phase_shifts(rv_o, float(cl.r_mt[1]), E_ry, kb, lmax, 8.0, relativistic=True)
    fe_atom = solve_atom(*CFG["Fe"])
    r_s, r_d = radial_dipole_integrals(fe_atom.r, fe_atom.orbitals["2p"], rv_fe, float(cl.r_mt[0]), E_ry, kb, 1, 26.0, relativistic=True)
    return {"Fe": tl_from_delta(d_fe), "O": tl_from_delta(d_o)}, (float(r_s), float(r_d)), kb / BOHR, float(vcon * RY)


def make_bilinear_sampler(thetas, phis_full, yx_pts):
    r = np.hypot(yx_pts[:, 1], yx_pts[:, 0])
    th = np.clip(2.0 * np.degrees(np.arctan(r / 2.0)), thetas[0], thetas[-1] - 1e-9)
    ph = np.degrees(np.arctan2(yx_pts[:, 0], yx_pts[:, 1])) % 360.0
    dth, dph = float(thetas[1] - thetas[0]), float(phis_full[1] - phis_full[0])
    n_th, n_ph = len(thetas), len(phis_full)
    ft, fp = (th - thetas[0]) / dth, ph / dph
    it0 = np.clip(np.floor(ft).astype(int), 0, n_th - 2)
    ip0 = np.floor(fp).astype(int) % n_ph
    it1, ip1 = it0 + 1, (ip0 + 1) % n_ph
    wt, wp = ft - it0, fp - np.floor(fp)
    w00, w01, w10, w11 = (1 - wt) * (1 - wp), (1 - wt) * wp, wt * (1 - wp), wt * wp
    return lambda I_2d: w00 * I_2d[it0, ip0] + w01 * I_2d[it0, ip1] + w10 * I_2d[it1, ip0] + w11 * I_2d[it1, ip1]


def n01_np(v):
    return (v - v.min()) / max(v.max() - v.min(), 1e-30)


def n01_jax(v):
    lo, hi = jnp.min(v), jnp.max(v)
    return (v - lo) / jnp.maximum(hi - lo, 1e-30)


def metrics_01(pred, ref):
    p01, q01 = n01_np(pred), n01_np(ref)
    rq = float(np.sum((p01 - q01) ** 2) / max(np.sum(p01**2 + q01**2), 1e-30))
    return {"R_quad_01": rq, "r": float(np.corrcoef(pred, ref)[0, 1])}


def build_solvers(lay_list, t_map, rad_t, k_mt, lmax, thetas, phis, v0_ev, solver_override: str | None = None):
    th_g, ph_g = np.meshgrid(thetas, phis, indexing="ij")
    dirs, pols, trans = movable_cluster_geometry(th_g, ph_g, beta_deg=BETA_DEG, v0_ev=v0_ev, e_kin_ev=E_KIN)
    trans_2d = jnp.asarray(trans.reshape(th_g.shape))
    gam = 1.0 / (2.0 * IMFP_INIT)
    from jaxspec.algorithms import lu_gpu as _lg
    has_gpu = any(d.platform == "gpu" for d in jax.devices())
    if solver_override is not None:
        use_solver = solver_override
    else:
        use_solver = "gpu_lu" if (_lg.lib_path().exists() and has_gpu) else "lu"
    solvers = []
    for clu in lay_list:
        nat = clu["nat"]
        u_arr = np.full(nat, U_INIT, float); u_arr[0] = 0.0
        s = PEDSetup(
            pos=clu["pos"], lmax=np.full(nat, lmax, int), t=[t_map[sym] for sym in clu["syms"]],
            k=k_mt + 1j * gam, li=1, rad=rad_t, dirs=dirs, pols=pols,
            gamma=gam, z_top=clu["z_top_rel"], U=u_arr, initl=1, rad_convention="exact",
        )
        m = UnifiedPED(s, solver=use_solver, damping="complex", n_refine=2, tol=1e-9)
        solvers.append({
            "clu": clu, "model": m, "p0": m.params(),
            "B_struct": jnp.asarray(clu["B_struct"]),
            "dz_s0_mask": jnp.asarray(clu["dz_s0_mask"]),
            "em_mask": jnp.asarray(np.r_[0.0, np.ones(nat - 1)]),
        })
    return solvers, trans_2d, th_g.shape


def free_solvers(solvers):
    for e in solvers:
        if "model" in e:
            del e["model"]
    from jaxspec.algorithms import lu_gpu as _lg
    if _lg.lib_path().exists():
        try:
            _lg.free_all()
        except Exception:
            pass
    gc.collect(); jax.clear_caches()


def count_bounds_hit(names, x, bounds):
    return [nm for nm, v, (lo, hi) in zip(names, x, bounds) if v <= lo + 1e-6 * (hi - lo) or v >= hi - 1e-6 * (hi - lo)]


def main():
    t_all = time.perf_counter()
    exp = load_fig3_yxzt(DATA_DIR / "Fig3c.txt")
    sim_oct = load_fig3_yxzt(DATA_DIR / "Fig3d.txt")
    _, idx = cKDTree(sim_oct[:, :2]).query(exp[:, :2])
    ref_oct, exp_y = sim_oct[idx, 3], exp[:, 3]
    exp_01_j = jnp.asarray(n01_np(exp_y))

    # Zero-leakage CV: hold out outer polar band theta >= 68 deg (C4v-invariant), normalize with train-only stats
    th_pts = 2.0 * np.degrees(np.arctan(np.hypot(exp[:, 1], exp[:, 0]) / 2.0))
    val_mask = th_pts >= 68.0
    train_mask = ~val_mask
    tr_j = jnp.asarray(train_mask, dtype=jnp.float64)
    exp_tr_lo, exp_tr_hi = float(exp_y[train_mask].min()), float(exp_y[train_mask].max())
    exp_01_j = jnp.asarray((exp_y - exp_tr_lo) / max(exp_tr_hi - exp_tr_lo, 1e-30))

    def n01_tr_jax(v):
        lo = jnp.min(jnp.where(tr_j > 0.5, v, 1e30))
        hi = jnp.max(jnp.where(tr_j > 0.5, v, -1e30))
        return (v - lo) / jnp.maximum(hi - lo, 1e-30)

    thetas = np.arange(TH_MIN, TH_MAX + 1e-9, TH_STEP)
    thetas_j = jnp.asarray(thetas)
    phis_opt = np.arange(0.0, 360.0, PH_STEP_OPT)
    phis_eval = np.arange(0.0, 360.0, PH_STEP_EVAL)
    phis_opt_j, phis_eval_j = jnp.asarray(phis_opt), jnp.asarray(phis_eval)
    th_g_opt, ph_g_opt = np.meshgrid(thetas, phis_opt, indexing="ij")
    th_g_ev, ph_g_ev = np.meshgrid(thetas, phis_eval, indexing="ij")
    th_opt_rad_j, ph_opt_rad_j = jnp.asarray(np.radians(th_g_opt.ravel())), jnp.asarray(np.radians(ph_g_opt.ravel()))
    th_ev_rad_j, ph_ev_rad_j = jnp.asarray(np.radians(th_g_ev.ravel())), jnp.asarray(np.radians(ph_g_ev.ravel()))
    sample_opt = make_bilinear_sampler(thetas, phis_opt, exp[:, :2])
    sample_eval = make_bilinear_sampler(thetas, phis_eval, exp[:, :2])

    oct_opt, (bulk_pos, bulk_syms) = build_layer_clusters(R_OPT, Z_MIN)
    t_map_opt, rad_opt, k_opt, vcon_opt = compute_fe3o4_phases(bulk_pos, bulk_syms, V0_INIT, LMAX_OPT)
    print(f"=== Fe3O4(001) v0.4.2 High-P Suite (dead-free P=20/61, Snell AD, spherical FWHM, polar-band CV tr={int(train_mask.sum())}/va={int(val_mask.sum())}) ===", flush=True)
    solvers_opt, _trans_opt, shape_opt = build_solvers(oct_opt, t_map_opt, rad_opt, k_opt, LMAX_OPT, thetas, phis_opt, V0_INIT)

    # --- PART A (P = 20) ---
    print("\n--- Part A: P = 20 Dead-Free 5-Layer Rumpling + Ni-O Shell + Snell AD ---", flush=True)

    def predict_A(x_vec, solvers, shape_2d, phis_j, sample_fn, vcon_ref, th_rad_j, ph_rad_j):
        dx_s = x_vec[:N_A_STRUCT]
        v0, u_iso, imfp, fwhm, l2, l4 = x_vec[14], x_vec[15], x_vec[16], x_vec[17], x_vec[18], x_vec[19]
        q_val = jnp.sqrt(jnp.maximum((E_KIN + v0 - vcon_ref) / RY, 1e-6)) / BOHR
        kap_val = 1.0 / (2.0 * imfp)
        dirs_v, trans_v = snell_refract_jax(th_rad_j, ph_rad_j, v0, E_KIN)
        trans_2d = trans_v.reshape(shape_2d)
        w = jax.nn.softmax(jnp.array([0.0, l2, l4]))
        Isum = jnp.zeros(shape_2d, dtype=jnp.float64)
        for ki, e in enumerate(solvers):
            p0 = e["p0"]
            pos_n = p0["pos"] + jnp.einsum("p,pjc->jc", dx_s, e["B_struct"])
            Ir = e["model"].intensity(dict(p0, pos=pos_n, q=q_val, kappa=kap_val, gamma=kap_val, dirs=dirs_v, U=u_iso * e["em_mask"])).reshape(shape_2d) * trans_2d
            Isum = Isum + (3.0 * w[ki]) * sym_c4v_jax(Ir)
        I_bg = subtract_linear_polar_bg_jax(Isum, thetas_j)
        I_br = gaussian_angular_broaden(I_bg, thetas_j, phis_j, fwhm)
        return sample_fn(I_br)

    def loss_A_parts(x_vec):
        pred = predict_A(x_vec, solvers_opt, shape_opt, phis_opt_j, sample_opt, vcon_opt, th_opt_rad_j, ph_opt_rad_j)
        p01 = n01_tr_jax(pred)
        rq = jnp.sum(tr_j * (p01 - exp_01_j) ** 2) / jnp.maximum(jnp.sum(tr_j * (p01**2 + exp_01_j**2)), 1e-30)
        reg_sum = 0.0
        for e in solvers_opt:
            pos_ref = e["p0"]["pos"]
            pos_n = pos_ref + jnp.einsum("p,pjc->jc", x_vec[:N_A_STRUCT], e["B_struct"])
            reg_sum = reg_sum + pair_distance_prior(pos_n, pos_ref, r_cut=3.5, r_min_clash=1.4, sigma_bond=0.15)
        reg = (REG_A / len(solvers_opt)) * reg_sum
        return rq + reg, (rq, reg)

    vg_A = jax.jit(jax.value_and_grad(loss_A_parts, has_aux=True))
    f_A = jax.jit(lambda x: loss_A_parts(x)[0])

    _, gA0 = vg_A(jnp.asarray(A_INIT))
    gA0_np = np.asarray(gA0, float)
    ad_fd_A, max_rel_A = {}, 0.0
    for i in [0, 8, 14, 15, 17]:
        h = 1e-4 * A_SCALES[i]
        xp, xm = A_INIT.copy(), A_INIT.copy(); xp[i] += h; xm[i] -= h
        fd = (float(f_A(jnp.asarray(xp))) - float(f_A(jnp.asarray(xm)))) / (2.0 * h)
        rel = abs(gA0_np[i] - fd) / max(abs(fd), 1e-10)
        max_rel_A = max(max_rel_A, rel)
        ad_fd_A[A_NAMES[i]] = {"ad": float(gA0_np[i]), "fd": float(fd), "rel_err": float(rel)}
        print(f"  [A AD/FD] {A_NAMES[i]:12s}: rel={rel:.2e}", flush=True)
    assert max_rel_A < 1e-3

    hist_A = []; t_a0 = time.perf_counter()
    def obj_A(u):
        x = u * A_SCALES
        (v, (rq, rg)), g = vg_A(jnp.asarray(x)); jax.block_until_ready((v, g))
        hist_A.append({"eval": len(hist_A), "loss_total": float(v), "R_train_01": float(rq), "reg": float(rg)})
        print(f"  [A {len(hist_A)-1:2d}] R_tr={float(rq):.5f} reg={float(rg):.2e} V0={x[14]:5.2f} U={x[15]:.4f} fwhm={x[17]:4.2f}", flush=True)
        return float(v), np.asarray(g, float) * A_SCALES

    u_bA = [(lo / s, hi / s) for (lo, hi), s in zip(A_BOUNDS, A_SCALES)]
    res_A = minimize(obj_A, A_INIT / A_SCALES, method="L-BFGS-B", jac=True, bounds=u_bA, options={"maxiter": 20, "maxfun": 28, "ftol": 1e-7, "gtol": 1e-5})
    x_A_fit = res_A.x * A_SCALES
    outer_A = False
    if abs(float(x_A_fit[14]) - V0_INIT) > 1.5:
        v0_rA = float(x_A_fit[14]); outer_A = True
        print(f"  [A OUTER REFRESH] Recomputing SR T(V0={v0_rA:.2f} eV) and polishing...", flush=True)
        free_solvers(solvers_opt)
        t_map_r, rad_r, k_r, vcon_opt = compute_fe3o4_phases(bulk_pos, bulk_syms, v0_rA, LMAX_OPT)
        solvers_opt, _t, shape_opt = build_solvers(oct_opt, t_map_r, rad_r, k_r, LMAX_OPT, thetas, phis_opt, v0_rA)
        vg_A = jax.jit(jax.value_and_grad(loss_A_parts, has_aux=True))
        res_A2 = minimize(obj_A, x_A_fit / A_SCALES, method="L-BFGS-B", jac=True, bounds=u_bA, options={"maxiter": 8, "maxfun": 10, "ftol": 1e-7, "gtol": 1e-5})
        x_A_fit = res_A2.x * A_SCALES
        free_solvers(solvers_opt)
        solvers_opt, _t, shape_opt = build_solvers(oct_opt, t_map_opt, rad_opt, k_opt, LMAX_OPT, thetas, phis_opt, V0_INIT)
        vcon_opt = compute_fe3o4_phases(bulk_pos, bulk_syms, V0_INIT, LMAX_OPT)[3]
    dt_A = time.perf_counter() - t_a0
    bh_A = count_bounds_hit(A_NAMES, x_A_fit, A_BOUNDS)
    print(f"  [A DONE] {len(hist_A)} evals, {dt_A:.1f}s, outer_ref={outer_A}, bounds_hit={bh_A}", flush=True)

    # --- PART C (P = 61) ---
    print("\n--- Part C: P = 61 Spherical-Broadened 3D Local Tomography (S-2 19NN) + Snell AD ---", flush=True)
    pos_ref_s2 = solvers_opt[1]["p0"]["pos"]
    rng = np.random.default_rng(42)
    C_INIT = np.concatenate([np.clip(rng.normal(0.0, 0.08, 3 * N_FREE_ATOMS), -0.15, 0.15), [V0_INIT, U_INIT, FWHM_INIT, 0.0]])
    r_hat_s2 = oct_opt[1]["r_hat"][1 : 1 + N_FREE_ATOMS]

    def predict_C(x_vec, solvers, shape_2d, phis_j, sample_fn, vcon_ref, th_rad_j, ph_rad_j):
        dx_57 = x_vec[: 3 * N_FREE_ATOMS].reshape(N_FREE_ATOMS, 3)
        v0, u_iso, fwhm, dz_s0 = x_vec[-4], x_vec[-3], x_vec[-2], x_vec[-1]
        q_val = jnp.sqrt(jnp.maximum((E_KIN + v0 - vcon_ref) / RY, 1e-6)) / BOHR
        dirs_v, trans_v = snell_refract_jax(th_rad_j, ph_rad_j, v0, E_KIN)
        trans_2d = trans_v.reshape(shape_2d)
        Isum = jnp.zeros(shape_2d, dtype=jnp.float64)
        for ki, e in enumerate(solvers):
            p0 = e["p0"]
            pos_n = p0["pos"].at[:, 2].add(dz_s0 * e["dz_s0_mask"])
            if ki == 1:
                pos_n = pos_n.at[1 : 1 + N_FREE_ATOMS, :].add(dx_57)
            Ir = e["model"].intensity(dict(p0, pos=pos_n, q=q_val, dirs=dirs_v, U=u_iso * e["em_mask"])).reshape(shape_2d) * trans_2d
            Isum = Isum + sym_c4v_jax(Ir)
        I_bg = subtract_linear_polar_bg_jax(Isum, thetas_j)
        return sample_fn(gaussian_angular_broaden(I_bg, thetas_j, phis_j, fwhm))

    def loss_C_parts(x_vec):
        pred = predict_C(x_vec, solvers_opt, shape_opt, phis_opt_j, sample_opt, vcon_opt, th_opt_rad_j, ph_opt_rad_j)
        p01 = n01_tr_jax(pred)
        rq = jnp.sum(tr_j * (p01 - exp_01_j) ** 2) / jnp.maximum(jnp.sum(tr_j * (p01**2 + exp_01_j**2)), 1e-30)
        pos2 = pos_ref_s2.at[1 : 1 + N_FREE_ATOMS, :].add(x_vec[: 3 * N_FREE_ATOMS].reshape(N_FREE_ATOMS, 3))
        reg = REG_C * pair_distance_prior(pos2, pos_ref_s2, r_cut=3.5, r_min_clash=1.4, sigma_bond=0.15)
        return rq + reg, (rq, reg)

    vg_C = jax.jit(jax.value_and_grad(loss_C_parts, has_aux=True))
    f_C = jax.jit(lambda x: loss_C_parts(x)[0])
    f_C_parts = jax.jit(loss_C_parts)
    pred_C_jit = jax.jit(lambda x: n01_tr_jax(predict_C(x, solvers_opt, shape_opt, phis_opt_j, sample_opt, vcon_opt, th_opt_rad_j, ph_opt_rad_j)))

    _, gC0 = vg_C(jnp.asarray(C_INIT)); gC0_np = np.asarray(gC0, float)
    ad_fd_C, max_rel_C = {}, 0.0
    for i in [0, 1, 2, 57, 58, 59, 60]:
        h = 1e-4 * C_SCALES[i]
        xp, xm = C_INIT.copy(), C_INIT.copy(); xp[i] += h; xm[i] -= h
        fd = (float(f_C(jnp.asarray(xp))) - float(f_C(jnp.asarray(xm)))) / (2.0 * h)
        rel = abs(gC0_np[i] - fd) / max(abs(fd), 1e-10)
        max_rel_C = max(max_rel_C, rel)
        ad_fd_C[C_NAMES[i]] = {"ad": float(gC0_np[i]), "fd": float(fd), "rel_err": float(rel)}
        print(f"  [C AD/FD] {C_NAMES[i]:10s}: rel={rel:.2e}", flush=True)
    assert max_rel_C < 1e-3

    hist_C_ad = []; t_cad = time.perf_counter()
    def obj_C_ad(u):
        x = u * C_SCALES
        (v, (rq, rg)), g = vg_C(jnp.asarray(x)); jax.block_until_ready((v, g))
        hist_C_ad.append({"eval": len(hist_C_ad), "loss_total": float(v), "R_quad_01": float(rq), "reg": float(rg)})
        print(f"  [C-AD {len(hist_C_ad)-1:2d}] R_tr={float(rq):.5f} reg={float(rg):.2e} V0={x[-4]:5.2f} U={x[-3]:.4f} fwhm={x[-2]:4.2f} dzS0={x[-1]:+.4f}", flush=True)
        return float(v), np.asarray(g, float) * C_SCALES

    u_bC = [(lo / s, hi / s) for (lo, hi), s in zip(C_BOUNDS, C_SCALES)]
    res_C = minimize(obj_C_ad, C_INIT / C_SCALES, method="L-BFGS-B", jac=True, bounds=u_bC, options={"maxiter": 24, "maxfun": 30, "ftol": 1e-7, "gtol": 1e-5})
    x_C_fit = res_C.x * C_SCALES
    outer_C = False
    if abs(float(x_C_fit[-4]) - V0_INIT) > 1.5:
        v0_rC = float(x_C_fit[-4]); outer_C = True
        print(f"  [C OUTER REFRESH] Recomputing SR T(V0={v0_rC:.2f} eV) and polishing...", flush=True)
        free_solvers(solvers_opt)
        t_map_rc, rad_rc, k_rc, vcon_opt = compute_fe3o4_phases(bulk_pos, bulk_syms, v0_rC, LMAX_OPT)
        solvers_opt, _t, shape_opt = build_solvers(oct_opt, t_map_rc, rad_rc, k_rc, LMAX_OPT, thetas, phis_opt, v0_rC)
        vg_C = jax.jit(jax.value_and_grad(loss_C_parts, has_aux=True))
        f_C_parts = jax.jit(loss_C_parts)
        pred_C_jit = jax.jit(lambda x: n01_tr_jax(predict_C(x, solvers_opt, shape_opt, phis_opt_j, sample_opt, vcon_opt, th_opt_rad_j, ph_opt_rad_j)))
        res_C2 = minimize(obj_C_ad, x_C_fit / C_SCALES, method="L-BFGS-B", jac=True, bounds=u_bC, options={"maxiter": 8, "maxfun": 10, "ftol": 1e-7, "gtol": 1e-5})
        x_C_fit = res_C2.x * C_SCALES
    dt_cad = time.perf_counter() - t_cad
    bh_C = count_bounds_hit(C_NAMES, x_C_fit, C_BOUNDS)
    print(f"  [C-AD DONE] {len(hist_C_ad)} evals, {dt_cad:.1f}s, outer_ref={outer_C}, bounds_hit={len(bh_C)} ({bh_C[:6]}...)", flush=True)

    # Race: FD, NM, DE (capped at ~125 evals)
    hist_C_fd = []; t_cfd = time.perf_counter()
    def f_fd(u):
        if len(hist_C_fd) >= 125: return float(hist_C_fd[-1]["loss_total"])
        tot, (rq, _) = f_C_parts(jnp.asarray(u * C_SCALES))
        hist_C_fd.append({"eval": len(hist_C_fd), "loss_total": float(tot), "R_quad_01": float(rq)})
        return float(tot)
    minimize(f_fd, C_INIT / C_SCALES, method="L-BFGS-B", jac="2-point", bounds=u_bC, options={"maxiter": 2, "maxfun": 125})
    dt_cfd = time.perf_counter() - t_cfd

    hist_C_nm = []; t_cnm = time.perf_counter()
    def f_nm(u):
        u_c = np.clip(u, [b[0] for b in u_bC], [b[1] for b in u_bC])
        tot, (rq, _) = f_C_parts(jnp.asarray(u_c * C_SCALES))
        hist_C_nm.append({"eval": len(hist_C_nm), "loss_total": float(tot), "R_quad_01": float(rq)})
        return float(tot)
    minimize(f_nm, C_INIT / C_SCALES, method="Nelder-Mead", options={"maxfev": 125})
    dt_cnm = time.perf_counter() - t_cnm

    hist_C_de = []; t_cde = time.perf_counter()
    def f_de(u):
        tot, (rq, _) = f_C_parts(jnp.asarray(u * C_SCALES))
        hist_C_de.append({"eval": len(hist_C_de), "loss_total": float(tot), "R_quad_01": float(rq)})
        return float(tot)
    differential_evolution(f_de, bounds=u_bC, maxiter=1, popsize=1, polish=False, seed=42, init="latinhypercube")
    dt_cde = time.perf_counter() - t_cde

    # Exact 61x61 Fisher eigenspectrum via library fisher_eigenspectrum
    p0_fit = np.asarray(pred_C_jit(jnp.asarray(x_C_fit)), float)
    resid = p0_fit - n01_np(exp_y)
    s_obs = float(np.sqrt(np.sum(resid**2) / max(len(resid) - len(x_C_fit), 1)))
    J_57 = np.zeros((len(resid), 3 * N_FREE_ATOMS), float)
    for i in range(3 * N_FREE_ATOMS):
        h = 1e-3 * C_SCALES[i]; xp = x_C_fit.copy()
        if xp[i] + h <= C_BOUNDS[i][1]:
            xp[i] += h; J_57[:, i] = (np.asarray(pred_C_jit(jnp.asarray(xp)), float) - p0_fit) / (xp[i] - x_C_fit[i])
        else:
            xp[i] -= h; J_57[:, i] = (p0_fit - np.asarray(pred_C_jit(jnp.asarray(xp)), float)) / (x_C_fit[i] - xp[i])
    f57 = fisher_eigenspectrum(J_57, s_obs, r_hat=r_hat_s2, rank_tol=1e-3)
    free_solvers(solvers_opt)

    # Full-res R=8.5 A, lmax=9 evaluation + leak-free polar-band CV metrics!
    # S-4 at R=8.5 A, lmax=9 has n=11,100 (~2 GiB with cuSOLVER workspace on a 4 GiB card),
    # and Fe 2p->d uses initl=1 (unsupported by gmres_gpu). Evaluate the 3 forward checks with CPU LU!
    eval_solver = "lu"
    oct_ev, (bp_ev, bs_ev) = build_layer_clusters(R_EVAL, Z_MIN)
    tm0, rd0, k0, vc0 = compute_fe3o4_phases(bp_ev, bs_ev, V0_INIT, LMAX_EVAL)
    s0, _t0, sh0 = build_solvers(oct_ev, tm0, rd0, k0, LMAX_EVAL, thetas, phis_eval, V0_INIT, solver_override=eval_solver)
    pred_bulk = np.asarray(predict_A(jnp.asarray(A_INIT), s0, sh0, phis_eval_j, sample_eval, vc0, th_ev_rad_j, ph_ev_rad_j), float)
    free_solvers(s0)

    tmA, rdA, kA, vcA = compute_fe3o4_phases(bp_ev, bs_ev, float(x_A_fit[14]), LMAX_EVAL)
    sA, _tA, shA = build_solvers(oct_ev, tmA, rdA, kA, LMAX_EVAL, thetas, phis_eval, float(x_A_fit[14]), solver_override=eval_solver)
    pred_A = np.asarray(predict_A(jnp.asarray(x_A_fit), sA, shA, phis_eval_j, sample_eval, vcA, th_ev_rad_j, ph_ev_rad_j), float)
    free_solvers(sA)

    tmC, rdC, kC, vcC = compute_fe3o4_phases(bp_ev, bs_ev, float(x_C_fit[-4]), LMAX_EVAL)
    sC, _tC, shC = build_solvers(oct_ev, tmC, rdC, kC, LMAX_EVAL, thetas, phis_eval, float(x_C_fit[-4]), solver_override=eval_solver)
    pred_C = np.asarray(predict_C(jnp.asarray(x_C_fit), sC, shC, phis_eval_j, sample_eval, vcC, th_ev_rad_j, ph_ev_rad_j), float)
    free_solvers(sC)

    m_paper = metrics_01(ref_oct, exp_y)
    m_b_all, m_b_tr, m_b_va = metrics_01(pred_bulk, exp_y), metrics_01(pred_bulk[train_mask], exp_y[train_mask]), metrics_01(pred_bulk[val_mask], exp_y[val_mask])
    m_A_all, m_A_tr, m_A_va = metrics_01(pred_A, exp_y), metrics_01(pred_A[train_mask], exp_y[train_mask]), metrics_01(pred_A[val_mask], exp_y[val_mask])
    m_C_all, m_C_tr, m_C_va = metrics_01(pred_C, exp_y), metrics_01(pred_C[train_mask], exp_y[train_mask]), metrics_01(pred_C[val_mask], exp_y[val_mask])

    print(f"\n=== FINAL v0.4.2 Fe3O4(001) SUMMARY (wall={time.perf_counter()-t_all:.1f}s) ===", flush=True)
    print(f"  Paper EDAC Oct     : all={m_paper['R_quad_01']:.4f} ({m_paper['r']:+.4f})")
    print(f"  Bulk Init (P=0)    : all={m_b_all['R_quad_01']:.4f} | tr={m_b_tr['R_quad_01']:.4f} | val={m_b_va['R_quad_01']:.4f} ({m_b_all['r']:+.4f})")
    print(f"  Part A (P=20, SR)  : all={m_A_all['R_quad_01']:.4f} | tr={m_A_tr['R_quad_01']:.4f} | val={m_A_va['R_quad_01']:.4f} ({m_A_all['r']:+.4f}) | V0={x_A_fit[14]:.2f}, U={x_A_fit[15]:.4f}, fwhm={x_A_fit[17]:.2f}, bh={bh_A}")
    print(f"  Part C (P=61, SR)  : all={m_C_all['R_quad_01']:.4f} | tr={m_C_tr['R_quad_01']:.4f} | val={m_C_va['R_quad_01']:.4f} ({m_C_all['r']:+.4f}) | V0={x_C_fit[-4]:.2f}, U={x_C_fit[-3]:.4f}, fwhm={x_C_fit[-2]:.2f}, n_bh={len(bh_C)}")
    print(f"  57D Fisher rank={f57['eff_rank']}/57 | stiff={f57['sigma_stiff']:.4f} A, soft={f57['sigma_soft']:.3f} A", flush=True)

    out_json = {
        "version": "0.4.2",
        "system": "Ni-doped Fe3O4(001) High-P (dead-free P=20/61, Snell AD, spherical FWHM, polar-band CV, outer T refresh)",
        "wall_s": round(time.perf_counter() - t_all, 2),
        "eval_baselines": {"paper_oct_vs_exp": m_paper, "jax_bulk_init_vs_exp": m_b_all, "cv_bulk_train": m_b_tr, "cv_bulk_val": m_b_va},
        "part_A_P20": {
            "P": 20, "outer_refreshed": outer_A, "bounds_hit": bh_A, "max_ad_fd_rel_err": max_rel_A, "ad_vs_fd": ad_fd_A,
            "n_evals": len(hist_A), "wall_s": round(dt_A, 2),
            "params_fit": dict(zip(A_NAMES, [float(v) for v in x_A_fit])),
            "eval_R85_vs_exp": m_A_all, "cv_train": m_A_tr, "cv_val": m_A_va, "history": hist_A,
        },
        "part_C_P61": {
            "P": 61, "outer_refreshed": outer_C, "bounds_hit": bh_C, "n_bounds_hit": len(bh_C), "max_ad_fd_rel_err": max_rel_C, "ad_vs_fd": ad_fd_C,
            "non_struct_fit": {"V0_eV": float(x_C_fit[-4]), "U_iso_A2": float(x_C_fit[-3]), "fwhm_deg": float(x_C_fit[-2]), "dz_S0_A": float(x_C_fit[-1])},
            "dx_57_fit": [float(v) for v in x_C_fit[: 3 * N_FREE_ATOMS]],
            "eval_R85_vs_exp": m_C_all, "cv_train": m_C_tr, "cv_val": m_C_va,
            "race": {
                "L-BFGS-B (AD)": {"evals": len(hist_C_ad), "wall_s": round(dt_cad, 2), "best_R_01": float(min(d["R_quad_01"] for d in hist_C_ad))},
                "L-BFGS-B (FD)": {"evals": len(hist_C_fd), "wall_s": round(dt_cfd, 2), "best_R_01": float(min(d["R_quad_01"] for d in hist_C_fd))},
                "Nelder-Mead": {"evals": len(hist_C_nm), "wall_s": round(dt_cnm, 2), "best_R_01": float(min(d["R_quad_01"] for d in hist_C_nm))},
                "Diff. Evol.": {"evals": len(hist_C_de), "wall_s": round(dt_cde, 2), "best_R_01": float(min(d["R_quad_01"] for d in hist_C_de))},
            },
            "fisher_57d": {
                "eff_rank_1e3": int(f57["eff_rank"]), "eigvals": [float(v) for v in f57["eigvals"]],
                "rad_frac": [float(v) for v in f57["radial_fraction"]],
                "stiff_sigma_A": float(f57["sigma_stiff"]), "soft_sigma_A": float(f57["sigma_soft"]),
            },
            "history_ad": hist_C_ad, "history_fd": hist_C_fd, "history_nm": hist_C_nm, "history_de": hist_C_de,
        },
    }
    (OUT_DIR / "e_highp_fe3o4_tomography.json").write_text(json.dumps(out_json, indent=2))

    # Publication-grade plot
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.2, "axes.spines.top": False, "axes.spines.right": False, "mathtext.fontset": "dejavusans"})
    X, Y = exp[:, 1], exp[:, 0]
    tri = mtri.Triangulation(X, Y); r_outer = 2.0 * np.tan(np.radians(40.0))
    tri.set_mask(np.hypot(X[tri.triangles].mean(1), Y[tri.triangles].mean(1)) > r_outer + 0.01)

    fig = plt.figure(figsize=(16.2, 8.6), constrained_layout=True)
    gs = fig.add_gridspec(2, 4, height_ratios=[1.08, 0.96])
    top_panels = [
        (0, "Exp. Fig. 3c (Ni LMM AED)\n840 eV | Zenodo 8278025", n01_np(exp_y)),
        (1, f"JAXspec SR Bulk Init ($R=8.5$ Å)\nval={m_b_va['R_quad_01']:.3f} | $r={m_b_all['r']:+.3f}$", n01_np(pred_bulk)),
        (2, f"Part A: P=20 Rumpling + FWHM\ntrain={m_A_tr['R_quad_01']:.3f} | val={m_A_va['R_quad_01']:.3f} ($r={m_A_all['r']:+.3f}$)", n01_np(pred_A)),
        (3, f"Part C: P=61 3D Tomo + FWHM\ntrain={m_C_tr['R_quad_01']:.3f} | val={m_C_va['R_quad_01']:.3f} ($r={m_C_all['r']:+.3f}$)", n01_np(pred_C)),
    ]
    for col, title, vals in top_panels:
        ax = fig.add_subplot(gs[0, col])
        tc = ax.tripcolor(tri, vals, shading="gouraud", cmap="RdBu_r", vmin=0.0, vmax=1.0, rasterized=True)
        for th_r in [20, 40, 60, 80]:
            ax.add_patch(plt.Circle((0, 0), 2.0 * np.tan(np.radians(th_r / 2.0)), fill=False, color="#222222", lw=0.48, ls="--", alpha=0.45))
        ax.add_patch(plt.Circle((0, 0), r_outer, fill=False, color="#222222", lw=0.95))
        ax.set_aspect("equal"); ax.set_xlim(-1.76, 1.76); ax.set_ylim(-1.76, 1.76); ax.axis("off")
        ax.set_title(title, fontsize=9.4, fontweight="bold", pad=7)
    fig.colorbar(tc, ax=fig.axes[:4], shrink=0.80, pad=0.014).set_label("Normalized Signal [0, 1]")

    rmin = lambda h: np.minimum.accumulate(np.array([d["R_quad_01"] for d in h], float))
    ax_r = fig.add_subplot(gs[1, 0])
    ax_r.plot(np.arange(len(hist_C_ad)), rmin(hist_C_ad), "o-", color="#1b9e77", lw=2.0, ms=3.5, label=f"AD: {len(hist_C_ad)} ev → {rmin(hist_C_ad)[-1]:.4f}")
    ax_r.plot(np.arange(len(hist_C_fd)), rmin(hist_C_fd), "--", color="#d95f02", lw=1.8, label=f"FD: {len(hist_C_fd)} ev → {rmin(hist_C_fd)[-1]:.4f}")
    ax_r.plot(np.arange(len(hist_C_nm)), rmin(hist_C_nm), "-.", color="#7570b3", lw=1.7, label=f"NM: {len(hist_C_nm)} ev → {rmin(hist_C_nm)[-1]:.4f}")
    ax_r.plot(np.arange(len(hist_C_de)), rmin(hist_C_de), ":", color="#e7298a", lw=1.9, label=f"DE: {len(hist_C_de)} ev → {rmin(hist_C_de)[-1]:.4f}")
    ax_r.set_xlabel("Function / vg Evaluations"); ax_r.set_ylabel(r"Best Train $R_{\mathrm{quad},01}$")
    ax_r.set_title("P=61 Real-Data Optimizer Race", fontweight="bold", pad=6); ax_r.grid(alpha=0.28, ls="--"); ax_r.legend(fontsize=7.6, loc="center right")

    ax_f = fig.add_subplot(gs[1, 1])
    ev57, rf57 = f57["eigvals"], f57["radial_fraction"]
    sc = ax_f.scatter(np.arange(1, len(ev57) + 1), np.log10(ev57), c=rf57, cmap="viridis", s=28, vmin=0.0, vmax=1.0, edgecolors="k", linewidths=0.35)
    ax_f.axhline(np.log10(1e-3 * ev57[0]), color="crimson", ls="--", lw=1.1, label=f"Eff. rank = {f57['eff_rank']}/57")
    ax_f.set_xlabel(r"Fisher Eigenmode Index $k$ (57D coords)"); ax_f.set_ylabel(r"$\log_{10}(\lambda_k)$ [Å$^{-2}$]")
    ax_f.set_title("57D Fisher Eigenspectrum (S-2 19NN)", fontweight="bold", pad=6); ax_f.grid(alpha=0.28, ls="--"); ax_f.legend(fontsize=7.9)
    fig.colorbar(sc, ax=ax_f, shrink=0.84, pad=0.02).set_label(r"Radial fraction $|\mathbf{v}_k \cdot \hat{\mathbf{r}}|^2$", fontsize=8.1)

    ax_b = fig.add_subplot(gs[1, 2])
    short_lbls = ["Fe S-0", "O S-0", "Fe S-1", "Fe S-2", "O S-2", "Fe S-3", "Fe S-4", "O S-4"]
    ax_b.barh(np.arange(8), x_A_fit[:8], color=["#c76d2b" if "Fe" in l else "#d93025" for l in short_lbls], edgecolor="k", lw=0.55)
    ax_b.axvline(0.0, color="#222222", lw=0.85); ax_b.set_yticks(np.arange(8)); ax_b.set_yticklabels(short_lbls, fontsize=8.2)
    ax_b.invert_yaxis(); ax_b.set_xlabel(r"$\Delta z$ Relaxation [Å]"); ax_b.set_title("Part A: 5-Layer Oxide Rumpling", fontweight="bold", pad=6); ax_b.grid(axis="x", alpha=0.28, ls="--")

    ax_s = fig.add_subplot(gs[1, 3])
    pos2, syms2 = oct_opt[1]["pos"].copy(), oct_opt[1]["syms"]
    dx57 = x_C_fit[: 3 * N_FREE_ATOMS].reshape(N_FREE_ATOMS, 3)
    for ia in np.where(np.abs(pos2[:, 1]) < 3.1)[0]:
        sym = syms2[ia]
        ax_s.scatter(pos2[ia, 0], pos2[ia, 2], s=165 if ia == 0 else (95 if sym == "Fe" else 58),
                     c="#e03be0" if ia == 0 else ("#c76d2b" if sym == "Fe" else "#d93025"), edgecolors="k", lw=0.45, zorder=3 if ia == 0 else 2)
        if 1 <= ia <= N_FREE_ATOMS:
            d = dx57[ia - 1]
            ax_s.annotate("", xy=(pos2[ia, 0] + 2.0 * d[0], pos2[ia, 2] + 2.0 * d[2]), xytext=(pos2[ia, 0], pos2[ia, 2]),
                          arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.32", color="#1f4e79", lw=1.25), zorder=4)
    handles = [Line2D([0], [0], marker="o", color="w", markerfacecolor=c, markeredgecolor="k", ms=s, label=l)
               for c, s, l in [("#e03be0", 7, "Ni em."), ("#c76d2b", 6.5, "Fe"), ("#d93025", 5.5, "O")]]
    ax_s.legend(handles=handles, ncol=3, fontsize=7.2, loc="lower center", framealpha=0.92)
    ax_s.set_xlim(-6.4, 6.4); ax_s.set_ylim(-1.15, 3.10); ax_s.set_xlabel(r"$x$ [Å]"); ax_s.set_ylabel(r"$z$ [Å] (S-2 = 0)")
    ax_s.set_title("Part C: 3D Relaxed Cluster (arrows ×2)", fontweight="bold", pad=6); ax_s.grid(alpha=0.22, ls="--")

    fig.suptitle(
        rf"Benchmarks A + C (v0.4.2 SR + Snell AD + Spherical FWHM) — $\mathrm{{Fe_3O_4(001)}}$ (val $R$: {m_b_va['R_quad_01']:.3f} $\rightarrow$ {m_A_va['R_quad_01']:.3f} / {m_C_va['R_quad_01']:.3f})",
        fontsize=11.6, fontweight="bold",
    )
    fig.savefig(OUT_DIR / "e_highp_fe3o4_tomography.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved updated Fe3O4 JSON & PNG.", flush=True)


if __name__ == "__main__":
    main()
