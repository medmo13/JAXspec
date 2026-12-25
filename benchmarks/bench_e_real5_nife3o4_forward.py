#!/usr/bin/env python3
"""System 5 — Ni-doped Fe3O4(001) Ni LMM AED (840 eV) PAPER-MATCHED FORWARD-ONLY CHECK (Rule 6 + Rule 8).

Paper: M. Taskin et al., Phys. Rev. B 108, 155403 (2023),
       DOI 10.1103/PhysRevB.108.155403; Zenodo 8278025 (CC BY 4.0).
Exact paper recipe (Sec. II, Sec. III & Fig. 3 caption of taskin2023.pdf):
  - Fig. 3(c) is Ni LMM Auger Electron Diffraction (AED) at E_kin = 840 eV
    (NOT Ni 2p3/2 at 398.8 eV!), Gaussian polar background subtracted, 4-fold averaged.
  - Fig. 3(d)/(e) EDAC simulations: bulk-truncated (1x1) Fe3O4(001) (Fd-3m, a=8.396 A),
    Fe 2p3/2 emitter (li=1) at E_kin = 840 eV, linear combination of 3 subsurface layers:
      * Oct (16d): S-0 + S-2 + S-4 (depths 0.000, 2.099, 4.198 A)
      * Tet (8a):  S-1 + S-3 + S-5 (depths 1.049, 3.148, 5.247 A)
  - Critical EDAC fix: ALWAYS pass `cluster Rmax l(A) 50.0` so `edac.cpp:11745`
    (`r + zs - z1 <= Rmax`) keeps 100% of atoms! (Prior run deleted 79-94%!)
  - Projection: stereographic r = 2 * tan(theta / 2) (exact to 8e-6 vs Fig3c/d/e).
  - Rendering: continuous Triangulation tripcolor (Gouraud) stereograms (zero dotted scatter).
  - ZERO optimization / fitting.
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
import matplotlib.tri as mtri
import numpy as np
from ase.spacegroup import crystal
from scipy.interpolate import CubicSpline, RegularGridInterpolator
from scipy.optimize import curve_fit
from scipy.spatial import cKDTree

import jax

from jaxspec import PEDSetup, UnifiedPED
from jaxspec.physics.atoms import solve_atom
from jaxspec.physics.phases import phase_shifts, radial_dipole_integrals, tl_from_delta
from jaxspec.physics.potential import BOHR, atomic_functions, build_cluster, interstitial_energy
from jaxspec.physics.xc import SigmaTable

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "benchmarks" / "data" / "nife3o4" / "extracted"
OUT_DIR = ROOT / "benchmarks" / "results"
EDAC_DIR = ROOT / ".cache" / "ref_codes" / "nife3o4_840"
EDAC_BIN = ROOT / ".cache" / "ref_codes" / "edac" / "edac"
OUT_DIR.mkdir(parents=True, exist_ok=True)
EDAC_DIR.mkdir(parents=True, exist_ok=True)

RY = 13.605693122994
A_FE3O4 = 8.396
U_O = 0.255
E_KIN = 840.0      # Exact Taskin 2023 Sec. III: Ni LMM Auger kinetic energy = 840 eV
V0 = 12.0          # Fe3O4 inner potential (eV)
E_INT = E_KIN + V0
IMFP = 14.5        # Inelastic MFP in Fe3O4 at 840 eV (TPP-2M / Seah-Dench ~14-15 A)
U_ISO = 0.0050     # Room temperature MSD (A^2)
R_CLU = 8.5        # 39-117 atoms/layer (S-0..S-5)
Z_MIN = -0.5       # Forward-scattering cone at 840 eV
LMAX = 9           # nlmax=10 (100 ch/atom -> n_max=11,700, fits gpu_lu cleanly)
THLUM_DEG = -55.0  # Unpolarized lab Mg/Si Ka source
TH_MIN = 2.0
TH_MAX = 80.0
TH_STEP = 2.0
PH_STEP = 3.0      # Full [0..360] (step 3 deg -> 120 pts; 0..90/180 for C2v/Cs -> exact C4v domain avg)
BETA_DEG = 55.0    # Fixed photon-analyzer angle (EDAC `movable cluster`, edac.cpp:10793)

CFG = {
    "Fe": (26, "[Ar] 3d6 4s2"),
    "O":  (8,  "[He] 2s2 2p4"),
}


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
    """Build exact bulk-truncated (1x1) Fe3O4(001) emitters S-0..S-5 (+ bulk sphere)."""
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
        # Cut strictly at bulk-truncated S-0 surface (z_rel <= depth + 0.15)
        idx = np.where((rr <= radius + 1e-6) & (rel[:, 2] <= depth + 0.15) & (rel[:, 2] >= z_min - 1e-6))[0]
        idx_s = [i0] + sorted([int(j) for j in idx if j != i0], key=lambda j: rr[j])
        pos = rel[idx_s]
        syms = [s_all[j] for j in idx_s]
        assert syms[0] == "Fe" and np.linalg.norm(pos[0]) < 1e-9
        layers[role].append({
            "name": f"S-{n_lay}",
            "role": role,
            "depth": depth,
            "z_top_rel": max(depth + 0.15, float(pos[:, 2].max()) + 0.05),
            "pos": pos,
            "syms": syms,
            "nat": len(syms),
        })
        if n_lay == 2:
            idx_b = np.where(rr <= 5.5 + 1e-6)[0]
            idx_bs = [i0] + sorted([int(j) for j in idx_b if j != i0], key=lambda j: rr[j])
            bulk_ref = (rel[idx_bs], [s_all[j] for j in idx_bs])
    return layers, bulk_ref


def make_movable_dirs_pols(thetas, phis, beta_deg=BETA_DEG, v0=V0, e_kin=E_KIN):
    """Exact EDAC `movable cluster` geometry (edac.cpp:2386-2392, 10793, 13252).

    Photon beam moves at fixed angle `beta_deg` from analyzer (e_th = th_out - beta),
    LPx = [cos(e_th) cos(phi), +cos(e_th) sin(phi), -sin(e_th)],
    LPy = [sin(phi), -cos(phi), 0],
    plus surface-refraction transmission Jacobian cos(th_out)/cos(th_int)/(1 + V0/E_kin).
    """
    ratio = np.sqrt(e_kin / (e_kin + v0)) if v0 > 0 else 1.0
    th_g, ph_g = np.meshgrid(thetas, phis, indexing="ij")
    th_out = np.radians(th_g.ravel())
    th_int = np.arcsin(np.clip(np.sin(th_out) * ratio, -1.0, 1.0))
    ph_rad = np.radians(ph_g.ravel())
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
    e2 = np.column_stack([np.sin(ph_rad), -np.cos(ph_rad), np.zeros_like(ph_rad)])
    trans = (np.cos(th_out) / np.cos(th_int)) / (1.0 + v0 / e_kin) if v0 > 0 else np.ones_like(th_out)
    return dirs, np.stack([e1, e2], axis=1), trans.reshape(th_g.shape), th_g.shape


def symmetrize_c4v_from_full(I_full: np.ndarray) -> np.ndarray:
    """Exact 4-fold + mirror domain average over full [0..360) azimuths.

    Required because subsurface Fe3O4(001) emitters S-1..S-5 are C2v/Cs (NOT C4v!):
    each has a 90-deg rotation error of ~2.10 A (and S-4 breaks x-mirror by 1.82 A).
    """
    n_ph = I_full.shape[1]
    assert n_ph % 4 == 0, f"n_ph={n_ph} must be divisible by 4"
    Im = I_full[:, np.r_[0, np.arange(n_ph - 1, 0, -1)]]
    def c4(A):
        return sum(np.roll(A, k * (n_ph // 4), axis=1) for k in range(4)) / 4.0
    return 0.5 * (c4(I_full) + c4(Im))


def subtract_smooth_polar_bg(I_full, thetas):
    """Subtract smooth linear polar background I_bg(theta) (preserves [001] FFP at theta=0!)."""
    th_mean = I_full.mean(axis=1)
    slope, intercept = np.polyfit(thetas, th_mean, 1)
    bg = (slope * thetas + intercept)[:, None]
    return I_full - bg


def compute_fe3o4_phases(bulk_pos, bulk_syms, e_ev=E_INT, lmax=LMAX):
    i_fe = 0
    i_o = next(i for i, s in enumerate(bulk_syms) if s == "O")
    ord_b = [i_fe, i_o] + [i for i in range(len(bulk_syms)) if i not in (i_fe, i_o)]
    pos_b = bulk_pos[ord_b]
    syms_b = [bulk_syms[i] for i in ord_b]
    fn_cache = {k: atomic_functions(*CFG[k]) for k in ("Fe", "O")}
    cl = build_cluster(pos_b / BOHR, np.array([CFG[s][0] for s in syms_b], float),
                       [fn_cache[s] for s in syms_b], n_mc=100_000, seed=0)
    E_ry = e_ev / RY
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
        {"vcon_eV": float(vcon * RY), "k_mt_Ainv": float(kb / BOHR),
         "R_mt_A": {"Fe": float(cl.r_mt[0] * BOHR), "O": float(cl.r_mt[1] * BOHR)},
         "Fe_2p_R_exact": {"s": float(r_s), "d": float(r_d)},
         "Fe_sin_d0": float(np.sin(d_fe[0])), "Fe_sin_d2": float(np.sin(d_fe[2]))},
    )


def run_jaxspec_layers(role: str, lay_list: list, t_map, rad_t, k_mt, thetas, phis_full):
    dirs_f, pols_f, trans_f, shape_f = make_movable_dirs_pols(thetas, phis_full)
    gamma = 1.0 / (2.0 * IMFP)
    I_sum = np.zeros((len(thetas), len(phis_full)), dtype=np.float64)
    meta = []
    for clu in lay_list:
        t0 = time.perf_counter()
        nat = clu["nat"]
        n = nat * (LMAX + 1) ** 2
        u_arr = np.full(nat, U_ISO, float)
        u_arr[0] = 0.0
        s = PEDSetup(
            pos=clu["pos"], lmax=np.full(nat, LMAX, int),
            t=[t_map[sym] for sym in clu["syms"]], k=k_mt + 1j * gamma,
            li=1, rad=rad_t, dirs=dirs_f, pols=pols_f, gamma=gamma,
            z_top=clu["z_top_rel"], U=u_arr, initl=1, rad_convention="exact",
        )
        gc.collect()
        jax.clear_caches()
        solver_name = "gpu_lu" if n <= 15500 else "gmres_gpu"
        m = UnifiedPED(s, solver=solver_name, damping="complex", n_refine=2, tol=1e-9)
        I_raw = np.asarray(m.forward(), float).reshape(shape_f) * trans_f
        del m
        gc.collect()
        I_l = symmetrize_c4v_from_full(I_raw)
        I_sum += I_l
        dt = time.perf_counter() - t0
        meta.append({"layer": clu["name"], "nat": nat, "n": n, "depth_A": round(clu["depth"], 3),
                     "wall_s": round(dt, 2), "mean_I": float(I_l.mean())})
        print(f"  [JAX  {role} {clu['name']}] nat={nat:3d} n={n:5d} depth={clu['depth']:.2f} A wall={dt:5.1f}s mean={I_l.mean():.3e}", flush=True)
    return I_sum, meta


def run_edac_layers(role: str, lay_list: list, thetas, phis_full):
    I_sum = np.zeros((len(thetas), len(phis_full)), dtype=np.float64)
    meta = []
    RMAX_SAFE = 60.0
    ed_dir = ROOT / ".cache" / "ref_codes" / "nife3o4_full360"
    ed_dir.mkdir(parents=True, exist_ok=True)
    for clu in lay_list:
        t0 = time.perf_counter()
        zs = clu["z_top_rel"]
        kept = sum(1 for p in clu["pos"] if np.linalg.norm(p) + zs - p[2] <= RMAX_SAFE)
        assert kept == clu["nat"], f"EDAC Rmax={RMAX_SAFE} would delete {clu['nat']-kept} atoms!"
        def run_pol(pol):
            ms_p = ed_dir / f"v2_{role}_{clu['name']}_{pol}.ms"
            out_p = ed_dir / f"v2_{role}_{clu['name']}_{pol}.out"
            lines = ["cluster surface on", f"cluster surface l(A) {zs:.6f}"]
            for sym, p in zip(clu["syms"], clu["pos"]):
                lines.append(f"add cluster atom {sym} l(A) {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}")
            lines += [
                f"cluster Rmax l(A) {RMAX_SAFE:.1f}",
                f"cluster natoms {clu['nat']}",
                "emitters 1 l(A)",
                "  0.0 0.0 0.0 0",
                "initial state 2p",
                f"polarization {pol}",
                "movable cluster",
                f"beta {BETA_DEG:.1f}",
                f"emission energy E(eV) {E_KIN:.2f} {E_KIN:.2f} 1",
                f"emission angle theta {thetas[0]:.2f} {thetas[-1]:.2f} {len(thetas)}",
                f"emission angle phi {phis_full[0]:.2f} {phis_full[-1]:.2f} {len(phis_full)}",
                f"V0 E(eV) {V0:.2f}",
                "imfp inline", "1", "l(A)", f"{IMFP:.3f}",
                f"lmax {LMAX}",
                "iteration recursion", "orders 1 25", "muffin-tin",
                "Debye-temperature Fe 470.0", "Debye-temperature O 700.0",
                "temperature-T 300.0",
                "emission angle window 0",
                f"scan pd {out_p.name}", "end",
            ]
            ms_p.write_text("\n".join(lines) + "\n")
            res = subprocess.run([str(EDAC_BIN), "-t", ms_p.name], cwd=ed_dir, capture_output=True, text=True, timeout=300)
            if res.returncode != 0 or not out_p.exists():
                raise RuntimeError(f"EDAC {role} {clu['name']} {pol} failed: {res.stderr[-300:]}")
            vals = []
            for ln in out_p.read_text().splitlines():
                sp = ln.split()
                if len(sp) == 3 and sp[0] != "theta":
                    try:
                        vals.append(float(sp[2]))
                    except ValueError:
                        continue
            assert len(vals) == len(thetas) * len(phis_full), f"EDAC len {len(vals)}"
            return np.array(vals, float).reshape(len(thetas), len(phis_full))
        with ThreadPoolExecutor(max_workers=2) as ex:
            lp_x, lp_y = list(ex.map(run_pol, ["LPx", "LPy"]))
        I_l = symmetrize_c4v_from_full(0.5 * (lp_x + lp_y))
        I_sum += I_l
        dt = time.perf_counter() - t0
        meta.append({"layer": clu["name"], "nat": clu["nat"], "kept": kept, "Rmax": RMAX_SAFE,
                     "wall_s": round(dt, 2), "mean_I": float(I_l.mean())})
        print(f"  [EDAC {role} {clu['name']}] nat={clu['nat']:3d} kept={kept}/{clu['nat']} (100%) wall={dt:5.1f}s mean={I_l.mean():.3e}", flush=True)
    return I_sum, meta


def sample_on_yx(I_2d, thetas, phis_full, yx_pts):
    ph_ext = np.concatenate([phis_full, [360.0]])
    I_ext = np.concatenate([I_2d, I_2d[:, :1]], axis=1)
    interp = RegularGridInterpolator((thetas, ph_ext), I_ext, bounds_error=False, fill_value=None)
    r = np.hypot(yx_pts[:, 1], yx_pts[:, 0])
    th = 2.0 * np.degrees(np.arctan(r / 2.0))
    ph = np.degrees(np.arctan2(yx_pts[:, 0], yx_pts[:, 1])) % 360.0
    return interp(np.column_stack([np.clip(th, thetas[0], thetas[-1]), ph]))


def metrics_01(pred, ref):
    p01 = (pred - pred.min()) / (pred.max() - pred.min() + 1e-30)
    q01 = (ref - ref.min()) / (ref.max() - ref.min() + 1e-30)
    rq = float(np.sum((p01 - q01) ** 2) / np.sum(p01 ** 2 + q01 ** 2))
    r = float(np.corrcoef(pred, ref)[0, 1])
    return {"R_quad_01": rq, "r": r}


def main():
    exp = load_fig3_yxzt(DATA_DIR / "Fig3c.txt")
    sim_oct = load_fig3_yxzt(DATA_DIR / "Fig3d.txt")
    sim_tet = load_fig3_yxzt(DATA_DIR / "Fig3e.txt")
    tree = cKDTree(sim_oct[:, :2])
    _, idx = tree.query(exp[:, :2])
    ref_oct = sim_oct[idx, 3]
    ref_tet = sim_tet[idx, 3]
    m_eo = metrics_01(ref_oct, exp[:, 3])
    m_et = metrics_01(ref_tet, exp[:, 3])
    print(f"=== Ni-doped Fe3O4(001) Ni LMM AED ({E_KIN} eV, S-0..S-5, R={R_CLU} A, lmax={LMAX}) ===", flush=True)
    print(f"  Paper Oct (Fig3d) vs Exp (Fig3c): R_01={m_eo['R_quad_01']:.4f}, r={m_eo['r']:+.4f}", flush=True)
    print(f"  Paper Tet (Fig3e) vs Exp (Fig3c): R_01={m_et['R_quad_01']:.4f}, r={m_et['r']:+.4f}", flush=True)

    layers, (bulk_pos, bulk_syms) = build_layer_clusters(R_CLU, Z_MIN)
    t_map, rad_t, k_mt, ph_info = compute_fe3o4_phases(bulk_pos, bulk_syms)
    print(f"  Phases: vcon={ph_info['vcon_eV']:.2f} eV, k={k_mt:.4f} A^-1, Fe sin(d0)={ph_info['Fe_sin_d0']:.3f}, sin(d2)={ph_info['Fe_sin_d2']:.3f}", flush=True)

    thetas = np.arange(TH_MIN, TH_MAX + 1e-9, TH_STEP)
    phis_full = np.arange(0.0, 360.0, PH_STEP)

    jo_I, jmo = run_jaxspec_layers("oct", layers["oct"], t_map, rad_t, k_mt, thetas, phis_full)
    jt_I, jmt = run_jaxspec_layers("tet", layers["tet"], t_map, rad_t, k_mt, thetas, phis_full)
    eo_I, emo = run_edac_layers("oct", layers["oct"], thetas, phis_full)
    et_I, emt = run_edac_layers("tet", layers["tet"], thetas, phis_full)

    # Smooth linear polar background subtraction (preserves [001] FFP peak at theta=0!)
    jo = sample_on_yx(subtract_smooth_polar_bg(jo_I, thetas), thetas, phis_full, exp[:, :2])
    jt = sample_on_yx(subtract_smooth_polar_bg(jt_I, thetas), thetas, phis_full, exp[:, :2])
    eo = sample_on_yx(subtract_smooth_polar_bg(eo_I, thetas), thetas, phis_full, exp[:, :2])
    et = sample_on_yx(subtract_smooth_polar_bg(et_I, thetas), thetas, phis_full, exp[:, :2])

    res = {
        "system": "Ni-doped Fe3O4(001) Ni LMM AED (Taskin et al., PRB 108, 155403, 2023)",
        "doi": "10.1103/PhysRevB.108.155403",
        "zenodo": "8278025",
        "params": {
            "a_A": A_FE3O4, "u_O": U_O, "E_kin_eV": E_KIN, "emitter": "Fe 2p3/2 (exact paper Sec. III)",
            "oct_layers": ["S-0", "S-2", "S-4"], "tet_layers": ["S-1", "S-3", "S-5"],
            "V0_eV": V0, "IMFP_A": IMFP, "U_iso_A2": U_ISO, "R_clu_A": R_CLU, "lmax": LMAX,
            "edac_Rmax_A": 60.0, "edac_kept_pct": 100.0, "azimuth": "full 360 deg C4v domain avg",
            "polarization": "exact EDAC movable cluster (e_th = th_out - 55 deg) + refraction Jacobian",
            "bg_sub": "smooth linear polar background (preserves [001] FFP at theta=0)",
        },
        "phases": ph_info,
        "jax_oct_meta": jmo, "jax_tet_meta": jmt,
        "edac_oct_meta": emo, "edac_tet_meta": emt,
        "paper_oct_vs_exp": m_eo, "paper_tet_vs_exp": m_et,
        "jax_oct_vs_exp": metrics_01(jo, exp[:, 3]),
        "jax_oct_vs_paper_oct": metrics_01(jo, ref_oct),
        "jax_tet_vs_exp": metrics_01(jt, exp[:, 3]),
        "jax_tet_vs_paper_tet": metrics_01(jt, ref_tet),
        "edac_oct_vs_exp": metrics_01(eo, exp[:, 3]),
        "edac_oct_vs_paper_oct": metrics_01(eo, ref_oct),
        "edac_tet_vs_exp": metrics_01(et, exp[:, 3]),
        "edac_tet_vs_paper_tet": metrics_01(et, ref_tet),
        "jax_vs_edac_oct": metrics_01(jo, eo),
        "jax_vs_edac_tet": metrics_01(jt, et),
    }
    print(f"  JAX  Oct vs Exp: R_01={res['jax_oct_vs_exp']['R_quad_01']:.4f}, r={res['jax_oct_vs_exp']['r']:+.4f} | vs Paper Oct: r={res['jax_oct_vs_paper_oct']['r']:+.4f}", flush=True)
    print(f"  EDAC Oct vs Exp: R_01={res['edac_oct_vs_exp']['R_quad_01']:.4f}, r={res['edac_oct_vs_exp']['r']:+.4f} | vs Paper Oct: r={res['edac_oct_vs_paper_oct']['r']:+.4f}", flush=True)
    print(f"  JAX-EDAC Oct:    R_01={res['jax_vs_edac_oct']['R_quad_01']:.4f}, r={res['jax_vs_edac_oct']['r']:+.4f}", flush=True)
    print(f"  JAX  Tet vs Exp: R_01={res['jax_tet_vs_exp']['R_quad_01']:.4f}, r={res['jax_tet_vs_exp']['r']:+.4f} | vs Paper Tet: r={res['jax_tet_vs_paper_tet']['r']:+.4f}", flush=True)
    print(f"  EDAC Tet vs Exp: R_01={res['edac_tet_vs_exp']['R_quad_01']:.4f}, r={res['edac_tet_vs_exp']['r']:+.4f} | vs Paper Tet: r={res['edac_tet_vs_paper_tet']['r']:+.4f}", flush=True)
    print(f"  JAX-EDAC Tet:    R_01={res['jax_vs_edac_tet']['R_quad_01']:.4f}, r={res['jax_vs_edac_tet']['r']:+.4f}", flush=True)

    json_p = OUT_DIR / "e_real5_nife3o4_forward.json"
    json_p.write_text(json.dumps(res, indent=2))

    # Continuous Triangulation pcolormesh stereograms (Rule 9 house style — NO dotted scatter!)
    def n01(v):
        return (v - v.min()) / (v.max() - v.min() + 1e-30)

    X, Y = exp[:, 1], exp[:, 0]
    tri = mtri.Triangulation(X, Y)
    # Mask exterior edge triangles
    r_max_edge = 2.0 * np.tan(np.radians(80.0 / 2.0))
    tri_r = np.hypot(X[tri.triangles].mean(axis=1), Y[tri.triangles].mean(axis=1))
    tri.set_mask(tri_r > r_max_edge + 0.01)

    fig, axes = plt.subplots(2, 4, figsize=(15.8, 9.4))
    fig.subplots_adjust(left=0.02, right=0.90, top=0.89, bottom=0.08, wspace=0.08, hspace=0.33)
    panels = [
        (0, 0, "Exp. Fig3c (Ni LMM AED)", n01(exp[:, 3]), "840 eV | C4v, θ=2°–80°\nGauss. polar bg sub."),
        (0, 1, "Paper EDAC Oct. (Fig3d)", n01(ref_oct), f"S-0, S-2, S-4 (840 eV)\nvs Exp: R={m_eo['R_quad_01']:.3f}, r={m_eo['r']:+.3f}"),
        (0, 2, "JAXspec HL Oct. (cont-MT)", n01(jo), f"vs Exp: R={res['jax_oct_vs_exp']['R_quad_01']:.3f}, r={res['jax_oct_vs_exp']['r']:+.3f}\nvs Paper: r={res['jax_oct_vs_paper_oct']['r']:+.3f}"),
        (0, 3, "Fresh EDAC Oct. (full 360°)", n01(eo), f"vs Exp: R={res['edac_oct_vs_exp']['R_quad_01']:.3f}, r={res['edac_oct_vs_exp']['r']:+.3f}\nvs Paper: r={res['edac_oct_vs_paper_oct']['r']:+.3f} | vs JAX: r={res['jax_vs_edac_oct']['r']:+.3f}"),
        (1, 0, "Exp. Fig3c (ref.)", n01(exp[:, 3]), "Oct. (16d) vs Tet. (8a)"),
        (1, 1, "Paper EDAC Tet. (Fig3e)", n01(ref_tet), f"S-1, S-3, S-5 (840 eV)\nvs Exp: R={m_et['R_quad_01']:.3f}, r={m_et['r']:+.3f}"),
        (1, 2, "JAXspec HL Tet. (cont-MT)", n01(jt), f"vs Exp: R={res['jax_tet_vs_exp']['R_quad_01']:.3f}, r={res['jax_tet_vs_exp']['r']:+.3f}\nvs Paper: r={res['jax_tet_vs_paper_tet']['r']:+.3f}"),
        (1, 3, "Fresh EDAC Tet. (full 360°)", n01(et), f"vs Exp: R={res['edac_tet_vs_exp']['R_quad_01']:.3f}, r={res['edac_tet_vs_exp']['r']:+.3f}\nvs Paper: r={res['edac_tet_vs_paper_tet']['r']:+.3f} | vs JAX: r={res['jax_vs_edac_tet']['r']:+.3f}"),
    ]
    for row, col, title, vals, badge in panels:
        ax = axes[row, col]
        tc = ax.tripcolor(tri, vals, shading="gouraud", cmap="RdBu_r", vmin=0.0, vmax=1.0)
        for th_r in [20, 40, 60, 80]:
            rr = 2.0 * np.tan(np.radians(th_r / 2.0))
            ax.add_patch(plt.Circle((0, 0), rr, fill=False, color="#222222", lw=0.5, ls="--", alpha=0.45))
        ax.set_aspect("equal")
        ax.set_xlim(-1.76, 1.76)
        ax.set_ylim(-1.76, 1.76)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title, fontsize=9.8, fontweight="bold", pad=6)
        ax.text(0.5, -0.05, badge, transform=ax.transAxes, ha="center", va="top",
                fontsize=7.6, bbox=dict(boxstyle="round,pad=0.22", fc="#f4f4f6", ec="#bbbbcc", lw=0.7))
    cax = fig.add_axes([0.92, 0.22, 0.015, 0.56])
    fig.colorbar(tc, cax=cax, label="Normalized Signal [0, 1]")
    fig.suptitle(
        "Ni-doped Fe₃O₄(001) — Ni LMM AED (840 eV, Full-360° C4v Domain Avg, Fixed Movable-Cluster Pols, R=8.5 Å, lmax=9)",
        fontsize=11.4, fontweight="bold", y=0.96
    )
    fig_p = OUT_DIR / "e_real5_nife3o4_forward.png"
    fig.savefig(fig_p, dpi=180)
    plt.close(fig)
    print(f"Saved: {json_p}\nSaved: {fig_p}", flush=True)


if __name__ == "__main__":
    main()
