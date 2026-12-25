#!/usr/bin/env python3
"""Phase 1 Task 1.2 — E-REAL-1: Sb/Ag(111) (Sb 4d, 47 eV, Cruguel et al., PRB 55, R16061, 1997)
Continuous Exact-AD Refinement on Conv_EYE Fig. 6a Recipe (honest [0, 1] R_quad_01 loss).

Geometry & physics:
  - Site (c) surface substitutional Sb in Ag(111), 13.0 A hemisphere (nat = 314)
  - lmax = 5 (n = 11,304, gpu_lu) for AD optimization + lmax = 6 (n = 15,386) verification at convergence
  - KE = 47.0 eV, theta_ext = 40.0 deg, theta_light = +45.0 deg, LPx, IMFP = 4.739 A
  - Standalone HL (xalpha = 0.0, seed = 0, E_t = 47.0 eV), rad_convention = "exact"
  - Honest [0, 1] min-max R_quad_01 loss (ZERO negative-slope affine fits!)

Runs BOTH:
  - 3-param AD fit: (dz_Sb, V0, U) from (dz=+0.15 A, V0=16.0 eV, U=0.004 A^2)
  - 2-param rigid AD fit: (dz_Sb, V0) at U=0 (exact Conv_EYE Fig. 6a convention)
with exact Snell-law outer re-centering theta_int(V0) = arcsin(sin(40)*sqrt(47/(47+V0))).

Saves:
  benchmarks/results/e_real1_sbag_ad.json
  benchmarks/results/e_real1_sbag_ad.csv
  benchmarks/results/e_real1_sbag_ad.png
  benchmarks/results/e_real1_sbag_structure.png
"""
from __future__ import annotations

import csv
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
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from ase import Atoms  # noqa: E402
from ase.visualize.plot import plot_atoms  # noqa: E402
from scipy.interpolate import CubicSpline  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

from jaxspec import PEDSetup, UnifiedPED  # noqa: E402
from jaxspec.observables.geometry import theta_scan_eps_sets  # noqa: E402
from jaxspec.physics.atoms import solve_atom  # noqa: E402
from jaxspec.physics.phases import phase_shifts, radial_dipole_integrals, tl_from_delta  # noqa: E402
from jaxspec.physics.potential import BOHR, atomic_functions, build_cluster, interstitial_energy  # noqa: E402
from jaxspec.physics.xc import SigmaTable  # noqa: E402
from jaxspec.viz.plots import apply_publication_style  # noqa: E402

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parents[1]
CE_EXP = Path(os.environ.get("JAXSPEC_SBAG_CSV", str(Path(__file__).resolve().parent / "data/sbag111_sb4d_azimuthal_cruguel1997.txt")))
CACHE = ROOT / ".cache" / "ref_codes" / "sbag111_conv_eye"
OUT = ROOT / "benchmarks" / "results"

RY = 13.605693122994
E_PER_INV_A2 = 3.80998212
KE_EV = 47.0
V0_REF = 20.0
TH_EXT = 40.0
THLUM_DEG = 45.0
IMFP = 4.739
GAMMA = 1.0 / (2.0 * IMFP)
CFG = {
    "Ag": (47, "1s2 2s2 2p6 3s2 3p6 3d10 4s2 4p6 4d10 5s1"),
    "Sb": (51, "1s2 2s2 2p6 3s2 3p6 3d10 4s2 4p6 4d10 5s2 5p3"),
}

# Start & physical bounds
DZ0, V0_0, U0 = 0.15, 16.0, 0.004
BOUNDS_3 = [(-0.4, 0.4), (8.0, 28.0), (0.0, 0.025)]
BOUNDS_2 = [(-0.4, 0.4), (8.0, 28.0)]


def snell_th_int(v0_ev: float) -> float:
    return float(np.degrees(np.arcsin(np.sin(np.radians(TH_EXT)) * np.sqrt(KE_EV / (KE_EV + v0_ev)))))


def norm01_np(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, float)
    return (a - a.min()) / max(a.max() - a.min(), 1e-30)


def norm01_jax(a):
    lo = jnp.min(a)
    hi = jnp.max(a)
    return (a - lo) / jnp.maximum(hi - lo, 1e-30)


def fold_c3v_np(cs_half: np.ndarray) -> np.ndarray:
    cs_half = np.asarray(cs_half, float)
    left = 0.5 * (cs_half + cs_half[::-1])
    out = np.empty(81, float)
    out[:41] = left
    out[40:] = left
    return out


def fold_c3v_jax(cs_half):
    left = 0.5 * (cs_half + cs_half[::-1])
    return jnp.concatenate([left, left[1:]], axis=0)


def metrics01(ref_raw: np.ndarray, sim_raw: np.ndarray) -> dict:
    s, e = norm01_np(sim_raw), norm01_np(ref_raw)
    rq = float(np.sum((s - e) ** 2) / max(np.sum(s**2 + e**2), 1e-30))
    rr = float(np.corrcoef(s, e)[0, 1]) if np.std(s) > 1e-12 and np.std(e) > 1e-12 else 0.0
    return dict(R_quad_01=rq, r=rr)


def load_site_c():
    d = np.load(CACHE / "site_c.npz")
    syms = [str(s) for s in d["syms"]]
    pos = np.asarray(d["pos"], float)
    ai = int(d["ai"])
    z_top = float(d["z_top"])
    if ai != 0:
        order = [ai] + [i for i in range(len(syms)) if i != ai]
        syms = [syms[i] for i in order]
        pos = pos[order]
    return syms, pos, z_top


def make_dirs_pols(phi_deg: np.ndarray, th_int_deg: float):
    th_i = np.radians(th_int_deg)
    ph = np.radians(phi_deg)
    dirs = np.stack([np.sin(th_i) * np.cos(ph), np.sin(th_i) * np.sin(ph), np.cos(th_i) * np.ones_like(ph)], -1)
    pols = np.array(
        [theta_scan_eps_sets([TH_EXT], phi_deg=float(p), th_light_deg=THLUM_DEG)[1][0] for p in phi_deg], float
    )[:, :1, :]
    return dirs, pols


def build_jax_phases(syms_c, pos_c, lmax: int):
    sb_atom = solve_atom(*CFG["Sb"])
    fmap = {el: atomic_functions(z, c) for el, (z, c) in CFG.items()}
    kc6 = np.where(np.linalg.norm(pos_c, axis=1) <= 6.0)[0]
    oc6 = [0] + [int(i) for i in kc6 if i != 0]
    cl = build_cluster(
        pos_c[oc6] / BOHR,
        np.array([CFG[syms_c[i]][0] for i in oc6], float),
        [fmap[syms_c[i]] for i in oc6],
        n_mc=120_000,
        seed=0,
    )
    E_ry = KE_EV / RY
    ef, vcon = interstitial_energy(cl, E_ry, xalpha=0.0, xc="hl")
    sig = SigmaTable(E_ry, ef, n=220)
    kb = float(np.sqrt(max(E_ry - vcon, 1e-6)))

    def mk(i):
        R = float(cl.r_mt[i])
        rq = np.geomspace(1e-6, R * 1.001, 350)
        sp = CubicSpline(np.log(rq), rq * cl.potential(i, rq, E_ry, sig, xalpha=0.0, xc="hl"))
        lo, hi = np.log(rq[0]), np.log(rq[-1])
        return lambda r: float(sp(float(np.clip(np.log(r), lo, hi))))

    rv_sb, rv_ag = mk(0), mk(1)
    d_sb = phase_shifts(rv_sb, float(cl.r_mt[0]), E_ry, kb, lmax, 51.0)
    d_ag = phase_shifts(rv_ag, float(cl.r_mt[1]), E_ry, kb, lmax, 47.0)
    r_p, r_f = radial_dipole_integrals(sb_atom.r, sb_atom.orbitals["4d"], rv_sb, float(cl.r_mt[0]), E_ry, kb, 2, 51.0)
    return tl_from_delta(d_sb), tl_from_delta(d_ag), (float(r_p), float(r_f)), kb / BOHR


def shift_pos_np(pos0: np.ndarray, dz_sb: float) -> np.ndarray:
    p = pos0.copy()
    p[0, 2] += dz_sb
    return p


def build_model(syms, pos0, z_top, t_sb, t_ag, rad_t, k_mt, phi_half, v0_dirs, lmax: int):
    dirs_h, pols_h = make_dirs_pols(phi_half, snell_th_int(v0_dirs))
    s = PEDSetup(
        pos=pos0,
        lmax=np.full(len(pos0), lmax, int),
        t=[t_sb] + [t_ag] * (len(pos0) - 1),
        k=k_mt + 1j * GAMMA,
        li=2,
        rad=rad_t,
        dirs=dirs_h,
        pols=pols_h,
        gamma=GAMMA,
        z_top=z_top + 0.2,
        U=np.zeros(len(pos0), float),
        initl=2,
        rad_convention="exact",
    )
    return UnifiedPED(s, solver="gpu_lu", damping="complex", n_refine=2)


def run_ad_fit(
    label: str,
    fit_U: bool,
    syms,
    pos0,
    z_top,
    t_sb,
    t_ag,
    rad_t,
    k_mt,
    phi_half,
    exp_01,
    lmax: int = 5,
    n_outer: int = 2,
):
    t0_all = time.perf_counter()
    x_cur = np.array([DZ0, V0_0, U0] if fit_U else [DZ0, V0_0], float)
    bounds = BOUNDS_3 if fit_U else BOUNDS_2
    # Scale parameters to O(1) for clean L-BFGS-B conditioning
    scales = np.array([0.1, 5.0, 0.005] if fit_U else [0.1, 5.0], float)
    history = []
    exp_01_j = jnp.asarray(exp_01)
    q0_sq = k_mt**2
    n_fev = 0
    v0_dir_cur = V0_0

    for outer in range(n_outer):
        gc.collect()
        jax.clear_caches()
        m = build_model(syms, pos0, z_top, t_sb, t_ag, rad_t, k_mt, phi_half, v0_dir_cur, lmax=lmax)
        p0 = m.params()
        dev = m.device
        rest = {k: v for k, v in p0.items() if k not in ("pos", "q", "U")}
        pos0_j = jnp.asarray(pos0, dtype=jnp.float64)
        e0_mask = jnp.zeros(len(pos0), dtype=jnp.float64).at[0].set(1.0)
        sc_mask = 1.0 - e0_mask

        def loss_fn(dz_j, v0_j, u_j):
            pos_j = pos0_j.at[0, 2].add(dz_j)
            q_j = jnp.sqrt(jnp.maximum(q0_sq + (v0_j - V0_REF) / E_PER_INV_A2, 0.25))
            U_j = u_j * sc_mask
            p = dict(rest, pos=pos_j, q=q_j, U=U_j)
            I41 = m.intensity(p)
            I81 = fold_c3v_jax(I41)
            s01 = norm01_jax(I81)
            return jnp.sum((s01 - exp_01_j) ** 2) / jnp.maximum(jnp.sum(s01**2 + exp_01_j**2), 1e-30)

        vg_3 = jax.jit(jax.value_and_grad(loss_fn, argnums=(0, 1, 2)))
        vg_2 = jax.jit(jax.value_and_grad(lambda dz_j, v0_j: loss_fn(dz_j, v0_j, jnp.asarray(0.0)), argnums=(0, 1)))

        def obj(u):
            nonlocal n_fev
            x = u * scales
            dz_j = jax.device_put(jnp.asarray(x[0]), dev)
            v0_j = jax.device_put(jnp.asarray(x[1]), dev)
            if fit_U:
                u_j = jax.device_put(jnp.asarray(x[2]), dev)
                val, (gd, gv, gu) = vg_3(dz_j, v0_j, u_j)
                g = np.array([float(gd), float(gv), float(gu)], float) * scales
            else:
                val, (gd, gv) = vg_2(dz_j, v0_j)
                g = np.array([float(gd), float(gv)], float) * scales
            fv = float(val)
            n_fev += 1
            history.append(dict(outer=outer, fev=n_fev, R_quad_01=fv, x=[float(v) for v in x]))
            print(
                f"  [{label} o={outer} #{n_fev:2d}] R={fv:.5f} dz={x[0]:+.4f} V0={x[1]:5.2f}"
                + (f" U={x[2]:.5f}" if fit_U else ""),
                flush=True,
            )
            return fv, g

        ub = [(lo / s, hi / s) for (lo, hi), s in zip(bounds, scales)]
        res = minimize(obj, x_cur / scales, method="L-BFGS-B", jac=True, bounds=ub, options=dict(maxiter=12, ftol=1e-9))
        x_cur = res.x * scales
        dv = abs(float(x_cur[1]) - v0_dir_cur)
        v0_dir_cur = float(x_cur[1])
        del m
        if dv < 0.25:
            break

    # Final exact-Snell forward eval + Gauss-Newton uncertainties (FD Jacobian on [0,1] residual)
    def eval_exact_snell(x):
        m = build_model(syms, pos0, z_top, t_sb, t_ag, rad_t, k_mt, phi_half, float(x[1]), lmax=lmax)
        p0 = m.params()
        dev = m.device
        pos_x = shift_pos_np(pos0, float(x[0]))
        q_x = float(np.sqrt(max(q0_sq + (float(x[1]) - V0_REF) / E_PER_INV_A2, 0.25)))
        u_arr = np.full(len(pos0), float(x[2]) if fit_U else 0.0, float)
        u_arr[0] = 0.0
        p = dict(p0, pos=jax.device_put(pos_x, dev), q=jax.device_put(jnp.asarray(q_x), dev), U=jax.device_put(u_arr, dev))
        I81 = fold_c3v_np(np.asarray(m.forward(p), float))
        del m
        gc.collect()
        return I81

    I_fit = eval_exact_snell(x_cur)
    met_fit = metrics01(exp_01, I_fit)

    # Gauss-Newton covariance on normalized residuals r = norm01(I) - exp_01
    r0 = norm01_np(I_fit) - exp_01
    steps = [0.005, 0.15, 0.0005] if fit_U else [0.005, 0.15]
    J = np.empty((len(exp_01), len(x_cur)), float)
    for j, h in enumerate(steps):
        xp = x_cur.copy(); xp[j] = min(bounds[j][1], x_cur[j] + h)
        xm = x_cur.copy(); xm[j] = max(bounds[j][0], x_cur[j] - h)
        J[:, j] = (norm01_np(eval_exact_snell(xp)) - norm01_np(eval_exact_snell(xm))) / max(xp[j] - xm[j], 1e-12)
    dof = max(len(exp_01) - len(x_cur), 1)
    s2 = float(r0 @ r0) / dof
    try:
        cov = s2 * np.linalg.inv(J.T @ J)
        sig = np.sqrt(np.maximum(np.diag(cov), 0.0))
    except np.linalg.LinAlgError:
        sig = np.full(len(x_cur), np.nan)

    names = ["dz_Sb_A", "V0_eV", "U_A2"] if fit_U else ["dz_Sb_A", "V0_eV"]
    bounds_hit = []
    for nm, val, (lo, hi) in zip(names, x_cur, bounds):
        if abs(val - lo) <= 1e-6 * max(1.0, abs(lo)) or abs(val - hi) <= 1e-6 * max(1.0, abs(hi)):
            bounds_hit.append(nm)

    wall = time.perf_counter() - t0_all
    return {
        "label": label,
        "fit_U": fit_U,
        "lmax": lmax,
        "names": names,
        "start": [DZ0, V0_0, U0] if fit_U else [DZ0, V0_0],
        "converged": [float(v) for v in x_cur],
        "sigma_GN": [float(v) for v in sig],
        "theta_int_fit_deg": snell_th_int(float(x_cur[1])),
        "bounds_hit": bounds_hit,
        "n_fev": n_fev,
        "wall_s": round(wall, 2),
        "metrics_vs_exp": met_fit,
        "history": history,
        "I81_fit": I_fit,
    }


def render_structure_png(syms, pos0, dz_fit: float, sigma_dz: float, v0_fit: float, u_fit: float):
    # Slice local top 3 layers within 6.5 A for clean ASE jmol view
    dxy = np.hypot(pos0[:, 0], pos0[:, 1])
    z_surf = float(pos0[0, 2])
    sel = np.where((dxy <= 6.2) & (pos0[:, 2] >= z_surf - 5.2))[0]
    p_conv = shift_pos_np(pos0, dz_fit)[sel]
    s_sel = [syms[i] for i in sel]
    # Use magenta for emitter Sb atom (index 0 in sel)
    atoms = Atoms(symbols=s_sel, positions=p_conv, pbc=False)
    colors = []
    for i, el in enumerate(s_sel):
        if i == 0:
            colors.append("#d946ef")  # magenta Sb emitter
        elif el == "Ag":
            colors.append("#c0c0c0")
        else:
            colors.append("#9333ea")
    radii = [1.30 if i == 0 else 1.15 for i in range(len(s_sel))]

    apply_publication_style(font_size=10.5, axes_linewidth=1.2)
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.9))
    plot_atoms(atoms, axes[0], rotation="0x,0y,0z", colors=colors, radii=radii, show_unit_cell=0)
    axes[0].set_title("(a) Top view — Sb/Ag(111) Site (c) (Sb = magenta)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("x (Å)")
    axes[0].set_ylabel("y (Å)")
    axes[0].set_aspect("equal")

    # Side view (x-z) manually via plot_atoms rotated -90x so z is vertical!
    plot_atoms(atoms, axes[1], rotation="-90x,0y,0z", colors=colors, radii=radii, show_unit_cell=0)
    # In plot_atoms rotated -90x, y-axis is shifted by min(z) - pad
    y_vals = p_conv[:, 2]
    z_off = float(axes[1].get_ylim()[0])
    # Compute exact plot_atoms offset from Sb center vs Ag plane
    y_lo, y_hi = axes[1].get_ylim()
    mid_z = 0.5 * (y_vals.min() + y_vals.max())
    mid_ax = 0.5 * (y_lo + y_hi)
    # Better: draw directly in clean data coords (y_ax = z_atom - z_min + pad)
    pad = (y_hi - y_lo - (y_vals.max() - y_vals.min())) * 0.5
    z0_plot = z_surf - y_vals.min() + pad
    z_init_plot = z_surf + DZ0 - y_vals.min() + pad
    z_fit_plot = z_surf + dz_fit - y_vals.min() + pad
    axes[1].axhline(z0_plot, color="#4b5563", ls="--", lw=1.2, label="Top Ag plane (z=0)")
    axes[1].axhline(z_init_plot, color="#ef4444", ls=":", lw=1.5, label=f"Start dz={DZ0:+.2f} Å")
    axes[1].axhline(z_fit_plot, color="#d946ef", ls="-", lw=1.5, label=f"Fit dz={dz_fit:+.3f}±{sigma_dz:.3f} Å")
    axes[1].set_title(f"(b) Side view — V₀={v0_fit:.2f} eV, U={u_fit:.4f} Å²", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("x (Å)")
    axes[1].set_ylabel("z (Å, shifted)")
    axes[1].legend(loc="lower right", fontsize=8.3, frameon=True, framealpha=0.92)
    plt.tight_layout()
    out_png = OUT / "e_real1_sbag_structure.png"
    fig.savefig(out_png, dpi=220)
    plt.close(fig)
    return out_png


def main():
    t0_all = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    ce = np.genfromtxt(CE_EXP, delimiter=",", names=True)
    phi_full, i80_exp = ce["phi_deg"], ce["I_80eV"]
    exp_01 = norm01_np(i80_exp)
    phi_half = np.linspace(0.0, 120.0, 41)

    ms_none = np.load(CACHE / "msspec" / "ms_none.npz")
    ms_f = fold_c3v_np(ms_none["cs"])
    m_ms = metrics01(i80_exp, ms_f)

    syms, pos0, z_top = load_site_c()
    t_sb5, t_ag5, rad5, k_mt = build_jax_phases(syms, pos0, lmax=5)
    print(f"=== E-REAL-1 Sb/Ag(111) AD Fit (nat={len(syms)}, k_mt={k_mt:.4f} A^-1, IMFP={IMFP} A) ===", flush=True)

    # Displaced start forward eval
    m0 = build_model(syms, pos0, z_top, t_sb5, t_ag5, rad5, k_mt, phi_half, V0_0, lmax=5)
    p0 = m0.params()
    pos_st = shift_pos_np(pos0, DZ0)
    q_st = float(np.sqrt(max(k_mt**2 + (V0_0 - V0_REF) / E_PER_INV_A2, 0.25)))
    u_st = np.full(len(pos0), U0); u_st[0] = 0.0
    I_start = fold_c3v_np(np.asarray(m0.forward(dict(
        p0, pos=jax.device_put(pos_st, m0.device),
        q=jax.device_put(jnp.asarray(q_st), m0.device),
        U=jax.device_put(u_st, m0.device),
    )), float))
    del m0
    met_start = metrics01(i80_exp, I_start)
    print(f"[Start] dz={DZ0:+.2f} V0={V0_0:.1f} U={U0:.4f}: R_quad_01={met_start['R_quad_01']:.4f} r={met_start['r']:+.4f}", flush=True)

    # 3-param AD fit (dz_Sb, V0, U)
    res3 = run_ad_fit("3p(dz,V0,U)", True, syms, pos0, z_top, t_sb5, t_ag5, rad5, k_mt, phi_half, exp_01, lmax=5)
    print(f"  => [3p DONE] x={res3['converged']} ± {res3['sigma_GN']} bounds_hit={res3['bounds_hit']} "
          f"R={res3['metrics_vs_exp']['R_quad_01']:.4f} r={res3['metrics_vs_exp']['r']:+.4f} wall={res3['wall_s']}s", flush=True)

    # 2-param rigid AD fit (dz_Sb, V0, U=0 — exact Conv_EYE Fig. 6a convention)
    res2 = run_ad_fit("2p(dz,V0,U=0)", False, syms, pos0, z_top, t_sb5, t_ag5, rad5, k_mt, phi_half, exp_01, lmax=5)
    print(f"  => [2p DONE] x={res2['converged']} ± {res2['sigma_GN']} bounds_hit={res2['bounds_hit']} "
          f"R={res2['metrics_vs_exp']['R_quad_01']:.4f} r={res2['metrics_vs_exp']['r']:+.4f} wall={res2['wall_s']}s", flush=True)

    # Verify lmax=6 at converged 2p rigid geometry
    gc.collect(); jax.clear_caches()
    t_sb6, t_ag6, rad6, k_mt6 = build_jax_phases(syms, pos0, lmax=6)
    m6 = build_model(syms, pos0, z_top, t_sb6, t_ag6, rad6, k_mt6, phi_half, res2["converged"][1], lmax=6)
    p6 = m6.params()
    pos6 = shift_pos_np(pos0, res2["converged"][0])
    q6 = float(np.sqrt(max(k_mt6**2 + (res2["converged"][1] - V0_REF) / E_PER_INV_A2, 0.25)))
    I_l6 = fold_c3v_np(np.asarray(m6.forward(dict(
        p6, pos=jax.device_put(pos6, m6.device), q=jax.device_put(jnp.asarray(q6), m6.device)
    )), float))
    del m6
    met_l6 = metrics01(i80_exp, I_l6)
    print(f"  => [lmax=6 verify at 2p fit] R_quad_01={met_l6['R_quad_01']:.4f} r={met_l6['r']:+.4f}", flush=True)

    I3_fit = res3.pop("I81_fit")
    I2_fit = res2.pop("I81_fit")
    summary = {
        "system": "Sb/Ag(111) Site (c) — Conv_EYE Fig. 6a Recipe (Cruguel et al. PRB 55, R16061, 1997)",
        "setup": {
            "nat": len(syms), "R_A": 13.0, "KE_eV": KE_EV, "theta_ext_deg": TH_EXT,
            "theta_light_deg": THLUM_DEG, "IMFP_A": IMFP, "lmax_opt": 5, "lmax_verify": 6,
            "rad_convention": "exact", "xc": "hl",
        },
        "start": {"dz_Sb_A": DZ0, "V0_eV": V0_0, "U_A2": U0, "metrics_vs_exp": met_start},
        "fit_3p": res3,
        "fit_2p_rigid": res2,
        "lmax6_verify_at_2p": met_l6,
        "msspec_rigid_ref": m_ms,
        "wall_total_s": round(time.perf_counter() - t0_all, 2),
    }
    (OUT / "e_real1_sbag_ad.json").write_text(json.dumps(summary, indent=2))
    with open(OUT / "e_real1_sbag_ad.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["phi_deg", "exp_01", "start_01", "fit_3p_01", "fit_2p_rigid_01", "lmax6_verify_01", "msspec_01"])
        for row in zip(phi_full, exp_01, norm01_np(I_start), norm01_np(I3_fit), norm01_np(I2_fit), norm01_np(I_l6), norm01_np(ms_f)):
            w.writerow([f"{v:.6f}" for v in row])

    # Render e_real1_sbag_ad.png (2 clean panels)
    apply_publication_style(font_size=10.8, axes_linewidth=1.3)
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), gridspec_kw={"width_ratios": [1.45, 1.0]})
    ax = axes[0]
    ax.plot(phi_full, exp_01, "o", ms=3.4, color="#111827", alpha=0.85, label="Exp (Cruguel 1997, hν=80 eV)")
    ax.plot(phi_full, norm01_np(I_start), "--", lw=1.5, color="#9ca3af",
            label=f"Start (R={met_start['R_quad_01']:.3f}, r={met_start['r']:+.3f})")
    ax.plot(phi_full, norm01_np(I2_fit), "-", lw=2.2, color="#2563eb",
            label=f"AD fit 2p rigid (R={res2['metrics_vs_exp']['R_quad_01']:.3f}, r={res2['metrics_vs_exp']['r']:+.3f})")
    ax.plot(phi_full, norm01_np(I3_fit), "-.", lw=1.6, color="#d97706",
            label=f"AD fit 3p +U (R={res3['metrics_vs_exp']['R_quad_01']:.3f}, r={res3['metrics_vs_exp']['r']:+.3f})")
    ax.plot(phi_full, norm01_np(ms_f), ":", lw=1.9, color="#059669",
            label=f"Fresh MsSpec HL (R={m_ms['R_quad_01']:.3f}, r={m_ms['r']:+.3f})")
    ax.set_title("(a) Sb/Ag(111) Site (c) — Exact-AD Fit (honest [0,1] scale)", fontsize=11.0, fontweight="bold")
    ax.set_xlabel("Azimuth φ (deg)")
    ax.set_ylabel("Normalized intensity [0, 1]")
    ax.set_xlim(-122, 122)
    ax.set_ylim(-0.05, 1.32)
    ax.legend(loc="upper center", ncol=2, fontsize=8.0, frameon=True, framealpha=0.95)
    ax.grid(ls=":", alpha=0.45)

    ax = axes[1]
    ax.plot([h["fev"] for h in res2["history"]], [h["R_quad_01"] for h in res2["history"]],
            "o-", lw=2.0, ms=4.5, color="#2563eb",
            label=f"2p rigid: dz={res2['converged'][0]:+.3f} Å, V₀={res2['converged'][1]:.1f} eV")
    ax.plot([h["fev"] for h in res3["history"]], [h["R_quad_01"] for h in res3["history"]],
            "s--", lw=1.7, ms=4.0, color="#d97706",
            label=f"3p +U: dz={res3['converged'][0]:+.3f} Å, V₀={res3['converged'][1]:.1f} eV, U={res3['converged'][2]:.4f}")
    ax.axhline(m_ms["R_quad_01"], color="#059669", ls=":", lw=1.5, label=f"MsSpec ref R={m_ms['R_quad_01']:.3f}")
    ax.set_title("(b) L-BFGS-B Exact-AD Convergence", fontsize=11.0, fontweight="bold")
    ax.set_xlabel("Function+gradient evaluations")
    ax.set_ylabel("R_quad_01 (honest [0, 1])")
    ax.set_ylim(0.0, max(met_start["R_quad_01"] * 1.15, 0.25))
    ax.legend(loc="upper right", fontsize=8.0, frameon=True, framealpha=0.95)
    ax.grid(ls=":", alpha=0.45)
    plt.tight_layout()
    out_ad = OUT / "e_real1_sbag_ad.png"
    fig.savefig(out_ad, dpi=220)
    plt.close(fig)

    out_str = render_structure_png(
        syms, pos0, res2["converged"][0], res2["sigma_GN"][0], res2["converged"][1], 0.0
    )
    print(f"Saved: {OUT / 'e_real1_sbag_ad.json'}, {out_ad}, {out_str} (total {summary['wall_total_s']}s)", flush=True)


if __name__ == "__main__":
    main()
