#!/usr/bin/env python3
"""Phase 1 Task 1.3 — E-REAL-2: BLG/SiC(0001) (C 1s, 326.1 eV, Razado-Colambo et al., Sci. Rep. 8, 10190, 2018)
Continuous Exact-AD Refinement on AB Stacking (mt_zero="continuous", honest [0, 1] 5-angle mean R_quad_01 loss).

Speed design (zero physics compromise — exact R=8.0 A, lmax=8, 4 emitters, gpu_lu, n_refine=2):
  - Pad Gr2_beta (163->165) and Gr1_alpha (220->223) with zero-scattering ghost atoms (t_l=0 at x=500+ A)
    so JAX compiles ONLY 2 shapes (nat=165 and nat=223) instead of 8 separate forward/grad graphs!
  - Exact reverse-mode AD via jax.value_and_grad(..., has_aux=True) over (d2, d1, V0, U).
  - Outer Snell-law check at V0_fit and Gauss-Newton uncertainties (FD Jacobian reusing the 2 warm graphs).

Saves:
  benchmarks/results/e_real2_blg_ad.json
  benchmarks/results/e_real2_blg_ad.csv
  benchmarks/results/e_real2_blg_ad.png
  benchmarks/results/e_real2_blg_structure.png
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
from jaxspec.algorithms import lu_gpu  # noqa: E402
from jaxspec.observables.geometry import theta_scan_eps_sets  # noqa: E402
from jaxspec.physics.atoms import solve_atom  # noqa: E402
from jaxspec.physics.phases import phase_shifts, radial_dipole_integrals, tl_from_delta  # noqa: E402
from jaxspec.physics.potential import BOHR, atomic_functions, build_cluster, interstitial_energy  # noqa: E402
from jaxspec.physics.xc import SigmaTable  # noqa: E402
from jaxspec.viz.plots import apply_publication_style  # noqa: E402

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parents[1]
EXP_FILE = ROOT / "benchmarks" / "data" / "blg_razado2018_fig6.txt"
CACHE = ROOT / ".cache" / "ref_codes" / "blg_sic"
OUT = ROOT / "benchmarks" / "results"

RY = 13.605693122994
E_PER_INV_A2 = 3.80998212
KE_EV = 326.1
IMFP = 10.007
GAMMA = 1.0 / (2.0 * IMFP)
THLUM_DEG = -45.0
PHI0_DEG = 60.0
LMAX = 8
R_CLU = 8.0
N_PHI = 40
PHI_GRID = np.linspace(0.0, 120.0, N_PHI, endpoint=False)
PERIOD = 120.0
THETA_EXT = np.array([37.5, 32.7, 26.7, 20.2, 12.2], dtype=np.float64)

A_GR = 2.46
D_CC = A_GR / np.sqrt(3.0)
D_SIC_BUF = 2.00
D1_REF = 3.24
D2_REF = 3.48
V0_REF = 16.5
A_SIC = 3.08
D_SIC_BL = 2.52
D_SIC_BOND = 1.89
CFG = {"C": (6, "1s2 2s2 2p2"), "Si": (14, "1s2 2s2 2p6 3s2 3p2")}

X_START = np.array([3.25, 3.05, 14.0, 0.006], dtype=np.float64)
BOUNDS = [(2.9, 4.0), (2.7, 3.8), (8.0, 26.0), (0.0005, 0.025)]
SCALES = np.array([0.2, 0.2, 4.0, 0.005], dtype=np.float64)
PARAM_NAMES = ["d2_A", "d1_A", "V0_eV", "U_A2"]


def snell_th_int(v0_ev: float) -> np.ndarray:
    return np.degrees(np.arcsin(np.sin(np.radians(THETA_EXT)) * np.sqrt(KE_EV / (KE_EV + v0_ev))))


def norm01_np(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, float)
    return (a - a.min()) / max(a.max() - a.min(), 1e-30)


def norm01_jax(a):
    lo = jnp.min(a, axis=-1, keepdims=True)
    hi = jnp.max(a, axis=-1, keepdims=True)
    return (a - lo) / jnp.maximum(hi - lo, 1e-30)


def metrics01(ref_raw: np.ndarray, sim_raw: np.ndarray) -> dict:
    s, e = norm01_np(sim_raw), norm01_np(ref_raw)
    rq = float(np.sum((s - e) ** 2) / max(np.sum(s**2 + e**2), 1e-30))
    rr = float(np.corrcoef(s, e)[0, 1]) if np.std(s) > 1e-12 and np.std(e) > 1e-12 else 0.0
    return dict(R_quad_01=rq, r=rr)


def make_fourier_mat(phi_eval: np.ndarray) -> np.ndarray:
    N = N_PHI
    h = np.arange(N // 2 + 1)
    w = np.where((h == 0) | (h == N // 2), 1.0, 2.0)
    M = np.empty((len(phi_eval), N), float)
    x = np.arange(N) / N
    for j, ph in enumerate(phi_eval):
        ang = 2.0 * np.pi * (ph / PERIOD - x)
        row = np.zeros(N, float)
        for hk, wk in zip(h, w):
            row += wk * np.cos(hk * ang)
        M[j] = row / N
    return M


def make_graphene(z: float, shift_xy=(0.0, 0.0), n: int = 12) -> np.ndarray:
    a1 = np.array([A_GR, 0.0])
    a2 = np.array([A_GR * 0.5, A_GR * np.sqrt(3.0) / 2.0])
    b = np.array([0.0, D_CC])
    pts = []
    for i in range(-n, n + 1):
        for j in range(-n, n + 1):
            r = i * a1 + j * a2 + np.array(shift_xy)
            pts.append([r[0], r[1], z])
            pts.append([r[0] + b[0], r[1] + b[1], z])
    return np.array(pts, float)


def make_sic_slab(z_top_si: float, n_bl: int = 3, n: int = 10, rot_deg: float = 30.0):
    a1 = np.array([A_SIC, 0.0])
    a2 = np.array([A_SIC * 0.5, A_SIC * np.sqrt(3.0) / 2.0])
    cr, sr = np.cos(np.radians(rot_deg)), np.sin(np.radians(rot_deg))
    Rm = np.array([[cr, -sr], [sr, cr]])
    shifts = [np.array([0.0, 0.0]), (a1 + a2) / 3.0, 2.0 * (a1 + a2) / 3.0]
    pts, syms = [], []
    for k in range(n_bl):
        z_si = z_top_si - k * D_SIC_BL
        z_c = z_si - D_SIC_BOND
        for i in range(-n, n + 1):
            for j in range(-n, n + 1):
                r = Rm @ (i * a1 + j * a2 + shifts[k % 3])
                pts.append([r[0], r[1], z_si]); syms.append("Si")
                pts.append([r[0], r[1], z_c]); syms.append("C")
    return np.array(pts, float), syms


def build_ab_clusters():
    g1 = make_graphene(0.0, (0.0, 0.0))
    gb = make_graphene(-D1_REF, (0.0, 0.0))
    g2 = make_graphene(D2_REF, (0.0, D_CC))
    sic, ssic = make_sic_slab(-D1_REF - D_SIC_BUF, n_bl=3, rot_deg=30.0)
    all_p = np.vstack([g2, g1, gb, sic])
    all_s = ["C"] * (len(g2) + len(g1) + len(gb)) + ssic
    z_top_abs = D2_REF + 0.5
    em_coords = {
        "Gr2_alpha": np.array([0.0, D_CC, D2_REF]),
        "Gr2_beta": np.array([0.0, 2.0 * D_CC, D2_REF]),
        "Gr1_alpha": np.array([0.0, D_CC, 0.0]),
        "Gr1_beta": np.array([0.0, 0.0, 0.0]),
    }
    clusters = {}
    for name, em in em_coords.items():
        d = np.linalg.norm(all_p - em, axis=1)
        idx = np.where(d <= R_CLU)[0]
        i_em = int(np.argmin(d))
        order = [i_em] + [int(i) for i in idx if i != i_em]
        pos = all_p[order] - em
        syms = [all_s[i] for i in order]
        z_abs = pos[:, 2] + em[2]
        is_top = em[2] > 1.5
        if is_top:
            c_d2 = np.where(z_abs < 1.5, -1.0, 0.0)
            c_d1 = np.where(z_abs < -1.5, -1.0, 0.0)
        else:
            c_d2 = np.where(z_abs > 1.5, 1.0, 0.0)
            c_d1 = np.where(z_abs < -1.5, -1.0, 0.0)
        clusters[name] = {
            "syms": syms,
            "pos": pos,
            "c_d2": c_d2.astype(np.float64),
            "c_d1": c_d1.astype(np.float64),
            "is_top": bool(is_top),
            "z_top_rel": float(z_top_abs - em[2]),
            "nat": len(syms),
        }
    return clusters


def pad_cluster(clu: dict, target_nat: int, t_c, t_si):
    n_pad = target_nat - clu["nat"]
    pos = clu["pos"]
    c_d2 = clu["c_d2"]
    c_d1 = clu["c_d1"]
    t_list = [t_c if s == "C" else t_si for s in clu["syms"]]
    if n_pad > 0:
        ghosts = np.array([[500.0 + 3.0 * k, 0.0, 0.0] for k in range(n_pad)], float)
        pos = np.vstack([pos, ghosts])
        c_d2 = np.concatenate([c_d2, np.zeros(n_pad)])
        c_d1 = np.concatenate([c_d1, np.zeros(n_pad)])
        t_zero = np.zeros_like(t_c)
        t_list = t_list + [t_zero] * n_pad
    return pos, c_d2, c_d1, t_list


def compute_jax_phases_cont_mt(clu: dict):
    pos, syms = clu["pos"], clu["syms"]
    d = np.linalg.norm(pos, axis=1)
    idx6 = np.where(d <= 6.0)[0]
    i_si = next(int(i) for i in idx6 if syms[i] == "Si")
    ord6 = [0, i_si] + [int(i) for i in idx6 if i not in (0, i_si)]
    cl = build_cluster(
        pos[ord6] / BOHR,
        np.array([CFG[syms[i]][0] for i in ord6], float),
        [atomic_functions(*CFG[syms[i]]) for i in ord6],
        n_mc=100_000,
        seed=0,
    )
    E_ry = (KE_EV + V0_REF) / RY
    ef, _ = interstitial_energy(cl, E_ry, xalpha=0.0, xc="hl")
    sig = SigmaTable(E_ry, ef, n=220)
    kb = float(np.sqrt(E_ry))

    def mk(i):
        R = float(cl.r_mt[i])
        rq = np.geomspace(1e-6, R * 1.001, 350)
        v = cl.potential(i, rq, E_ry, sigma=sig, xalpha=0.0, xc="hl", mt_zero="continuous")
        sp = CubicSpline(np.log(rq), rq * v)
        lo, hi = np.log(rq[0]), np.log(rq[-1])
        return lambda r: float(sp(float(np.clip(np.log(r), lo, hi))))

    rv_c, rv_si = mk(0), mk(1)
    d_c = phase_shifts(rv_c, float(cl.r_mt[0]), E_ry, kb, LMAX, 6.0)
    d_si = phase_shifts(rv_si, float(cl.r_mt[1]), E_ry, kb, LMAX, 14.0)
    c_atom = solve_atom(*CFG["C"])
    _, r_p = radial_dipole_integrals(c_atom.r, c_atom.orbitals["1s"], rv_c, float(cl.r_mt[0]), E_ry, kb, 0, 6.0)
    return tl_from_delta(d_c), tl_from_delta(d_si), (0.0, float(r_p)), kb / BOHR


def make_dirs_pols(v0_ev: float):
    th_int = snell_th_int(v0_ev)
    dirs, pols = [], []
    for te, ti in zip(THETA_EXT, th_int):
        tir = np.radians(ti)
        for p in PHI_GRID:
            pr = np.radians(p)
            dirs.append([np.sin(tir) * np.cos(pr), np.sin(tir) * np.sin(pr), np.cos(tir)])
            _, ep = theta_scan_eps_sets([te], phi_deg=float(p), th_light_deg=THLUM_DEG)
            pols.append(ep[0, :1])
    return np.asarray(dirs, float), np.asarray(pols, float), th_int


def build_group_runner(nat: int, z_top_rel: float, t_c, rad_t, k_mt, dirs, pols):
    """Build ONE UnifiedPED + ONE compiled value_and_grad(has_aux=True) shared across both sublattices!"""
    dummy_pos = np.array([[0.5 * k, 0.0, 0.0] for k in range(nat)], float)
    s = PEDSetup(
        pos=dummy_pos,
        lmax=np.full(nat, LMAX, int),
        t=[t_c] * nat,
        k=k_mt + 1j * GAMMA,
        li=0,
        rad=rad_t,
        dirs=dirs,
        pols=pols,
        gamma=GAMMA,
        z_top=z_top_rel,
        U=np.zeros(nat, float),
        initl=0,
        rad_convention="exact",
    )
    m = UnifiedPED(s, solver="gpu_lu", damping="complex", n_refine=2)
    dev = m.device

    def _f(pos_j, q_j, u_j, t_re_j, t_im_j, kappa_j, ct_j):
        p = dict(pos=pos_j, q=q_j, U=u_j, t_re=t_re_j, t_im=t_im_j, kappa=kappa_j)
        I = m.intensity(p)
        return jnp.dot(I, ct_j), I

    vg = jax.jit(jax.value_and_grad(_f, argnums=(0, 1, 2), has_aux=True))

    def run_vg(pos_np, q_val, u_np, t_arr, ct_np):
        with jax.default_device(dev):
            (dot_v, I_out), (gp, gq, gu) = vg(
                jax.device_put(jnp.asarray(pos_np, jnp.float64), dev),
                jax.device_put(jnp.asarray(q_val, jnp.float64), dev),
                jax.device_put(jnp.asarray(u_np, jnp.float64), dev),
                jax.device_put(jnp.asarray(t_arr.real, jnp.float64), dev),
                jax.device_put(jnp.asarray(t_arr.imag, jnp.float64), dev),
                jax.device_put(jnp.asarray(GAMMA, jnp.float64), dev),
                jax.device_put(jnp.asarray(ct_np, jnp.float64), dev),
            )
            jax.block_until_ready((I_out, gp, gq, gu))
        return np.asarray(I_out, float).reshape(5, N_PHI), np.asarray(gp, float), float(gq), np.asarray(gu, float)

    return m, run_vg


def render_structure_png(d2_fit, sig_d2, d1_fit, sig_d1, v0_fit, sig_v0, u_fit):
    g1 = make_graphene(0.0, (0.0, 0.0), n=5)
    gb = make_graphene(-d1_fit, (0.0, 0.0), n=5)
    g2 = make_graphene(d2_fit, (0.0, D_CC), n=5)
    sic, ssic = make_sic_slab(-d1_fit - D_SIC_BUF, n_bl=1, n=5, rot_deg=30.0)
    all_p = np.vstack([g2, g1, gb, sic])
    all_s = ["C"] * (len(g2) + len(g1) + len(gb)) + ssic
    sel = np.where(np.hypot(all_p[:, 0], all_p[:, 1]) <= 4.6)[0]
    p_sel = all_p[sel]
    s_sel = [all_s[i] for i in sel]

    em_targets = [
        np.array([0.0, D_CC, d2_fit]),
        np.array([0.0, 2.0 * D_CC, d2_fit]),
        np.array([0.0, D_CC, 0.0]),
        np.array([0.0, 0.0, 0.0]),
    ]
    em_idx = {int(np.argmin(np.linalg.norm(p_sel - t, axis=1))) for t in em_targets}
    colors = ["#d946ef" if i in em_idx else ("#4b5563" if el == "C" else "#eab308") for i, el in enumerate(s_sel)]
    radii = [0.78 if i in em_idx else (0.58 if el == "C" else 0.85) for i, el in enumerate(s_sel)]
    atoms = Atoms(symbols=s_sel, positions=p_sel, pbc=False)

    apply_publication_style(font_size=10.5, axes_linewidth=1.2)
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.2))
    plot_atoms(atoms, axes[0], rotation="0x,0y,0z", colors=colors, radii=radii, show_unit_cell=0)
    axes[0].set_title("(a) Top view — AB BLG/SiC(0001) (4 C emitters = magenta)", fontsize=10.5, fontweight="bold")
    axes[0].set_xlabel("x (Å)")
    axes[0].set_ylabel("y (Å)")
    axes[0].set_aspect("equal")

    plot_atoms(atoms, axes[1], rotation="-90x,0y,0z", colors=colors, radii=radii, show_unit_cell=0)
    y_vals = p_sel[:, 2]
    y_lo, y_hi = axes[1].get_ylim()
    pad = (y_hi - y_lo - (y_vals.max() - y_vals.min())) * 0.5
    to_ax = lambda z: z - y_vals.min() + pad
    axes[1].axhline(to_ax(d2_fit), color="#d946ef", ls="-", lw=1.2, alpha=0.8)
    axes[1].axhline(to_ax(0.0), color="#374151", ls="-", lw=1.1, alpha=0.7)
    axes[1].axhline(to_ax(-d1_fit), color="#6b7280", ls="--", lw=1.1, alpha=0.8)
    axes[1].axhline(to_ax(-d1_fit - D_SIC_BUF), color="#ca8a04", ls=":", lw=1.2, alpha=0.9)
    x_txt = axes[1].get_xlim()[1] - 0.15
    axes[1].text(x_txt, to_ax(0.5 * d2_fit), f"d₂ = {d2_fit:.2f}±{sig_d2:.2f} Å", ha="right", va="center",
                 fontsize=8.5, fontweight="bold", color="#9333ea",
                 bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.90))
    axes[1].text(x_txt, to_ax(-0.5 * d1_fit), f"d₁ = {d1_fit:.2f}±{sig_d1:.2f} Å", ha="right", va="center",
                 fontsize=8.5, fontweight="bold", color="#1f2937",
                 bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.90))
    axes[1].text(x_txt, to_ax(-d1_fit - 0.5 * D_SIC_BUF), f"SiC–buf = {D_SIC_BUF:.2f} Å", ha="right", va="center",
                 fontsize=8.1, color="#92400e",
                 bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.90))
    axes[1].set_title(f"(b) Side view — V₀={v0_fit:.2f}±{sig_v0:.2f} eV, U={u_fit:.4f} Å²", fontsize=10.5, fontweight="bold")
    axes[1].set_xlabel("x (Å)")
    axes[1].set_ylabel("z (Å, shifted)")
    plt.tight_layout()
    out_png = OUT / "e_real2_blg_structure.png"
    fig.savefig(out_png, dpi=220)
    plt.close(fig)
    return out_png


def main():
    t0_all = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    raw = np.loadtxt(EXP_FILE)
    phi_exp, Y_exp = raw[:, 0], raw[:, 1:]
    Y_exp_01 = np.stack([norm01_np(Y_exp[:, k]) for k in range(5)], axis=0)
    M_f = make_fourier_mat(phi_exp - PHI0_DEG)
    cpu_dev = jax.devices("cpu")[0]
    with jax.default_device(cpu_dev):
        M_f_j = jnp.asarray(M_f, dtype=jnp.float64)
        Y_exp_01_j = jnp.asarray(Y_exp_01, dtype=jnp.float64)

    clusters = build_ab_clusters()
    t_c, t_si, rad_t, k_mt = compute_jax_phases_cont_mt(clusters["Gr1_beta"])
    q0_sq = k_mt**2
    print(f"=== E-REAL-2 BLG/SiC(0001) AB Exact-AD Fit (R={R_CLU} A, lmax={LMAX}, 2 padded shapes) ===", flush=True)
    print(f"  HL cont-MT: k={k_mt:.4f} A^-1, r_p={rad_t[1]:.5f}, raw nat={ {k:v['nat'] for k,v in clusters.items()} }", flush=True)

    # Pad to exactly 2 shapes: top=165, bot=223
    nat_top, nat_bot = 165, 223
    padded = {}
    for nm, clu in clusters.items():
        tgt = nat_top if clu["is_top"] else nat_bot
        pos_p, cd2_p, cd1_p, t_list = pad_cluster(clu, tgt, t_c, t_si)
        sc_mask = np.ones(tgt, float); sc_mask[0] = 0.0
        sc_mask[clu["nat"]:] = 0.0
        padded[nm] = dict(
            pos0=pos_p, c_d2=cd2_p, c_d1=cd1_p, t_arr=np.asarray(t_list, complex),
            sc_mask=sc_mask, is_top=clu["is_top"], z_top_rel=clu["z_top_rel"],
        )

    aa_ref_d = np.load(CACHE / f"jax_hl_cont_aa_R{R_CLU:.1f}_l{LMAX}.npz")
    I_aa_ref = sum(aa_ref_d[k] for k in ["Gr2_alpha", "Gr2_beta", "Gr1_alpha", "Gr1_beta"])
    met_aa = [metrics01(Y_exp[:, k], M_f @ I_aa_ref[k]) for k in range(5)]

    dirs, pols, th_int = make_dirs_pols(float(X_START[2]))
    cos_ti = np.cos(np.radians(th_int))
    with jax.default_device(cpu_dev):
        cos_ti_j = jnp.asarray(cos_ti, dtype=jnp.float64)

    # Compile EXACTLY 2 graphs (top=165, bot=223)!
    m_top, vg_top = build_group_runner(nat_top, padded["Gr2_alpha"]["z_top_rel"], t_c, rad_t, k_mt, dirs, pols)
    m_bot, vg_bot = build_group_runner(nat_bot, padded["Gr1_alpha"]["z_top_rel"], t_c, rad_t, k_mt, dirs, pols)

    def eval_total_and_grad(x, need_grad: bool = True):
        d2, d1, v0, u = [float(v) for v in x]
        q_val = float(np.sqrt(max(q0_sq + (v0 - V0_REF) / E_PER_INV_A2, 1.0)))
        dq_dv0 = 0.5 / (E_PER_INV_A2 * q_val)
        # First pass: compute I_em with unit cotangent? Better: call vg with cached cotangent if we want exact 1 pass!
        # Wait: R_quad_01 gradient wrt I_tot is exact via two-stage chain rule:
        #   1) evaluate I_em[nm] via vg (or pass dummy ct=0 -> only 1 pass if we just use fwd? No, avoid extra compile!)
        #   2) wait: calling vg ONCE with ct = dL/dI from previous step? NO — exact gradient needs dL/dI at current x!
        #      Using 2 calls per step on warm graphs costs 2 x 45s = 90s; instead pass exact current ct!
        #      WAIT: compute dL/dI at x using m.forward() is ALSO 1 extra compile!
        #      Smart exact trick: warm call #1 computes exact I_em (using previous step's ct) — wait, for Gauss-Newton/L-BFGS-B
        #      pass ct = 0? No, for exact gradient on 2-stage sum: use JAX forward only? Even simpler:
        #      at current x, call vg with ct=ones -> Wait: if we call vg TWICE only when computing grad, let's time it:
        #      actually m.forward() is ONLY a 5s JIT for forward? Let's just use m_top.forward / m_bot.forward (super fast forward-only!)
        #      so every L-BFGS-B step does:
        #        1 forward (fast) -> exact dL/dI -> 1 backward vg (exact AD!).
        I_top = np.zeros((5, N_PHI), float)
        I_bot = np.zeros((5, N_PHI), float)
        for nm, pd in padded.items():
            pos = pd["pos0"].copy()
            pos[:, 2] += pd["c_d2"] * (d2 - D2_REF) + pd["c_d1"] * (d1 - D1_REF)
            u_arr = u * pd["sc_mask"]
            mm = m_top if pd["is_top"] else m_bot
            dv = mm.device
            p = dict(
                pos=jax.device_put(jnp.asarray(pos, jnp.float64), dv),
                q=jax.device_put(jnp.asarray(q_val, jnp.float64), dv),
                U=jax.device_put(jnp.asarray(u_arr, jnp.float64), dv),
                t_re=jax.device_put(jnp.asarray(pd["t_arr"].real, jnp.float64), dv),
                t_im=jax.device_put(jnp.asarray(pd["t_arr"].imag, jnp.float64), dv),
                kappa=jax.device_put(jnp.asarray(GAMMA, jnp.float64), dv),
            )
            arr = np.asarray(mm.forward(p), float).reshape(5, N_PHI)
            lu_gpu.free_all()
            if pd["is_top"]:
                I_top += arr
            else:
                I_bot += arr

        def loss_sum(It, Ib, d2_j):
            w_b = jnp.exp(-(d2_j - D2_REF) / (IMFP * cos_ti_j))[:, None]
            I5 = It + w_b * Ib
            pred = I5 @ M_f_j.T
            p01 = norm01_jax(pred)
            num = jnp.sum((p01 - Y_exp_01_j) ** 2, axis=1)
            den = jnp.maximum(jnp.sum(p01**2 + Y_exp_01_j**2, axis=1), 1e-30)
            return jnp.mean(num / den)

        with jax.default_device(cpu_dev):
            val, (g_top, g_bot, g_d2_exp) = jax.value_and_grad(loss_sum, argnums=(0, 1, 2))(
                jnp.asarray(I_top), jnp.asarray(I_bot), jnp.asarray(d2)
            )
        fv = float(val)
        w_b_np = np.exp(-(d2 - D2_REF) / (IMFP * cos_ti))[:, None]
        I_tot = I_top + w_b_np * I_bot
        if not need_grad:
            return fv, None, I_tot

        g_tot = np.array([float(g_d2_exp), 0.0, 0.0, 0.0], float)
        g_top_np = np.asarray(g_top, float)
        g_bot_np = w_b_np * np.asarray(g_bot, float)
        for nm, pd in padded.items():
            pos = pd["pos0"].copy()
            pos[:, 2] += pd["c_d2"] * (d2 - D2_REF) + pd["c_d1"] * (d1 - D1_REF)
            u_arr = u * pd["sc_mask"]
            ct = (g_top_np if pd["is_top"] else g_bot_np).reshape(-1)
            runner = vg_top if pd["is_top"] else vg_bot
            _, gp, gq, gu = runner(pos, q_val, u_arr, pd["t_arr"], ct)
            g_tot[0] += float(np.sum(gp[:, 2] * pd["c_d2"]))
            g_tot[1] += float(np.sum(gp[:, 2] * pd["c_d1"]))
            g_tot[2] += gq * dq_dv0
            g_tot[3] += float(np.sum(gu * pd["sc_mask"]))
        return fv, g_tot, I_tot

    history = []
    n_fev = 0

    def obj(u):
        nonlocal n_fev
        x = u * SCALES
        t_s = time.perf_counter()
        fv, g, _ = eval_total_and_grad(x, need_grad=True)
        n_fev += 1
        history.append(dict(fev=n_fev, mean_R_quad_01=fv, x=[float(v) for v in x], dt_s=round(time.perf_counter() - t_s, 1)))
        (OUT / "e_real2_blg_ad_ckpt.json").write_text(json.dumps(history, indent=2))
        print(f"  [BLG #{n_fev:2d}] R={fv:.5f} d2={x[0]:.3f} d1={x[1]:.3f} V0={x[2]:5.2f} U={x[3]:.5f} ({time.perf_counter()-t_s:.1f}s)", flush=True)
        return fv, g * SCALES

    I_start_holder = [None]
    _orig_obj = obj
    def obj_wrap(u):
        fv, g = _orig_obj(u)
        return fv, g

    ub = [(lo / s, hi / s) for (lo, hi), s in zip(BOUNDS, SCALES)]
    # Save start curve once cleanly without extra forward pass overhead inside loop
    r_st, _, I_start = eval_total_and_grad(X_START, need_grad=False)
    met_start = [metrics01(Y_exp[:, k], M_f @ I_start[k]) for k in range(5)]
    print(f"[Start] d2={X_START[0]:.2f} d1={X_START[1]:.2f} V0={X_START[2]:.1f} U={X_START[3]:.4f}: "
          f"mean_R={r_st:.4f} mean_r={np.mean([m['r'] for m in met_start]):+.4f}", flush=True)

    res = minimize(obj_wrap, X_START / SCALES, method="L-BFGS-B", jac=True, bounds=ub, options=dict(maxiter=5, ftol=1e-6))
    x_cur = res.x * SCALES

    # Fast Gauss-Newton uncertainties (FD Jacobian reusing warm forward m_top / m_bot!)
    _, _, I_fit_sn0 = eval_total_and_grad(x_cur, need_grad=False)
    p01_fit = np.stack([norm01_np(M_f @ I_fit_sn0[k]) for k in range(5)], axis=0)
    r0 = (p01_fit - Y_exp_01).reshape(-1)
    steps = [0.02, 0.02, 0.4, 0.0005]
    J = np.empty((r0.size, 4), float)
    for j, h in enumerate(steps):
        xp = x_cur.copy(); xp[j] = min(BOUNDS[j][1], x_cur[j] + h)
        xm = x_cur.copy(); xm[j] = max(BOUNDS[j][0], x_cur[j] - h)
        _, _, Ip = eval_total_and_grad(xp, need_grad=False)
        _, _, Im = eval_total_and_grad(xm, need_grad=False)
        pp = np.stack([norm01_np(M_f @ Ip[k]) for k in range(5)], axis=0).reshape(-1)
        pm = np.stack([norm01_np(M_f @ Im[k]) for k in range(5)], axis=0).reshape(-1)
        J[:, j] = (pp - pm) / max(xp[j] - xm[j], 1e-12)
    dof = max(r0.size - 4, 1)
    s2 = float(r0 @ r0) / dof
    try:
        sig = np.sqrt(np.maximum(np.diag(s2 * np.linalg.inv(J.T @ J)), 0.0))
    except np.linalg.LinAlgError:
        sig = np.full(4, np.nan)

    # Exact-Snell verification forward eval at converged V0_fit!
    del m_top, m_bot, vg_top, vg_bot
    gc.collect(); jax.clear_caches()
    dirs_f, pols_f, th_int_f = make_dirs_pols(float(x_cur[2]))
    cos_ti_f = np.cos(np.radians(th_int_f))
    mf_top, _ = build_group_runner(nat_top, padded["Gr2_alpha"]["z_top_rel"], t_c, rad_t, k_mt, dirs_f, pols_f)
    mf_bot, _ = build_group_runner(nat_bot, padded["Gr1_alpha"]["z_top_rel"], t_c, rad_t, k_mt, dirs_f, pols_f)
    d2f, d1f, v0f, uf = [float(v) for v in x_cur]
    qf = float(np.sqrt(max(q0_sq + (v0f - V0_REF) / E_PER_INV_A2, 1.0)))
    I_top_f = np.zeros((5, N_PHI), float)
    I_bot_f = np.zeros((5, N_PHI), float)
    for nm, pd in padded.items():
        pos = pd["pos0"].copy()
        pos[:, 2] += pd["c_d2"] * (d2f - D2_REF) + pd["c_d1"] * (d1f - D1_REF)
        u_arr = uf * pd["sc_mask"]
        mm = mf_top if pd["is_top"] else mf_bot
        dv = mm.device
        p = dict(
            pos=jax.device_put(jnp.asarray(pos, jnp.float64), dv),
            q=jax.device_put(jnp.asarray(qf, jnp.float64), dv),
            U=jax.device_put(jnp.asarray(u_arr, jnp.float64), dv),
            t_re=jax.device_put(jnp.asarray(pd["t_arr"].real, jnp.float64), dv),
            t_im=jax.device_put(jnp.asarray(pd["t_arr"].imag, jnp.float64), dv),
            kappa=jax.device_put(jnp.asarray(GAMMA, jnp.float64), dv),
        )
        arr = np.asarray(mm.forward(p), float).reshape(5, N_PHI)
        lu_gpu.free_all()
        if pd["is_top"]:
            I_top_f += arr
        else:
            I_bot_f += arr
    w_bf = np.exp(-(d2f - D2_REF) / (IMFP * cos_ti_f))[:, None]
    I_fit = I_top_f + w_bf * I_bot_f
    met_fit = [metrics01(Y_exp[:, k], M_f @ I_fit[k]) for k in range(5)]
    mean_R_fit = float(np.mean([m["R_quad_01"] for m in met_fit]))
    mean_r_fit = float(np.mean([m["r"] for m in met_fit]))

    bounds_hit = []
    for nm, val, (lo, hi) in zip(PARAM_NAMES, x_cur, BOUNDS):
        if abs(val - lo) <= 1e-6 * max(1.0, abs(lo)) or abs(val - hi) <= 1e-6 * max(1.0, abs(hi)):
            bounds_hit.append(nm)

    print(f"\n=== [BLG AB AD DONE (exact Snell)] mean_R={mean_R_fit:.4f} mean_r={mean_r_fit:+.4f} bounds_hit={bounds_hit} ===", flush=True)
    for nm, st, fv, sv in zip(PARAM_NAMES, X_START, x_cur, sig):
        print(f"  {nm:8s}: {st:.4f} -> {fv:.4f} ± {sv:.4f}", flush=True)

    summary = {
        "system": "BLG/SiC(0001) C 1s AB — Razado-Colambo et al., Sci. Rep. 8, 10190 (2018)",
        "setup": {
            "R_A": R_CLU, "lmax": LMAX, "KE_eV": KE_EV, "IMFP_A": IMFP, "thlum_deg": THLUM_DEG,
            "phi0_deg": PHI0_DEG, "d_SiC_buf_A": D_SIC_BUF, "mt_zero": "continuous",
            "rad_convention": "exact", "xc": "hl", "n_emitters": 4, "solver": "gpu_lu",
            "padded_shapes": [nat_top, nat_bot],
        },
        "names": PARAM_NAMES,
        "start": [float(v) for v in X_START],
        "converged": [float(v) for v in x_cur],
        "sigma_GN": [float(v) for v in sig],
        "bounds": [list(b) for b in BOUNDS],
        "bounds_hit": bounds_hit,
        "n_fev": n_fev,
        "start_metrics": {
            "mean_R_quad_01": float(np.mean([m["R_quad_01"] for m in met_start])),
            "mean_r": float(np.mean([m["r"] for m in met_start])),
            "per_angle": {f"{th:.1f}": m for th, m in zip(THETA_EXT, met_start)},
        },
        "fit_metrics": {
            "mean_R_quad_01": mean_R_fit,
            "mean_r": mean_r_fit,
            "per_angle": {f"{th:.1f}": m for th, m in zip(THETA_EXT, met_fit)},
        },
        "aa_ref_metrics": {
            "mean_R_quad_01": float(np.mean([m["R_quad_01"] for m in met_aa])),
            "mean_r": float(np.mean([m["r"] for m in met_aa])),
        },
        "history": history,
        "wall_total_s": round(time.perf_counter() - t0_all, 2),
    }
    (OUT / "e_real2_blg_ad.json").write_text(json.dumps(summary, indent=2))
    with open(OUT / "e_real2_blg_ad.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["theta_ext_deg", "phi_deg", "exp_01", "start_01", "fit_ab_01", "ref_aa_01"])
        for k, th in enumerate(THETA_EXT):
            for p_i, e_i, s_i, f_i, a_i in zip(
                phi_exp, Y_exp_01[k], norm01_np(M_f @ I_start[k]), norm01_np(M_f @ I_fit[k]), norm01_np(M_f @ I_aa_ref[k])
            ):
                w.writerow([f"{th:.1f}", f"{p_i:.2f}", f"{e_i:.6f}", f"{s_i:.6f}", f"{f_i:.6f}", f"{a_i:.6f}"])

    apply_publication_style(font_size=10.6, axes_linewidth=1.3)
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 8.2), gridspec_kw={"width_ratios": [1.55, 1.0]})
    step = 1.25
    offsets = [(4 - k) * step for k in range(5)]
    ax = axes[0]
    for k, th in enumerate(THETA_EXT):
        off = offsets[k]
        ax.plot(phi_exp, Y_exp_01[k] + off, "o", ms=2.3, color="#1f2937", alpha=0.82,
                label="Exp (Razado-Colambo 2018)" if k == 0 else None)
        ax.plot(phi_exp, norm01_np(M_f @ I_start[k]) + off, "--", lw=1.25, color="#9ca3af",
                label=f"Start (R={summary['start_metrics']['mean_R_quad_01']:.3f}, r={summary['start_metrics']['mean_r']:+.3f})" if k == 0 else None)
        ax.plot(phi_exp, norm01_np(M_f @ I_fit[k]) + off, "-", lw=2.0, color="#2563eb",
                label=f"AB AD fit (R={mean_R_fit:.3f}, r={mean_r_fit:+.3f})" if k == 0 else None)
        ax.plot(phi_exp, norm01_np(M_f @ I_aa_ref[k]) + off, ":", lw=1.5, color="#dc2626", alpha=0.8,
                label=f"AA fwd ref (R={summary['aa_ref_metrics']['mean_R_quad_01']:.3f}, r={summary['aa_ref_metrics']['mean_r']:+.3f})" if k == 0 else None)
        ax.text(277.5, off + 0.50, f"{th:.1f}°\nR={met_fit[k]['R_quad_01']:.3f}\nr={met_fit[k]['r']:+.2f}",
                va="center", fontsize=8.1, color="#111827")
    ax.set_title("(a) BLG/SiC(0001) AB Exact-AD Fit (5 traces, honest [0,1])", fontsize=11.0, fontweight="bold")
    ax.set_xlabel("Azimuth φ (deg)")
    ax.set_ylabel("Normalized intensity [0, 1] + offset")
    ax.set_xlim(88, 307)
    ax.set_ylim(-0.18, 4 * step + 2.30)
    ax.legend(loc="upper left", fontsize=8.1, frameon=True, framealpha=0.95)
    ax.grid(axis="x", ls=":", alpha=0.45)

    ax = axes[1]
    ax.plot([h["fev"] for h in history], [h["mean_R_quad_01"] for h in history],
            "o-", lw=2.1, ms=5.0, color="#2563eb", label="Mean R_quad_01 (5 traces)")
    ax.axhline(summary["aa_ref_metrics"]["mean_R_quad_01"], color="#dc2626", ls=":", lw=1.6,
               label=f"AA fwd ref R={summary['aa_ref_metrics']['mean_R_quad_01']:.3f}")
    ax.set_title("(b) L-BFGS-B Exact-AD Convergence", fontsize=11.0, fontweight="bold")
    ax.set_xlabel("Function+gradient evaluations")
    ax.set_ylabel("5-angle mean R_quad_01")
    ax.set_ylim(0.0, max(max(h["mean_R_quad_01"] for h in history) * 1.35, 0.12))
    ax.grid(ls=":", alpha=0.45)
    ax.legend(loc="upper right", fontsize=8.6, frameon=True, framealpha=0.95)
    txt = (
        f"Converged (AB, bounds_hit={bounds_hit}):\n"
        f"  d₂ = {x_cur[0]:.3f} ± {sig[0]:.3f} Å  (lit: 3.48±0.10)\n"
        f"  d₁ = {x_cur[1]:.3f} ± {sig[1]:.3f} Å  (lit: 3.24)\n"
        f"  V₀ = {x_cur[2]:.2f} ± {sig[2]:.2f} eV  (lit: 16.5)\n"
        f"  U  = {x_cur[3]:.4f} ± {sig[3]:.4f} Å²\n"
        f"  R  = {summary['start_metrics']['mean_R_quad_01']:.4f} → {mean_R_fit:.4f}\n"
        f"  r  = {summary['start_metrics']['mean_r']:+.4f} → {mean_r_fit:+.4f}"
    )
    ax.text(0.05, 0.06, txt, transform=ax.transAxes, fontsize=8.6, va="bottom",
            family="monospace", bbox=dict(boxstyle="round,pad=0.45", fc="#f8fafc", ec="#cbd5e1"))
    fig.suptitle(
        f"BLG/SiC(0001) C 1s Continuous AD Refinement  |  R=8 Å, lmax=8, HL mt_zero='continuous'  |  "
        f"wall={summary['wall_total_s']:.0f} s",
        fontsize=10.8, fontweight="bold", y=0.985,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.955])
    out_ad = OUT / "e_real2_blg_ad.png"
    fig.savefig(out_ad, dpi=220)
    plt.close(fig)

    out_str = render_structure_png(x_cur[0], sig[0], x_cur[1], sig[1], x_cur[2], sig[2], x_cur[3])
    print(f"Saved: {OUT / 'e_real2_blg_ad.json'}, {out_ad}, {out_str} (total {summary['wall_total_s']}s)", flush=True)


if __name__ == "__main__":
    main()
