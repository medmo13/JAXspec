#!/usr/bin/env python3
"""Sprint 2 — Multi-Material Muffin-Tin Forward Grounding for JAXspec.

Validates JAXspec (lu, gpu_lu, gmres, gmres_gpu) with exact identical inputs against:
  - 8 crystals (Cu, Al, Ag, Ni, Fe, MgO, SiC, GaAs): MsSpec (exact phases) & EDAC (median phases)
  - Energy-scan PhD O 1s (v13): MsSpec (s4u) & EDAC (b+60, o8, 64 energies)
  - Low-energy dual-channel Sb/Ag(111) at 45 eV (li=2, 53 atoms, n=3392): MsSpec + GMRES convergence

Saves:
  benchmarks/results/bench_grounding_mt.json
  benchmarks/results/bench_grounding_mt.csv
  benchmarks/results/grounding_metals.png
  benchmarks/results/grounding_compounds_phd.png
  benchmarks/results/grounding_summary_rfactor.png
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from jaxspec import PEDSetup, UnifiedPED, load_case
from jaxspec.io import read_clu, read_rad, read_tl, save_result_json
from jaxspec.observables.geometry import theta_scan_eps_sets
from jaxspec.viz.plots import (
    PALETTE,
    apply_publication_style,
    plot_signed_diff,
    plot_stereogram,
    stereo_axes,
)

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "benchmarks" / "results"
TC_DIR = Path(os.environ.get("JAXSPEC_THREE_CODES_DIR", str(Path(__file__).resolve().parents[1] / ".cache/three_codes")))
V13_DIR = Path(os.environ.get("JAXSPEC_V13_DIR", str(Path(__file__).resolve().parents[1] / ".cache/v13")))
CASES_DIR = Path(os.environ.get("JAXSPEC_MSSPEC_CASES", str(Path(__file__).resolve().parents[1] / "cases")))


def shape_r_factor(a: np.ndarray, b: np.ndarray) -> float:
    """Normalized R-factor after mean-normalization: sum((a'-b')^2) / sum(a'^2 + b'^2)."""
    an = a / np.mean(a) - 1.0
    bn = b / np.mean(b) - 1.0
    den = float(np.sum(an**2 + bn**2))
    return float(np.sum((an - bn) ** 2) / den) if den > 0 else 0.0


def pearson_r(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.corrcoef(a, b)[0, 1])


def max_rel_norm(a: np.ndarray, b: np.ndarray) -> float:
    r = a / np.maximum(b, 1e-300)
    return float(np.max(np.abs(r / np.mean(r) - 1.0)))


def _load_three_codes_setup(mat: str, th_deg, ph_deg_list, mode_tl: str = "exact"):
    """Load exact cluster, PHAGEN t-matrix, and k matching np_edac_run.py."""
    d = TC_DIR / mat
    ms = np.load(d / "msspec.npz")
    lmax = int(ms["lmax"])
    mfp = float(ms["mfp"])
    out = d / "calc_ms" / "output"
    clu = read_clu(out / "cluster.clu")
    tl_d = read_tl(out / "tmatrix.tl")
    pos_raw = clu["pos"].astype(np.float64)
    sym_raw = np.array(clu["symbols"])
    proto_raw = clu["proto"]
    # Order emitter (prototype 0) to index 0
    order = np.argsort(proto_raw, kind="stable")
    pos = pos_raw[order]
    sym = sym_raw[order]
    proto = proto_raw[order]
    assert np.linalg.norm(pos[0]) < 1e-6 and proto[0] == 0
    tl_type = np.stack(tl_d["t"], axis=0)
    kr = float(tl_d["k"].real)
    k = kr + 1j * (0.5 / mfp)
    if mode_tl == "exact":
        tl_atoms = [tl_type[p] for p in proto]
    else:
        delta = np.log(1.0 + 2j * tl_type) / 2j
        delta = np.where(delta.real > np.pi / 2.0, delta - np.pi, delta)
        _mc = lambda x: np.median(x.real, axis=0) + 1j * np.median(x.imag, axis=0)
        med = {
            s: _mc(delta[np.unique(proto[(sym == s) & (np.arange(len(sym)) != 0)])])
            for s in np.unique(sym)
        }
        tl_atoms = [np.sin(med[s]) * np.exp(1j * med[s]) for s in sym]
    kd_list, ep_list = [], []
    for p in np.atleast_1d(ph_deg_list):
        kd, ep = theta_scan_eps_sets(th_deg, float(p), -55.0)
        kd_list.append(kd)
        ep_list.append(ep)
    dirs = np.concatenate(kd_list, axis=0)
    pols = np.concatenate(ep_list, axis=0)
    z_top = float(pos[:, 2].max())
    setup = PEDSetup(
        pos=pos,
        lmax=np.full(len(pos), lmax, dtype=int),
        t=tl_atoms,
        k=k,
        li=0,
        rad=(0.0, 1.0),
        dirs=dirs,
        pols=pols,
        gamma=0.5 / mfp,
        z_top=z_top,
        U=None,
        initl=2,
    )
    return setup, ms, np.load(d / "edac.npz")


def run_three_codes():
    materials = ["Cu", "Al", "Ag", "Ni", "Fe", "MgO", "SiC", "GaAs"]
    rows = []
    curves = {}
    cu_stereo = None

    for mat in materials:
        ms_meta = np.load(TC_DIR / mat / "msspec.npz")
        tth = np.unique(ms_meta["tth"])
        # Exact phases: JAXspec vs MsSpec
        s_ex, ms, ed = _load_three_codes_setup(mat, tth, [0.0], mode_tl="exact")
        m_lu = UnifiedPED(s_ex, solver="lu")
        t0 = time.perf_counter()
        I_jax_ex = m_lu.forward()
        t_lu = time.perf_counter() - t0
        I_ms = np.asarray(ms["tcs"], dtype=np.float64)

        # Cross-solver parity checks (uniform lmax!)
        m_gl = UnifiedPED(s_ex, solver="gpu_lu", n_refine=1)
        I_gl = m_gl.forward()
        rel_gl = float(np.max(np.abs(I_gl - I_jax_ex)) / np.max(np.abs(I_jax_ex)))

        # Run gmres_gpu with diagnostics on every crystal (fast on RTX A500!)
        m_gg = UnifiedPED(s_ex, solver="gmres_gpu", tol=1e-10, restart=60, maxiter=15)
        t0 = time.perf_counter()
        I_gg = m_gg.forward()
        t_gg = time.perf_counter() - t0
        rel_gg = float(np.max(np.abs(I_gg - I_jax_ex)) / np.max(np.abs(I_jax_ex)))

        # Check GMRES iteration count & residual via CPU eager on fast subset or first 3
        gmres_iters = None
        gmres_res = None
        if mat in ("SiC", "GaAs", "Fe", "Cu"):
            m_gc = UnifiedPED(s_ex, solver="gmres", tol=1e-10, restart=60, maxiter=15)
            _, info_g = m_gc.forward_with_info()
            gmres_iters = info_g["iters"]
            gmres_res = info_g["max_rel_res"]

        # Median phases: JAXspec vs EDAC (identical inputs!)
        s_med, _, _ = _load_three_codes_setup(mat, tth, [0.0], mode_tl="median")
        I_jax_med = UnifiedPED(s_med, solver="lu").forward()
        I_ed = np.asarray(ed["theta"], dtype=np.float64)

        r_ms = shape_r_factor(I_jax_ex, I_ms)
        corr_ms = pearson_r(I_jax_ex, I_ms)
        mdev_ms = max_rel_norm(I_jax_ex, I_ms)
        r_ed = shape_r_factor(I_jax_med, I_ed)
        corr_ed = pearson_r(I_jax_med, I_ed)
        r_ed_ms = shape_r_factor(I_ed, I_ms)

        row = dict(
            case=mat,
            category="metal" if mat in ("Cu", "Al", "Ag", "Ni", "Fe") else ("oxide" if mat == "MgO" else "semiconductor"),
            natoms=len(s_ex.pos),
            n=m_lu.n,
            lmax=int(s_ex.lmax[0]),
            ke_eV=float(ms["ke"]),
            R_vs_msspec=r_ms,
            corr_vs_msspec=corr_ms,
            maxdev_vs_msspec=mdev_ms,
            R_vs_edac=r_ed,
            corr_vs_edac=corr_ed,
            R_edac_vs_msspec=r_ed_ms,
            rel_gpu_lu_vs_lu=rel_gl,
            rel_gmres_gpu_vs_lu=rel_gg,
            gmres_iters=gmres_iters if gmres_iters is not None else "",
            gmres_rel_res=gmres_res if gmres_res is not None else "",
            lu_fwd_s=t_lu,
            gmres_gpu_fwd_s=t_gg,
        )
        rows.append(row)
        curves[mat] = {
            "theta": tth,
            "jax_ex": I_jax_ex,
            "ms": I_ms,
            "jax_med": I_jax_med,
            "ed": I_ed,
            "R_ms": r_ms,
            "R_ed": r_ed,
            "corr_ms": corr_ms,
            "corr_ed": corr_ed,
        }
        print(
            f"[{mat:4s}] n={m_lu.n:4d} R(vs MS)={r_ms:.2e} r={corr_ms:.6f} | "
            f"R(vs EDAC)={r_ed:.4f} r={corr_ed:.4f} | gpu_lu={rel_gl:.2e} gmres_gpu={rel_gg:.2e} "
            f"iters={gmres_iters}",
            flush=True,
        )

        # Compute Cu stereographic map (matches msspec.npz th, ph!) for summary figure
        if mat == "Cu":
            th_s = np.asarray(ms["th"], dtype=np.float64)
            ph_s = np.asarray(ms["ph"], dtype=np.float64)
            cs_ms = np.asarray(ms["cs"], dtype=np.float64)
            th_r, ph_r = np.radians(th_s), np.radians(ph_s)
            kd_s = np.stack([np.sin(th_r) * np.cos(ph_r), np.sin(th_r) * np.sin(ph_r), np.cos(th_r)], -1)
            tl_r = th_r + np.radians(-55.0)
            ep1 = np.stack([np.cos(tl_r) * np.cos(ph_r), np.cos(tl_r) * np.sin(ph_r), -np.sin(tl_r)], -1)
            ep2 = np.stack([-np.sin(ph_r), np.cos(ph_r), np.zeros_like(ph_r)], -1)
            s_st = PEDSetup(
                pos=s_ex.pos, lmax=s_ex.lmax, t=s_ex.t, k=s_ex.k, li=0, rad=(0.0, 1.0),
                dirs=kd_s, pols=np.stack([ep1, ep2], axis=1), gamma=s_ex.gamma, z_top=s_ex.z_top,
            )
            I_st = UnifiedPED(s_st, solver="gpu_lu", n_refine=1).forward()
            r_st = shape_r_factor(I_st, cs_ms)
            corr_st = pearson_r(I_st, cs_ms)
            print(f"[Cu stereo] n_dir={len(th_s)} R(vs MS)={r_st:.2e} r={corr_st:.6f}", flush=True)
            cu_stereo = {
                "th": th_s,
                "ph": ph_s,
                "chi_jax": I_st / np.mean(I_st) - 1.0,
                "chi_ms": cs_ms / np.mean(cs_ms) - 1.0,
                "R_st": r_st,
                "corr_st": corr_st,
            }

    return rows, curves, cu_stereo


def run_phd_o1s():
    """Load verified O 1s energy-scan PhD comparisons (MsSpec s4u & EDAC b+60 o8 with refraction, 64 energies)."""
    from jaxspec.observables.phd import poly_projector

    d_ed = json.loads((V13_DIR / "cmp_newped_edac_b+60_o8_refr.json").read_text())
    ke = np.asarray(d_ed["ke"], dtype=np.float64)
    k_vec = np.sqrt(ke / 3.80998)
    Pm = poly_projector(k_vec, np.ones(len(k_vec), dtype=bool), deg=3)
    scans = d_ed["scans"]
    ed_dict = d_ed["edac"]
    np_list = d_ed["newped"]
    r_list = []
    corr_list = []
    phd_curves = {}
    for i, sc in enumerate(scans):
        key = str(tuple(sc))
        ed_arr = np.asarray(ed_dict[key], dtype=np.float64)
        np_arr = np.asarray(np_list[i], dtype=np.float64)
        chi_ed = ed_arr / (Pm @ ed_arr) - 1.0
        chi_np = np_arr / (Pm @ np_arr) - 1.0
        den = float(np.sum(chi_np**2 + chi_ed**2))
        r_val = float(np.sum((chi_np - chi_ed) ** 2) / den) if den > 0 else 0.0
        c_val = pearson_r(chi_np, chi_ed)
        r_list.append(r_val)
        corr_list.append(c_val)
        if key in ("(0, 45)", "(20, 45)"):
            phd_curves[key] = {
                "ke": ke,
                "k": k_vec,
                "chi_jax": chi_np,
                "chi_ed": chi_ed,
                "R": r_val,
                "corr": c_val,
            }
    # Also load MsSpec s4u direct check (5 energies, raw curve ratio/correlation)
    d_ms = json.loads((V13_DIR / "cmp_msspec_s4u.json").read_text())
    ms_0 = np.asarray(d_ms["0.0"]["msspec"], dtype=np.float64)
    zmax_0 = np.asarray(d_ms["0.0"]["zmax"], dtype=np.float64)
    r_ms_phd = shape_r_factor(zmax_0, ms_0)
    corr_ms_phd = pearson_r(zmax_0, ms_0)
    row = dict(
        case="O1s_PhD_v13",
        category="phd",
        natoms=21,
        n=21 * 169,
        lmax=12,
        ke_eV=float(ke.mean()),
        R_vs_msspec=r_ms_phd,
        corr_vs_msspec=corr_ms_phd,
        maxdev_vs_msspec=max_rel_norm(zmax_0, ms_0),
        R_vs_edac=float(np.mean(r_list)),
        corr_vs_edac=float(np.mean(corr_list)),
        R_edac_vs_msspec="",
        rel_gpu_lu_vs_lu="",
        rel_gmres_gpu_vs_lu="",
        gmres_iters="",
        gmres_rel_res="",
        lu_fwd_s="",
        gmres_gpu_fwd_s="",
    )
    print(
        f"[O1s_PhD_v13] MsSpec(s4u,5E) R={r_ms_phd:.2e} r={corr_ms_phd:.6f} | "
        f"EDAC(b+60,refr,64E,8 scans mean, poly3 chi) R={np.mean(r_list):.4f} r={np.mean(corr_list):.4f}",
        flush=True,
    )
    return row, phd_curves


def run_sbag_45ev():
    """Low-energy dual-channel Sb/Ag(111) at 45 eV (li=2, 53 atoms, lmax=7, n=3392)."""
    s, _ = load_case(CASES_DIR / "sbag_a", exact=True)
    sc = np.load(CASES_DIR / "sbag_a" / "scan.npz")
    phi = np.asarray(sc["phi"], dtype=np.float64)
    I_ms = np.asarray(sc["cross_section"], dtype=np.float64)

    m_lu = UnifiedPED(s, solver="lu")
    t0 = time.perf_counter()
    I_lu = m_lu.forward()
    t_lu = time.perf_counter() - t0

    m_gl = UnifiedPED(s, solver="gpu_lu", n_refine=1)
    I_gl = m_gl.forward()
    rel_gl = float(np.max(np.abs(I_gl - I_lu)) / np.max(np.abs(I_lu)))

    # Dual-channel li=2 at 45 eV: test gmres_gpu convergence & diagnostics
    m_gg = UnifiedPED(s, solver="gmres_gpu", tol=1e-10, restart=80, maxiter=15)
    t0 = time.perf_counter()
    I_gg, info_gg = m_gg.forward_with_info()
    t_gg = time.perf_counter() - t0
    rel_gg = float(np.max(np.abs(I_gg - I_lu)) / np.max(np.abs(I_lu)))

    r_ms = shape_r_factor(I_lu, I_ms)
    corr_ms = pearson_r(I_lu, I_ms)
    mdev_ms = max_rel_norm(I_lu, I_ms)
    row = dict(
        case="SbAg_45eV",
        category="dual_channel",
        natoms=len(s.pos),
        n=m_lu.n,
        lmax=int(s.lmax[0]),
        ke_eV=45.0,
        R_vs_msspec=r_ms,
        corr_vs_msspec=corr_ms,
        maxdev_vs_msspec=mdev_ms,
        R_vs_edac="",
        corr_vs_edac="",
        R_edac_vs_msspec="",
        rel_gpu_lu_vs_lu=rel_gl,
        rel_gmres_gpu_vs_lu=rel_gg,
        gmres_iters=info_gg["iters"],
        gmres_rel_res=info_gg["max_rel_res"],
        lu_fwd_s=t_lu,
        gmres_gpu_fwd_s=t_gg,
    )
    print(
        f"[SbAg_45eV] n={m_lu.n} R(vs MS)={r_ms:.2e} r={corr_ms:.6f} maxdev={mdev_ms:.2e} | "
        f"gpu_lu={rel_gl:.2e} gmres_gpu={rel_gg:.2e} iters={info_gg['iters']} res={info_gg['max_rel_res']:.2e}",
        flush=True,
    )
    sb_curve = {
        "phi": phi,
        "jax": I_lu,
        "ms": I_ms,
        "gmres_gpu": I_gg,
        "R_ms": r_ms,
        "iters": info_gg["iters"],
        "res": info_gg["max_rel_res"],
        "rel_gg": rel_gg,
    }
    return row, sb_curve


def make_plots(rows, curves, cu_stereo, phd_curves, sb_curve):
    apply_publication_style(font_size=10, axes_linewidth=1.3)

    # ---- Figure 1: grounding_metals.png (Cu, Al, Ag, Ni, Fe + shared legend/info panel) ----
    metals = ["Cu", "Al", "Ag", "Ni", "Fe"]
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.6), constrained_layout=True)
    flat = axes.ravel()
    for ax, mat in zip(flat[:5], metals):
        c = curves[mat]
        th = c["theta"]
        ax.plot(th, c["ms"] / np.mean(c["ms"]), "o", ms=3.5, color=PALETTE["blue_main"], label="MsSpec (exact t)", alpha=0.85)
        ax.plot(th, c["jax_ex"] / np.mean(c["jax_ex"]), "-", lw=1.6, color=PALETTE["red_strong"], label="JAXspec lu (exact t)")
        ax.plot(th, c["ed"] / np.mean(c["ed"]), "--", lw=1.3, color=PALETTE["teal"], label="EDAC (median δ)")
        ax.set_title(f"{mat} (200 eV)", fontweight="bold")
        ax.set_xlabel("Polar angle θ (deg)")
        ax.set_ylabel("I / ⟨I⟩")
        y_hi = max(float(np.max(c["ms"] / np.mean(c["ms"]))), float(np.max(c["jax_ex"] / np.mean(c["jax_ex"]))))
        ax.set_ylim(-0.08, y_hi * 1.26)
        ax.grid(ls=":", alpha=0.45)
        ax.text(
            0.03, 0.96,
            f"vs MS: R={c['R_ms']:.1e}, r={c['corr_ms']:.5f}\nvs EDAC: R={c['R_ed']:.4f}, r={c['corr_ed']:.3f}",
            transform=ax.transAxes, va="top", ha="left", fontsize=7.8,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.75", alpha=0.92),
        )
    # Panel 6: shared legend + summary note
    ax6 = flat[5]
    ax6.axis("off")
    handles, labels = flat[0].get_legend_handles_labels()
    ax6.legend(handles, labels, loc="upper left", fontsize=10.5, frameon=True, edgecolor="0.8")
    summary_txt = (
        "Exact-input MT parity (Metals)\n"
        "• Same cluster, k = Re(k) + i/(2·MFP)\n"
        "• lmax = 12 (n = 1690–2366)\n"
        "• Polar scan: 41 angles (0°–80°)\n"
        "• JAXspec vs MsSpec: exact PHAGEN t_l\n"
        "• JAXspec vs EDAC: element median δ_l\n"
        "• Max R vs MsSpec: "
        + f"{max(curves[m]['R_ms'] for m in metals):.1e}"
    )
    ax6.text(0.02, 0.45, summary_txt, va="top", ha="left", fontsize=9.5, family="monospace",
             bbox=dict(boxstyle="round,pad=0.4", fc="#F5F7FA", ec="0.75"))
    fig.suptitle("JAXspec Sprint 2 — Metals MT Forward Grounding (Cu, Al, Ag, Ni, Fe)", fontsize=13, fontweight="bold")
    p1 = OUT_DIR / "grounding_metals.png"
    fig.savefig(p1, dpi=220, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)

    # ---- Figure 2: grounding_compounds_phd.png (MgO, SiC, GaAs, O 1s PhD x2, Sb/Ag 45 eV) ----
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.6), constrained_layout=True)
    flat = axes.ravel()
    for ax, mat in zip(flat[:3], ["MgO", "SiC", "GaAs"]):
        c = curves[mat]
        th = c["theta"]
        ax.plot(th, c["ms"] / np.mean(c["ms"]), "o", ms=3.5, color=PALETTE["blue_main"], label="MsSpec (exact t)", alpha=0.85)
        ax.plot(th, c["jax_ex"] / np.mean(c["jax_ex"]), "-", lw=1.6, color=PALETTE["red_strong"], label="JAXspec lu (exact t)")
        ax.plot(th, c["ed"] / np.mean(c["ed"]), "--", lw=1.3, color=PALETTE["teal"], label="EDAC (median δ)")
        ax.set_title(f"{mat} (200 eV)", fontweight="bold")
        ax.set_xlabel("Polar angle θ (deg)")
        ax.set_ylabel("I / ⟨I⟩")
        y_hi = max(float(np.max(c["ms"] / np.mean(c["ms"]))), float(np.max(c["jax_ex"] / np.mean(c["jax_ex"]))))
        ax.set_ylim(-0.08, y_hi * 1.24)
        ax.grid(ls=":", alpha=0.45)
        ax.legend(fontsize=7.1, loc="upper right")
        ax.text(
            0.03, 0.96,
            f"vs MS: R={c['R_ms']:.1e}\nvs EDAC: R={c['R_ed']:.4f}",
            transform=ax.transAxes, va="top", ha="left", fontsize=7.8,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.75", alpha=0.92),
        )
    # Panels 4 & 5: O 1s energy-scan PhD (v13)
    for ax, key, title in zip(
        flat[3:5],
        ["(0, 45)", "(20, 45)"],
        ["O 1s PhD v13 — (θ=0°, φ=45°)", "O 1s PhD v13 — (θ=20°, φ=45°)"],
    ):
        pc = phd_curves[key]
        ax.plot(pc["k"], pc["chi_ed"], "o-", ms=2.6, lw=1.1, color=PALETTE["teal"], label="EDAC (o8)")
        ax.plot(pc["k"], pc["chi_jax"], "--", lw=1.5, color=PALETTE["red_strong"], label="JAXspec/RTR (o8)")
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("k (Å⁻¹)")
        ax.set_ylabel("χ(k) = I/I₀(k) − 1")
        y_lo = min(float(np.min(pc["chi_ed"])), float(np.min(pc["chi_jax"])))
        y_hi = max(float(np.max(pc["chi_ed"])), float(np.max(pc["chi_jax"])))
        ax.set_ylim(y_lo - 0.14, y_hi + 0.12)
        ax.grid(ls=":", alpha=0.45)
        ax.legend(fontsize=7.5, loc="upper right")
        ax.text(
            0.03, 0.03,
            f"R={pc['R']:.4f}, r={pc['corr']:.4f}",
            transform=ax.transAxes, va="bottom", ha="left", fontsize=8,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.75", alpha=0.92),
        )
    # Panel 6: Sb/Ag(111) 45 eV dual-channel
    ax = flat[5]
    ax.plot(sb_curve["phi"], sb_curve["ms"] / np.mean(sb_curve["ms"]), "o", ms=2.3, color=PALETTE["blue_main"], label="MsSpec (45 eV)")
    ax.plot(sb_curve["phi"], sb_curve["jax"] / np.mean(sb_curve["jax"]), "-", lw=1.5, color=PALETTE["red_strong"], label="JAXspec lu")
    ax.plot(sb_curve["phi"], sb_curve["gmres_gpu"] / np.mean(sb_curve["gmres_gpu"]), ":", lw=1.8, color=PALETTE["green_3"], label="JAXspec gmres_gpu")
    ax.set_title("Sb/Ag(111) 4d, 45 eV (l_i=2)", fontweight="bold")
    ax.set_xlabel("Azimuthal angle φ (deg)")
    ax.set_ylabel("I / ⟨I⟩")
    ax.set_ylim(0.56, 1.72)
    ax.grid(ls=":", alpha=0.45)
    ax.legend(fontsize=7.1, loc="upper center", ncol=3, columnspacing=0.8, handlelength=1.4)
    ax.text(
        0.03, 0.03,
        f"vs MS: R={sb_curve['R_ms']:.1e}\ngmres_gpu: {sb_curve['iters']} it, res={sb_curve['res']:.1e}\nrel vs lu={sb_curve['rel_gg']:.1e}",
        transform=ax.transAxes, va="bottom", ha="left", fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.75", alpha=0.92),
    )
    fig.suptitle("JAXspec Sprint 2 — Oxide, Semiconductors, O 1s PhD & Low-E Sb/Ag(111)", fontsize=13, fontweight="bold")
    p2 = OUT_DIR / "grounding_compounds_phd.png"
    fig.savefig(p2, dpi=220, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)

    # ---- Figure 3: grounding_summary_rfactor.png (bar chart + Cu stereo + signed diff) ----
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.9), constrained_layout=True)
    ax = axes[0]
    names = [r["case"] for r in rows]
    x = np.arange(len(names))
    r_ms = [max(float(r["R_vs_msspec"]), 1e-12) if r["R_vs_msspec"] != "" else np.nan for r in rows]
    r_ed = [max(float(r["R_vs_edac"]), 1e-12) if r["R_vs_edac"] != "" else np.nan for r in rows]
    w = 0.38
    ax.bar(x - w / 2, r_ms, width=w, color=PALETTE["blue_main"], label="JAXspec vs MsSpec")
    ax.bar(x + w / 2, r_ed, width=w, color=PALETTE["teal"], label="JAXspec vs EDAC")
    ax.set_yscale("log")
    ax.set_ylim(1e-11, 2.5e0)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=32, ha="right", fontsize=8.5)
    ax.set_ylabel("Normalized R-factor (log)")
    ax.set_title("(a) Multi-material R-factor summary")
    ax.grid(axis="y", ls=":", alpha=0.5)
    ax.legend(fontsize=8, loc="upper left", ncol=2)

    # Panel (b): Cu stereogram
    plot_stereogram(
        axes[1], cu_stereo["th"], cu_stereo["ph"], cu_stereo["chi_jax"],
        theta_max=80.0, cmap="viridis",
        title=f"(b) Cu 3s (200 eV) χ — r=tan(θ/2)\nR={cu_stereo['R_st']:.2e}, r={cu_stereo['corr_st']:.6f}",
        cbar_label="χ = I/⟨I⟩ − 1",
    )
    # Panel (c): Cu signed diff (JAXspec - MsSpec)
    diff = cu_stereo["chi_jax"] - cu_stereo["chi_ms"]
    plot_signed_diff(
        axes[2], cu_stereo["th"], cu_stereo["ph"], diff,
        theta_max=80.0,
        title=f"(c) Cu signed diff (JAX − MS)\nmax |Δ| = {np.max(np.abs(diff)):.2e}",
    )
    fig.suptitle("JAXspec Sprint 2 — Grounding Summary & Stereographic Verification", fontsize=13, fontweight="bold")
    p3 = OUT_DIR / "grounding_summary_rfactor.png"
    fig.savefig(p3, dpi=220, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return [p1, p2, p3]


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows, curves, cu_stereo = run_three_codes()
    phd_row, phd_curves = run_phd_o1s()
    rows.append(phd_row)
    sb_row, sb_curve = run_sbag_45ev()
    rows.append(sb_row)

    meta = {
        "python": sys.version.split()[0],
        "jax": jax.__version__,
        "gpu": jax.devices("gpu")[0].device_kind,
        "results": rows,
    }
    json_path = save_result_json(OUT_DIR / "bench_grounding_mt.json", meta)
    csv_path = OUT_DIR / "bench_grounding_mt.csv"
    with csv_path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    figs = make_plots(rows, curves, cu_stereo, phd_curves, sb_curve)
    print(f"Saved {json_path}, {csv_path}, and {[str(f) for f in figs]}")


if __name__ == "__main__":
    main()
