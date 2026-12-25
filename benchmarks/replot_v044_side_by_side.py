#!/usr/bin/env python3
"""Standalone v0.4.4 side-by-side re-renderer for Sn/Au(111) and Fe3O4(001).

Reads already-verified v0.4.2 JSON outputs, runs ONLY the minimal forward evaluations
needed to reconstruct the exact stereogram grids (ZERO re-optimization), and saves
publication-grade 2x4 side-by-side figures showing:
  - Experimental data alongside 1 (Init) and 3 (Optimized) fits on the top row
  - Color-coded atomic cluster (bulk/substrate muted slate, magenta emitter, initial
    ghost markers -> converged positions with shift arrows) directly beside the data
  - Numbered 1 -> 2 -> 3 optimization trajectory including the outer T(V0) refresh.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.lines import Line2D
import numpy as np

from jaxspec.observables import (
    gaussian_angular_broaden,
    snell_refract_jax,
    subtract_linear_polar_bg_jax,
    sym_c4v_jax,
)
from jaxspec.physics.potential import BOHR

import benchmarks.bench_e_highp_snau111_buckling as sn
import benchmarks.bench_e_highp_fe3o4_tomography as fe

jax.config.update("jax_enable_x64", True)
OUT_DIR = ROOT / "benchmarks" / "results"


def _badge(ax, text: str, x: float, y: float, color: str = "#1f4e79", fontsize: float = 7.4):
    ax.text(
        x, y, text, transform=ax.transAxes, ha="center", va="center",
        fontsize=fontsize, fontweight="bold", color="white",
        bbox=dict(boxstyle="circle,pad=0.22", facecolor=color, edgecolor="white", lw=0.8),
        zorder=8,
    )


def replot_snau():
    t0 = time.perf_counter()
    d = json.loads((OUT_DIR / "e_highp_snau111_buckling.json").read_text())
    syms_all, pos_all, ems_ms = sn.parse_0039_ms(sn.CACHE_DIR / "best" / "0039.ms")
    pick = [int(np.argmin(np.linalg.norm(pos_all - ep, axis=1))) for ep in ems_ms]
    z_world_init = np.array([float(pos_all[i, 2]) for i in pick])
    exp_full = np.loadtxt(sn.DATA_DIR / "expdata_Sn4d.a2d")

    th_idx = np.arange(0, 34, 3)
    ph_idx = np.arange(0, 200, 5)
    ths_fit = 2.0 + 2.0 * th_idx
    phs_fit = 1.8 * ph_idx
    exp_s = exp_full[np.ix_(th_idx, ph_idx)]

    x_fit = np.array([d["params_fit"][nm] for nm in sn.PARAM_NAMES], dtype=np.float64)
    sigma = np.array([d["params_sigma"][nm] for nm in sn.PARAM_NAMES], dtype=np.float64)
    v0_fit = float(x_fit[-2])
    u_fit = float(x_fit[-1])

    def eval_at(v0_phase, xv):
        t_sn, t_au, rad, k_int, _, _, vc = sn.compute_snau_phases(
            syms_all, pos_all, pick[2], v0_phase, sn.LMAX_FULL, relativistic=True
        )
        clus = sn.build_em_clusters(
            syms_all, pos_all, pick, sn.R_FULL, sn.LMAX_FULL, t_sn, t_au, rad, k_int,
            ths_fit, phs_fit, v0_phase, vc,
        )
        I_tot = np.zeros_like(exp_s)
        for c in clus:
            k = c["k"]
            xk = xv[4 * k : 4 * (k + 1)]
            pos = c["pos"] + np.einsum("p,pjc->jc", xk, c["B_loc"])
            u_arr = np.full(c["nat"], float(xv[-1]), dtype=float)
            u_arr[0] = 0.0
            with jax.default_device(c["dev"]):
                I_tot += np.asarray(
                    c["fwd_jit"](jnp.asarray(pos), jnp.asarray(float(xv[-2])), jnp.asarray(u_arr)), float
                ).reshape(exp_s.shape)
        sn.free_clusters(clus)
        mu = np.maximum(I_tot.mean(axis=1, keepdims=True), 1e-300)
        return sn.sym_c3v((I_tot - mu) / mu, phs_fit)

    chi_sr0 = eval_at(sn.V0_INIT, sn.X_INIT)
    # Match outer T(V0) refresh phase shift (opt 16 refreshed at V0=11.54 eV, polished to 10.59 eV)
    chi_fit = eval_at(11.54, x_fit)
    m_sr0 = sn.r_quad_metrics(exp_s, chi_sr0)
    m_fit = sn.r_quad_metrics(exp_s, chi_fit)
    print(f"[Sn/Au] Init R_sc={m_sr0['R_quad_sc']:.4f} (json {d['metrics']['sr_init_r9']['R_quad_sc']:.4f}) | "
          f"Fit R_sc={m_fit['R_quad_sc']:.4f} (json {d['metrics']['sr_p30_r9']['R_quad_sc']:.4f}) | "
          f"dt={time.perf_counter()-t0:.1f}s", flush=True)
    assert abs(m_sr0["R_quad_sc"] - d["metrics"]["sr_init_r9"]["R_quad_sc"]) < 2e-3
    assert abs(m_fit["R_quad_sc"] - d["metrics"]["sr_p30_r9"]["R_quad_sc"]) < 2e-3

    # Metrics from verified JSON (for labels)
    m_nr0 = d["metrics"]["nr_init_r9"]
    m_tr = d["metrics"]["cv_fit_train"]
    m_va = d["metrics"]["cv_fit_val"]
    m_iva = d["metrics"]["cv_init_val"]
    bw = d["buckling_wave"]
    dz_sn = np.array(bw["dz_Sn_A"], float)
    dz_sn_sd = np.array(bw["dz_Sn_sigma_A"], float)
    z_sn_fit = np.array(bw["z_Sn_fit_A"], float)
    dz_au1 = np.array(bw["dz_Au1_A"], float)
    dz_au1_sd = np.array(bw["dz_Au1_sigma_A"], float)
    dr_au1 = np.array(bw["dr_Au1_A"], float)
    ev28 = np.array(d["fisher_28d"]["eigvals"], float)
    rank28 = int(d["fisher_28d"]["eff_rank_1e3"])
    hist = d["history"]

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.0, "axes.spines.top": False, "axes.spines.right": False, "mathtext.fontset": "dejavusans"})
    ths_exp = 2.0 + 2.0 * np.arange(34)
    phs_exp = 1.8 * np.arange(200)
    th_e, ph_e, g_exp = sn.upsample_polar_with_center(exp_full[:34, :], ths_exp, phs_exp)
    th_j, ph_j, g_init = sn.upsample_polar_with_center(chi_sr0, ths_fit, phs_fit)
    _, _, g_fit = sn.upsample_polar_with_center(chi_fit, ths_fit, phs_fit)
    r_max = np.tan(np.radians(68.0 / 2.0))

    fig = plt.figure(figsize=(17.2, 8.6), constrained_layout=True)
    gs = fig.add_gridspec(2, 4, height_ratios=[1.10, 0.94], width_ratios=[1.0, 1.0, 1.0, 1.28])

    stereo_panels = [
        (0, "Experiment (Sn 4d, 211.7 eV)\nHochhaus 2025, CC BY 4.0", th_e, ph_e, g_exp, None),
        (1, f"Initial model (SR, $R=9$ Å)\n$R_{{\\mathrm{{sc}}}}={d['metrics']['sr_init_r9']['R_quad_sc']:.3f}$, $r={m_sr0['r']:+.3f}$ (NR: {m_nr0['R_quad_sc']:.3f})", th_j, ph_j, g_init, ("1", "#6b7280")),
        (2, f"Refined fit (SR, $P=30$)\ntrain={m_tr['R_quad_sc']:.3f} | val={m_va['R_quad_sc']:.3f} ($r={m_fit['r']:+.3f}$)", th_j, ph_j, g_fit, ("3", "#d95f02")),
    ]
    for col, title, th_h, ph_h, g_h, badge in stereo_panels:
        ax = fig.add_subplot(gs[0, col])
        tg, pg = np.meshgrid(th_h, ph_h, indexing="ij")
        rr = np.tan(np.radians(tg / 2.0))
        pm = ax.pcolormesh(rr * np.cos(np.radians(pg)), rr * np.sin(np.radians(pg)), g_h, shading="gouraud", cmap="viridis", vmin=-0.12, vmax=0.35, rasterized=True)
        for deg in [15, 30, 45, 60]:
            rd = np.tan(np.radians(deg / 2.0))
            ax.add_patch(plt.Circle((0, 0), rd, fill=False, color="white", lw=0.55, ls="--", alpha=0.58))
            if deg in (30, 60):
                ax.text(rd * 0.74, rd * 0.67, f"{deg}°", color="white", fontsize=6.8, fontweight="bold")
        ax.add_patch(plt.Circle((0, 0), r_max, fill=False, color="#222222", lw=1.0))
        ax.set_xlim(-r_max - 0.04, r_max + 0.04); ax.set_ylim(-r_max - 0.04, r_max + 0.04)
        ax.set_aspect("equal"); ax.axis("off"); ax.set_title(title, fontsize=9.2, fontweight="bold", pad=8)
        if badge is not None:
            _badge(ax, badge[0], 0.11, 0.91, badge[1], fontsize=8.0)
    cb = fig.colorbar(pm, ax=fig.axes[:3], shrink=0.78, pad=0.015)
    cb.set_label(r"Anisotropy $\chi(\theta, \varphi)$")

    # Top-right: Color-coded Au2Sn Rec(26 x sqrt(3)) slab side view (1 -> 3 shift arrows!)
    ax_cl = fig.add_subplot(gs[0, 3])
    slab = (pos_all[:, 1] >= 14.0) & (pos_all[:, 1] <= 21.0) & (pos_all[:, 0] >= 0.0) & (pos_all[:, 0] <= 84.0)
    p_sl, s_sl = pos_all[slab], syms_all[slab]
    z0_mean = float(z_world_init.mean())
    is_bulk_au = (s_sl == "Au") & (p_sl[:, 2] < 12.6)
    is_surf_au = (s_sl == "Au") & (p_sl[:, 2] >= 12.6)
    is_sn = (s_sl == "Sn")
    ax_cl.scatter(p_sl[is_bulk_au, 0], p_sl[is_bulk_au, 2] - z0_mean, s=46, c="#64748b", alpha=0.75, edgecolors="#334155", lw=0.4, zorder=1, label="Bulk Au (sub.)")
    ax_cl.scatter(p_sl[is_surf_au, 0], p_sl[is_surf_au, 2] - z0_mean, s=56, c="#eab308", alpha=0.88, edgecolors="#854d0e", lw=0.45, zorder=2, label="Top Au")
    ax_cl.scatter(p_sl[is_sn, 0], p_sl[is_sn, 2] - z0_mean, s=48, c="#f9a8d4", alpha=0.82, edgecolors="#9d174d", lw=0.4, zorder=3, label="Sn (other)")

    ex = np.array([pos_all[i, 0] for i in pick])
    ez0 = z_world_init - z0_mean
    # Exaggerate Δz by ×4 purely for shift arrows & converged markers, stated clearly in title & badge
    exag = 4.0
    ez_vis = ez0 + exag * dz_sn
    order = np.argsort(ex)
    ax_cl.plot(ex[order], ez0[order], ":", color="#6b7280", lw=1.2, zorder=4)
    ax_cl.plot(ex[order], ez_vis[order], "-", color="#c026d3", lw=1.5, alpha=0.85, zorder=4)
    ax_cl.scatter(ex, ez0, s=78, facecolors="none", edgecolors="#4b5563", lw=1.3, zorder=5, label="1: Init Sn")
    ax_cl.scatter(ex, ez_vis, s=110, c="#d946ef", edgecolors="#4a044e", lw=0.9, zorder=6, label="3: Fit Sn (Δz×4)")
    for k in range(len(pick)):
        if abs(dz_sn[k]) > 0.04:
            ax_cl.annotate("", xy=(ex[k], ez_vis[k]), xytext=(ex[k], ez0[k]),
                           arrowprops=dict(arrowstyle="-|>,head_width=0.18,head_length=0.25", color="#1f4e79", lw=1.15), zorder=5)
        y_off = 0.30 if dz_sn[k] >= 0 else -0.44
        ax_cl.text(ex[k], ez_vis[k] + y_off, f"e{k+1}", ha="center", va="center", fontsize=6.8, fontweight="bold", color="#701a75")
    ax_cl.text(0.03, 0.27, f"Δz span: {z_sn_fit.max()-z_sn_fit.min():.2f} Å  (shifts ×4)", transform=ax_cl.transAxes,
               fontsize=7.0, color="#1f2937", bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#cbd5e1", alpha=0.92))
    ax_cl.set_xlim(-1.0, 84.5); ax_cl.set_ylim(-5.6, 2.05)
    ax_cl.set_xlabel(r"Moiré axis $x$ [Å] ($\mathrm{Rec}(26\times\sqrt{3})$)"); ax_cl.set_ylabel(r"$z - \langle z_0 \rangle$ [Å]")
    ax_cl.set_title("(d) Relaxed Au$_2$Sn slab (side view)", fontsize=9.2, fontweight="bold", pad=8)
    ax_cl.grid(alpha=0.22, ls="--")
    ax_cl.legend(ncol=3, fontsize=6.3, loc="lower center", framealpha=0.94, handletextpad=0.35, columnspacing=0.7)

    # Bottom row
    sites = np.arange(1, 8)
    ax0 = fig.add_subplot(gs[1, 0])
    ax0.plot(sites, z_world_init - z0_mean, "o:", color="#6b7280", lw=1.4, label="1: Initial model")
    ax0.errorbar(sites, z_sn_fit - z0_mean, yerr=dz_sn_sd, fmt="s-", color="#d95f02", lw=2.0, capsize=3.5, label=r"3: Refined fit ($\pm 1\sigma$)")
    ax0.set_xticks(sites); ax0.set_xlabel("Inequivalent Sn emitter site (1–7)"); ax0.set_ylabel(r"$z_{\mathrm{Sn}} - \langle z_0 \rangle$ [Å]")
    ax0.set_title("(e) Sn buckling profile", fontweight="bold", pad=6); ax0.grid(alpha=0.28, ls="--"); ax0.legend(fontsize=7.8)

    ax1 = fig.add_subplot(gs[1, 1])
    ax1.errorbar(sites - 0.08, dz_au1, yerr=dz_au1_sd, fmt="o-", color="#1b9e77", lw=1.9, capsize=3.2, label=r"$\Delta z_{\mathrm{Au}_1}$")
    ax1.plot(sites + 0.08, dr_au1, "^--", color="#7570b3", lw=1.6, label=r"$\Delta r_{\mathrm{Au}_1}$")
    ax1.axhline(0.0, color="#333333", lw=0.8); ax1.set_xticks(sites)
    ax1.set_xlabel("Inequivalent Sn emitter site (1–7)"); ax1.set_ylabel("First-shell Au relaxation [Å]")
    ax1.set_title("(f) First-shell Au relaxation", fontweight="bold", pad=6); ax1.grid(alpha=0.28, ls="--"); ax1.legend(fontsize=7.8)

    ax2 = fig.add_subplot(gs[1, 2])
    ax2.plot(np.arange(1, len(ev28) + 1), np.log10(ev28), "o-", color="#1f4e79", lw=1.8, ms=4.2)
    ax2.axhline(np.log10(1e-3 * ev28[0]), color="crimson", ls="--", lw=1.1, label=f"Eff. rank = {rank28}/28")
    ax2.set_xlabel(r"Fisher eigenmode index $k$"); ax2.set_ylabel(r"$\log_{10}(\lambda_k)$ [Å$^{-2}$]")
    ax2.set_title("(g) Structural Fisher spectrum", fontweight="bold", pad=6); ax2.grid(alpha=0.28, ls="--"); ax2.legend(fontsize=7.8)

    ax3 = fig.add_subplot(gs[1, 3])
    evs = np.arange(len(hist))
    rtr = np.array([h["R_train_raw"] for h in hist], float)
    ax3.plot(evs, rtr, "o-", color="#1f4e79", lw=1.9, ms=4.0, label=r"Train $R_{\mathrm{raw}}$")
    ax3.axvline(17, color="#d97706", ls="--", lw=1.2, label=r"2: $T(V_0=11.54\,\mathrm{eV})$ refresh")
    ax3.scatter([0, 17, len(hist) - 1], [rtr[0], rtr[17], rtr[-1]], s=[85, 85, 95],
                c=["#6b7280", "#d97706", "#d95f02"], edgecolors="k", lw=0.7, zorder=5)
    for idx, num, col, dy in [(0, "1", "#6b7280", 0.032), (17, "2", "#d97706", 0.040), (len(hist) - 1, "3", "#d95f02", 0.040)]:
        ax3.text(idx, rtr[idx] + dy, num, ha="center", va="center", fontsize=7.6, fontweight="bold", color="white",
                 bbox=dict(boxstyle="circle,pad=0.20", facecolor=col, edgecolor="white", lw=0.7), zorder=7)
    ax3.text(0.54, 0.72, f"$V_0$: 15.7 → {v0_fit:.2f}±{sigma[-2]:.2f} eV\n$U$: {u_fit:.4f}±{sigma[-1]:.4f} Å²\nAll parameters interior",
             transform=ax3.transAxes, fontsize=7.5, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cbd5e1", alpha=0.92))
    ax3.set_xlabel("Iteration"); ax3.set_ylabel(r"Training $R_{\mathrm{raw}}$")
    ax3.set_title("(h) Misfit trajectory", fontweight="bold", pad=6); ax3.grid(alpha=0.28, ls="--")
    ax3.set_ylim(0.03, 0.405); ax3.legend(fontsize=7.5, loc="upper right")

    out = OUT_DIR / "e_highp_snau111_buckling.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out} ({time.perf_counter()-t0:.1f}s)", flush=True)


def replot_fe3o4():
    t0 = time.perf_counter()
    d = json.loads((OUT_DIR / "e_highp_fe3o4_tomography.json").read_text())
    exp = fe.load_fig3_yxzt(fe.DATA_DIR / "Fig3c.txt")
    exp_y = exp[:, 3]
    thetas = np.arange(fe.TH_MIN, fe.TH_MAX + 1e-9, fe.TH_STEP)
    thetas_j = jnp.asarray(thetas)
    phis_eval = np.arange(0.0, 360.0, fe.PH_STEP_EVAL)
    phis_eval_j = jnp.asarray(phis_eval)
    th_g_ev, ph_g_ev = np.meshgrid(thetas, phis_eval, indexing="ij")
    th_ev_rad_j = jnp.asarray(np.radians(th_g_ev.ravel()))
    ph_ev_rad_j = jnp.asarray(np.radians(ph_g_ev.ravel()))
    sample_eval = fe.make_bilinear_sampler(thetas, phis_eval, exp[:, :2])

    oct_opt, _ = fe.build_layer_clusters(fe.R_OPT, fe.Z_MIN)
    oct_ev, (bp_ev, bs_ev) = fe.build_layer_clusters(fe.R_EVAL, fe.Z_MIN)
    x_A_fit = np.array([d["part_A_P20"]["params_fit"][nm] for nm in fe.A_NAMES], dtype=np.float64)
    dx57 = np.array(d["part_C_P61"]["dx_57_fit"], dtype=np.float64)
    nsC = d["part_C_P61"]["non_struct_fit"]
    x_C_fit = np.concatenate([dx57, [nsC["V0_eV"], nsC["U_iso_A2"], nsC["fwhm_deg"], nsC["dz_S0_A"]]])

    def pred_A_fn(x_vec, solvers, shape_2d, vc):
        dx_s = x_vec[: fe.N_A_STRUCT]
        v0, u_iso, imfp, fwhm, l2, l4 = x_vec[14], x_vec[15], x_vec[16], x_vec[17], x_vec[18], x_vec[19]
        q_val = jnp.sqrt(jnp.maximum((fe.E_KIN + v0 - vc) / fe.RY, 1e-6)) / BOHR
        kap_val = 1.0 / (2.0 * imfp)
        dirs_v, trans_v = snell_refract_jax(th_ev_rad_j, ph_ev_rad_j, v0, fe.E_KIN)
        trans_2d = trans_v.reshape(shape_2d)
        w = jax.nn.softmax(jnp.array([0.0, l2, l4]))
        Isum = jnp.zeros(shape_2d, dtype=jnp.float64)
        for ki, e in enumerate(solvers):
            p0 = e["p0"]
            pos_n = p0["pos"] + jnp.einsum("p,pjc->jc", dx_s, e["B_struct"])
            Ir = e["model"].intensity(dict(p0, pos=pos_n, q=q_val, kappa=kap_val, gamma=kap_val, dirs=dirs_v, U=u_iso * e["em_mask"])).reshape(shape_2d) * trans_2d
            Isum = Isum + (3.0 * w[ki]) * sym_c4v_jax(Ir)
        I_bg = subtract_linear_polar_bg_jax(Isum, thetas_j)
        return np.asarray(sample_eval(gaussian_angular_broaden(I_bg, thetas_j, phis_eval_j, fwhm)), float)

    def pred_C_fn(x_vec, solvers, shape_2d, vc):
        v0, u_iso, fwhm, dz_s0 = x_vec[-4], x_vec[-3], x_vec[-2], x_vec[-1]
        dx = x_vec[: 3 * fe.N_FREE_ATOMS].reshape(fe.N_FREE_ATOMS, 3)
        q_val = jnp.sqrt(jnp.maximum((fe.E_KIN + v0 - vc) / fe.RY, 1e-6)) / BOHR
        kap_val = 1.0 / (2.0 * fe.IMFP_INIT)
        dirs_v, trans_v = snell_refract_jax(th_ev_rad_j, ph_ev_rad_j, v0, fe.E_KIN)
        trans_2d = trans_v.reshape(shape_2d)
        Isum = jnp.zeros(shape_2d, dtype=jnp.float64)
        for ki, e in enumerate(solvers):
            p0 = e["p0"]
            pos_n = p0["pos"].at[:, 2].add(dz_s0 * e["dz_s0_mask"])
            if ki == 1:
                pos_n = pos_n.at[1 : 1 + fe.N_FREE_ATOMS, :].add(dx)
            Ir = e["model"].intensity(dict(p0, pos=pos_n, q=q_val, kappa=kap_val, gamma=kap_val, dirs=dirs_v, U=u_iso * e["em_mask"])).reshape(shape_2d) * trans_2d
            Isum = Isum + sym_c4v_jax(Ir)
        I_bg = subtract_linear_polar_bg_jax(Isum, thetas_j)
        return np.asarray(sample_eval(gaussian_angular_broaden(I_bg, thetas_j, phis_eval_j, fwhm)), float)

    preds = {}
    for key, v0_p, fn, xv in [
        ("bulk", fe.V0_INIT, pred_A_fn, fe.A_INIT),
        ("A", float(x_A_fit[14]), pred_A_fn, x_A_fit),
        ("C", float(x_C_fit[-4]), pred_C_fn, x_C_fit),
    ]:
        tm, rd, kk, vc = fe.compute_fe3o4_phases(bp_ev, bs_ev, v0_p, fe.LMAX_EVAL)
        sols, _, sh = fe.build_solvers(oct_ev, tm, rd, kk, fe.LMAX_EVAL, thetas, phis_eval, v0_p, solver_override="lu")
        preds[key] = fn(jnp.asarray(xv), sols, sh, vc)
        fe.free_solvers(sols)

    m_b = fe.metrics_01(preds["bulk"], exp_y)
    m_A = fe.metrics_01(preds["A"], exp_y)
    m_C = fe.metrics_01(preds["C"], exp_y)
    print(f"[Fe3O4] bulk={m_b['R_quad_01']:.4f} (json {d['eval_baselines']['jax_bulk_init_vs_exp']['R_quad_01']:.4f}) | "
          f"A={m_A['R_quad_01']:.4f} (json {d['part_A_P20']['eval_R85_vs_exp']['R_quad_01']:.4f}) | "
          f"C={m_C['R_quad_01']:.4f} (json {d['part_C_P61']['eval_R85_vs_exp']['R_quad_01']:.4f}) | "
          f"dt={time.perf_counter()-t0:.1f}s", flush=True)
    assert abs(m_b["R_quad_01"] - d["eval_baselines"]["jax_bulk_init_vs_exp"]["R_quad_01"]) < 1e-3
    assert abs(m_A["R_quad_01"] - d["part_A_P20"]["eval_R85_vs_exp"]["R_quad_01"]) < 1e-3
    assert abs(m_C["R_quad_01"] - d["part_C_P61"]["eval_R85_vs_exp"]["R_quad_01"]) < 1e-3

    # Exact JSON metrics & histories
    mbv = d["eval_baselines"]["cv_bulk_val"]["R_quad_01"]
    mAt, mAv = d["part_A_P20"]["cv_train"]["R_quad_01"], d["part_A_P20"]["cv_val"]["R_quad_01"]
    mCt, mCv = d["part_C_P61"]["cv_train"]["R_quad_01"], d["part_C_P61"]["cv_val"]["R_quad_01"]
    hist_ad = d["part_C_P61"]["history_ad"]
    hist_fd = d["part_C_P61"]["history_fd"]
    hist_nm = d["part_C_P61"]["history_nm"]
    hist_de = d["part_C_P61"]["history_de"]
    f57 = d["part_C_P61"]["fisher_57d"]

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.0, "axes.spines.top": False, "axes.spines.right": False, "mathtext.fontset": "dejavusans"})
    X, Y = exp[:, 1], exp[:, 0]
    tri = mtri.Triangulation(X, Y)
    r_outer = 2.0 * np.tan(np.radians(40.0))
    tri.set_mask(np.hypot(X[tri.triangles].mean(1), Y[tri.triangles].mean(1)) > r_outer + 0.01)

    fig = plt.figure(figsize=(16.8, 8.8), constrained_layout=True)
    gs = fig.add_gridspec(2, 4, height_ratios=[1.08, 0.98])
    top_panels = [
        (0, "(a) Experiment (Ni LMM, 840 eV)\nTaskin et al. 2023", fe.n01_np(exp_y), None),
        (1, f"(b) Bulk initial ($R=8.5$ Å)\nval={mbv:.3f} | $r={m_b['r']:+.3f}$", fe.n01_np(preds["bulk"]), ("1", "#6b7280")),
        (2, f"(c) Five-layer rumpling ($P=20$)\ntrain={mAt:.3f} | val={mAv:.3f} ($r={m_A['r']:+.3f}$)", fe.n01_np(preds["A"]), ("2", "#d97706")),
        (3, f"(d) Free-atom local fit ($P=61$)\ntrain={mCt:.3f} | val={mCv:.3f} ($r={m_C['r']:+.3f}$)", fe.n01_np(preds["C"]), ("3", "#1b9e77")),
    ]
    for col, title, vals, badge in top_panels:
        ax = fig.add_subplot(gs[0, col])
        tc = ax.tripcolor(tri, vals, shading="gouraud", cmap="RdBu_r", vmin=0.0, vmax=1.0, rasterized=True)
        for th_r in [20, 40, 60, 80]:
            ax.add_patch(plt.Circle((0, 0), 2.0 * np.tan(np.radians(th_r / 2.0)), fill=False, color="#222222", lw=0.48, ls="--", alpha=0.45))
        ax.add_patch(plt.Circle((0, 0), r_outer, fill=False, color="#222222", lw=0.95))
        ax.set_aspect("equal"); ax.set_xlim(-1.76, 1.76); ax.set_ylim(-1.76, 1.76); ax.axis("off")
        ax.set_title(title, fontsize=9.2, fontweight="bold", pad=7)
        if badge is not None:
            _badge(ax, badge[0], 0.11, 0.90, badge[1], fontsize=8.0)
    fig.colorbar(tc, ax=fig.axes[:4], shrink=0.78, pad=0.014).set_label("Normalized Signal [0, 1]")

    # Bottom-left: Race with 1 -> 2 -> 3 badges
    rmin = lambda h: np.minimum.accumulate(np.array([v["R_quad_01"] for v in h], float))
    ax_r = fig.add_subplot(gs[1, 0])
    rm_ad = rmin(hist_ad)
    ax_r.plot(np.arange(len(hist_ad)), rm_ad, "o-", color="#1b9e77", lw=2.0, ms=3.5, label=f"AD: {len(hist_ad)} ev → {rm_ad[-1]:.4f}")
    ax_r.plot(np.arange(len(hist_fd)), rmin(hist_fd), "--", color="#d95f02", lw=1.8, label=f"FD: {len(hist_fd)} ev → {rmin(hist_fd)[-1]:.4f}")
    ax_r.plot(np.arange(len(hist_nm)), rmin(hist_nm), "-.", color="#7570b3", lw=1.7, label=f"NM: {len(hist_nm)} ev → {rmin(hist_nm)[-1]:.4f}")
    ax_r.plot(np.arange(len(hist_de)), rmin(hist_de), ":", color="#e7298a", lw=1.9, label=f"DE: {len(hist_de)} ev → {rmin(hist_de)[-1]:.4f}")
    ax_r.axvline(27, color="#d97706", ls=":", lw=1.1, label=r"$T(V_0=18.54\,\mathrm{eV})$ refresh")
    for idx, num, col, dy in [(0, "1", "#6b7280", 0.0028), (27, "2", "#d97706", 0.0040), (len(rm_ad) - 1, "3", "#1b9e77", -0.0032)]:
        ax_r.text(idx, rm_ad[idx] + dy, num, ha="center", va="center", fontsize=7.0, fontweight="bold", color="white",
                  bbox=dict(boxstyle="circle,pad=0.18", facecolor=col, edgecolor="white", lw=0.65), zorder=8)
    ax_r.set_xlabel("Objective evaluations"); ax_r.set_ylabel(r"Best training $R_{\mathrm{quad},01}$")
    ax_r.set_title("(e) Misfit convergence ($P=61$)", fontweight="bold", pad=6); ax_r.grid(alpha=0.28, ls="--"); ax_r.legend(fontsize=7.2, loc="center right")

    ax_f = fig.add_subplot(gs[1, 1])
    ev57, rf57 = np.array(f57["eigvals"], float), np.array(f57["rad_frac"], float)
    sc = ax_f.scatter(np.arange(1, len(ev57) + 1), np.log10(ev57), c=rf57, cmap="viridis", s=28, vmin=0.0, vmax=1.0, edgecolors="k", linewidths=0.35)
    ax_f.axhline(np.log10(1e-3 * ev57[0]), color="crimson", ls="--", lw=1.1, label=f"Eff. rank = {f57['eff_rank_1e3']}/57")
    ax_f.set_xlabel(r"Fisher eigenmode index $k$"); ax_f.set_ylabel(r"$\log_{10}(\lambda_k)$ [Å$^{-2}$]")
    ax_f.set_title("(f) Local-cluster Fisher spectrum", fontweight="bold", pad=6); ax_f.grid(alpha=0.28, ls="--"); ax_f.legend(fontsize=7.8)
    fig.colorbar(sc, ax=ax_f, shrink=0.84, pad=0.02).set_label(r"Radial fraction $|\mathbf{v}_k \cdot \hat{\mathbf{r}}|^2$", fontsize=8.0)

    ax_b = fig.add_subplot(gs[1, 2])
    short_lbls = ["Fe S-0", "O S-0", "Fe S-1", "Fe S-2", "O S-2", "Fe S-3", "Fe S-4", "O S-4"]
    ax_b.barh(np.arange(8), x_A_fit[:8], color=["#c76d2b" if "Fe" in l else "#d93025" for l in short_lbls], edgecolor="k", lw=0.55)
    ax_b.axvline(0.0, color="#222222", lw=0.85); ax_b.set_yticks(np.arange(8)); ax_b.set_yticklabels(short_lbls, fontsize=8.0)
    ax_b.invert_yaxis(); ax_b.set_xlabel(r"$\Delta z$ relaxation [Å]"); ax_b.set_title("(g) Layer-resolved rumpling", fontweight="bold", pad=6); ax_b.grid(axis="x", alpha=0.28, ls="--")

    # Bottom-right: Color-coded Fe3O4 cluster with bulk substrate layers muted slate + S-0..S-2 labels + 1 -> 3 shifts
    ax_s = fig.add_subplot(gs[1, 3])
    pos2, syms2 = oct_opt[1]["pos"].copy(), oct_opt[1]["syms"]
    dx_m = dx57.reshape(fe.N_FREE_ATOMS, 3)
    for z_l, lbl in [(2.10, "S-0 (surf.)"), (1.05, "S-1"), (0.0, "S-2 (Ni em.)")]:
        ax_s.axhline(z_l, color="#94a3b8", lw=0.65, ls=":", zorder=0)
        ax_s.text(6.25, z_l + 0.08, lbl, ha="right", va="bottom", fontsize=6.5, color="#475569")
    for ia in np.where(np.abs(pos2[:, 1]) < 3.1)[0]:
        sym = syms2[ia]
        is_free = 1 <= ia <= fe.N_FREE_ATOMS
        is_bulk = (ia != 0) and (not is_free)
        if ia == 0:
            c, sz, ec = "#e03be0", 170, "#4a044e"
        elif is_bulk:
            c, sz, ec = "#64748b", 60, "#334155"
        elif sym == "Fe":
            c, sz, ec = "#c76d2b", 98, "#451a03"
        else:
            c, sz, ec = "#d93025", 62, "#450a0a"
        ax_s.scatter(pos2[ia, 0], pos2[ia, 2], s=sz, c=c, edgecolors=ec, lw=0.5, alpha=0.80 if is_bulk else 0.96, zorder=3 if ia == 0 else (2 if is_free else 1))
        if is_free:
            dv = dx_m[ia - 1]
            ax_s.annotate("", xy=(pos2[ia, 0] + 2.0 * dv[0], pos2[ia, 2] + 2.0 * dv[2]), xytext=(pos2[ia, 0], pos2[ia, 2]),
                          arrowprops=dict(arrowstyle="-|>,head_width=0.20,head_length=0.28", color="#1f4e79", lw=1.15), zorder=4)
    handles = [Line2D([0], [0], marker="o", color="w", markerfacecolor=c, markeredgecolor="k", ms=s, label=l)
               for c, s, l in [("#e03be0", 7, "Ni em."), ("#c76d2b", 6.5, "Fe (free)"), ("#d93025", 5.5, "O (free)"), ("#64748b", 5.5, "Bulk sub.")]]
    ax_s.legend(handles=handles, ncol=2, fontsize=6.6, loc="lower center", framealpha=0.94, columnspacing=0.8)
    ax_s.set_xlim(-6.5, 6.5); ax_s.set_ylim(-1.25, 3.15); ax_s.set_xlabel(r"$x$ [Å]"); ax_s.set_ylabel(r"$z$ [Å] (S-2 = 0)")
    ax_s.set_title("(h) Relaxed local cluster (shifts ×2)", fontweight="bold", pad=6); ax_s.grid(alpha=0.20, ls="--")

    out = OUT_DIR / "e_highp_fe3o4_tomography.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out} ({time.perf_counter()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    replot_snau()
    replot_fe3o4()
