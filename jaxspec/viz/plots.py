"""House-style publication plots for JAXspec (stereograms, diff maps, theta cuts, benchmarks)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from cycler import cycler

PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_1": "#DDF3DE",
    "green_2": "#AADCA9",
    "green_3": "#8BCF8B",
    "red_1": "#F6CFCB",
    "red_2": "#E9A6A1",
    "red_strong": "#B64342",
    "neutral": "#CFCECE",
    "highlight": "#FFD700",
    "teal": "#42949E",
    "violet": "#9A4D8E",
}
DEFAULT_COLORS = [PALETTE[k] for k in ("blue_main", "green_3", "red_strong", "teal", "violet", "neutral")]
SOLVER_COLORS = {
    "lu": PALETTE["blue_main"],
    "gpu_lu": PALETTE["teal"],
    "gmres": PALETTE["red_strong"],
    "gmres_gpu": PALETTE["green_3"],
}


def apply_publication_style(font_size: int = 12, axes_linewidth: float = 1.6):
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial", "sans-serif"],
            "font.size": font_size,
            "axes.linewidth": axes_linewidth,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "xtick.major.width": axes_linewidth * 0.8,
            "ytick.major.width": axes_linewidth * 0.8,
            "mathtext.fontset": "dejavusans",
            "axes.prop_cycle": cycler(color=DEFAULT_COLORS),
        }
    )


def finalize_figure(fig, out_path, formats=("png", "pdf"), dpi: int = 300, pad: float = 0.05, extra_dirs=()):
    out = []
    for d in (Path(out_path).parent,) + tuple(Path(e) for e in extra_dirs):
        d.mkdir(parents=True, exist_ok=True)
        for f in formats:
            p = d / f"{Path(out_path).name}.{f}"
            fig.savefig(p, dpi=dpi, bbox_inches="tight", pad_inches=pad)
            out.append(p)
    plt.close(fig)
    return out


def stereo_xy(theta_deg, phi_deg):
    """Stereographic projection r = tan(theta/2)."""
    r = np.tan(np.radians(theta_deg) / 2.0)
    return r * np.cos(np.radians(phi_deg)), r * np.sin(np.radians(phi_deg))


def stereo_axes(ax, theta_max: float = 70.0):
    """Polar rings every 15 degrees and outer circle, no frame."""
    c = np.linspace(0, 2 * np.pi, 361)
    for th in np.arange(15, theta_max + 1e-6, 15):
        r = np.tan(np.radians(th) / 2.0)
        ax.plot(r * np.cos(c), r * np.sin(c), color="0.6", lw=0.6, ls=":" if th < theta_max else "-")
    r_out = np.tan(np.radians(theta_max) / 2.0)
    ax.plot(r_out * np.cos(c), r_out * np.sin(c), color="0.2", lw=0.9)
    ax.set_aspect("equal")
    ax.axis("off")


def plot_stereogram(
    ax,
    theta_deg,
    phi_deg,
    values,
    theta_max: float = 70.0,
    cmap: str = "viridis",
    vmin=None,
    vmax=None,
    title: str = "",
    cbar_label: str = "",
):
    x, y = stereo_xy(theta_deg, phi_deg)
    sc = ax.tricontourf(x, y, values, levels=40, cmap=cmap, vmin=vmin, vmax=vmax)
    stereo_axes(ax, theta_max=theta_max)
    if title:
        ax.set_title(title, pad=6)
    cbar = plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
    if cbar_label:
        cbar.set_label(cbar_label)
    return sc


def plot_signed_diff(ax, theta_deg, phi_deg, diff, theta_max: float = 70.0, title: str = "Signed difference"):
    vlim = float(np.max(np.abs(diff)))
    return plot_stereogram(
        ax,
        theta_deg,
        phi_deg,
        diff,
        theta_max=theta_max,
        cmap="RdBu_r",
        vmin=-vlim,
        vmax=vlim,
        title=title,
        cbar_label="Δ",
    )


def plot_theta_cut(ax, theta_deg, ref, pred, ref_label: str = "Reference", pred_label: str = "JAXspec"):
    ax.plot(theta_deg, ref, "o-", ms=3.5, lw=1.4, color=PALETTE["blue_main"], label=ref_label)
    ax.plot(theta_deg, pred, "--", lw=1.6, color=PALETTE["red_strong"], label=pred_label)
    ax.set_xlabel("Polar angle θ (deg)")
    ax.set_ylabel("Intensity / χ")
    ax.legend(loc="best")


def plot_4solvers_benchmark(results: list[dict], out_path, title: str = "JAXspec 4-Solver Benchmark"):
    """3-panel summary: (a) Forward & V+G time, (b) Adjoint/Forward ratio, (c) Max rel diff vs LU."""
    apply_publication_style(font_size=11, axes_linewidth=1.4)
    cases = []
    for r in results:
        if r["case"] not in cases:
            cases.append(r["case"])
    solvers = ["lu", "gpu_lu", "gmres", "gmres_gpu"]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6), constrained_layout=True)

    # Panel (a): Forward & Value+Grad wall time (log scale)
    ax = axes[0]
    x = np.arange(len(cases))
    width = 0.19
    labels_short = []
    for c in cases:
        n_val = next(r["n"] for r in results if r["case"] == c)
        labels_short.append(f"{c}\n(n={n_val})")
    for i, s in enumerate(solvers):
        fwd = []
        vg = []
        for c in cases:
            match = [r for r in results if r["case"] == c and r["solver"] == s]
            fwd.append(match[0]["fwd_s"] if match else np.nan)
            vg.append(match[0]["vg_s"] if match else np.nan)
        offs = x + (i - 1.5) * width
        color = SOLVER_COLORS[s]
        ax.bar(offs, fwd, width=width * 0.9, color=color, edgecolor="white", lw=0.5, label=f"{s} (fwd)")
        ax.plot(offs, vg, "o", color="black", ms=4.5, zorder=5, label="fwd+adj" if i == 0 else None)
    ax.set_yscale("log")
    ax.set_ylim(bottom=3e-3, top=max(r["vg_s"] for r in results) * 4.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_short, fontsize=9)
    ax.set_ylabel("Wall time (s, median of 3)")
    ax.set_title("(a) Forward bars & Fwd+Adj dots")
    ax.grid(axis="y", ls=":", alpha=0.5)
    ax.legend(fontsize=8, ncol=2, loc="upper right")

    # Panel (b): GPU speedup over CPU GMRES & Adjoint/Forward ratio
    ax = axes[1]
    for i, s in enumerate(solvers):
        ratios = []
        for c in cases:
            match = [r for r in results if r["case"] == c and r["solver"] == s]
            ratios.append(match[0]["adj_over_fwd"] if match else np.nan)
        offs = x + (i - 1.5) * width
        ax.bar(offs, ratios, width=width * 0.9, color=SOLVER_COLORS[s], edgecolor="white", lw=0.5, label=s)
    ax.axhline(1.0, color="0.4", ls="--", lw=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_short, fontsize=9)
    ax.set_ylabel("Adjoint / Forward cost ratio")
    ax.set_title("(b) Reverse-mode overhead")
    ax.set_ylim(0, 1.58)
    ax.grid(axis="y", ls=":", alpha=0.5)
    # Annotate gmres_gpu speedup over cpu gmres cleanly between bars and top legend
    for j, c in enumerate(cases):
        m_cpu = [r for r in results if r["case"] == c and r["solver"] == "gmres"]
        m_gpu = [r for r in results if r["case"] == c and r["solver"] == "gmres_gpu"]
        if m_cpu and m_gpu:
            sp_vg = m_cpu[0]["vg_s"] / m_gpu[0]["vg_s"]
            y_top = max(m_cpu[0]["adj_over_fwd"], m_gpu[0]["adj_over_fwd"])
            ax.text(
                j,
                y_top + 0.06,
                f"gmres_gpu:\n{sp_vg:.1f}× vg",
                ha="center",
                va="bottom",
                fontsize=7.5,
                color=PALETTE["blue_main"],
                fontweight="bold",
            )
    ax.legend(fontsize=8, ncol=4, loc="upper center", columnspacing=0.9, handlelength=1.2)

    # Panel (c): Max relative difference vs exact CPU LU
    ax = axes[2]
    non_ref = ["gpu_lu", "gmres", "gmres_gpu"]
    w3 = 0.24
    for i, s in enumerate(non_ref):
        rI = []
        rG = []
        for c in cases:
            match = [r for r in results if r["case"] == c and r["solver"] == s]
            rI.append(max(match[0]["max_rel_diff_I"], 1e-16) if match else np.nan)
            rG.append(max(match[0]["max_rel_diff_g"], 1e-16) if match else np.nan)
        offs = x + (i - 1.0) * w3
        ax.bar(offs - w3 * 0.2, rI, width=w3 * 0.4, color=SOLVER_COLORS[s], alpha=0.95, label=f"{s} (I)")
        ax.bar(
            offs + w3 * 0.2,
            rG,
            width=w3 * 0.4,
            color=SOLVER_COLORS[s],
            alpha=0.45,
            edgecolor=SOLVER_COLORS[s],
            lw=0.8,
            label=f"{s} (∇)",
        )
    ax.set_yscale("log")
    ax.set_ylim(1e-16, 1e-10)
    ax.axhline(1e-12, color="0.4", ls="--", lw=1.0, label="1e-12 gate")
    ax.set_xticks(x)
    ax.set_xticklabels(labels_short, fontsize=9)
    ax.set_ylabel("Max relative diff vs CPU lu")
    ax.set_title("(c) Forward (solid) & grad (light) parity")
    ax.grid(axis="y", ls=":", alpha=0.5)
    ax.legend(fontsize=7.2, ncol=2, loc="upper left")

    fig.suptitle(title, fontsize=13, fontweight="bold")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.suffix.lower() == ".png":
        fig.savefig(out_path, dpi=220, bbox_inches="tight", pad_inches=0.08)
        plt.close(fig)
        return [out_path]
    return finalize_figure(fig, out_path, formats=("png",), dpi=220)
