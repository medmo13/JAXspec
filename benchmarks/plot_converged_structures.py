#!/usr/bin/env python3
"""Sprint 4A — Render final converged atomic structures from Sprint 3B JSONs.

Uses ASE plot_atoms with jmol colors and the photoemitter atom highlighted in magenta (#FF00FF).
Shows crisp top (0x,0y,0z) and side (-90x,0y,0z) views for:
  1. Sb/Ag(111) Site (b) 2nd-layer sub. (dz = -0.195 A, R = 0.0124)
  2. Sb/Ag(111) Site (c) surface sub. (dz = -0.217 A, U = 0.0122 A^2, R = 0.0138)
  3. BLG/SiC(0001) converged AB stacking (d1 = 3.03 A buffer, d2 = 3.32 +- 0.17 A, R = 0.263)
  4. h-BN/Rh(111) pore (d = 2.199 A) & wire (d = 2.979 A, corrugation = 0.781 A)

Saves:
  benchmarks/results/converged_structures_real.png
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from ase import Atoms  # noqa: E402
from ase.data import atomic_numbers  # noqa: E402
from ase.data.colors import jmol_colors  # noqa: E402
from ase.visualize.plot import plot_atoms  # noqa: E402

from jaxspec import load_case  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "benchmarks" / "results"
CASES = Path(os.environ.get("JAXSPEC_MSSPEC_CASES", str(Path(__file__).resolve().parents[1] / "cases")))
MAGENTA = np.array([0.95, 0.0, 0.85])


def _make_colors(symbols: list[str], emitter_idx: int = 0) -> np.ndarray:
    cols = np.array([jmol_colors[atomic_numbers[s]] for s in symbols], dtype=float)
    cols[emitter_idx] = MAGENTA
    return cols


def _crop_xy(symbols, pos, r_max: float):
    rad = np.hypot(pos[:, 0], pos[:, 1])
    keep = (rad <= r_max) | (np.arange(len(pos)) == 0)
    return [s for s, k in zip(symbols, keep) if k], pos[keep]


def _plot_view(ax, atoms: Atoms, colors: np.ndarray, rotation: str, radii: float = 0.55):
    plot_atoms(atoms, ax, radii=radii, rotation=rotation, colors=colors, show_unit_cell=0)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_aspect("equal")


def _draw_ref_z(ax, atoms: Atoms, z_val: float, color: str, ls: str = "--", lw: float = 1.0,
                label: str | None = None, side: str = "right", y_off: float = 0.0):
    """Draw horizontal reference line at z=z_val in (-90x,0y,0z) side view."""
    pts = atoms.get_positions()
    z_min = float(pts[:, 2].min())
    y_plot = ax.get_ylim()
    z_span = float(pts[:, 2].max()) - z_min
    z_pad = 0.5 * ((y_plot[1] - y_plot[0]) - z_span)
    y_z = (z_val - z_min) + z_pad
    x0, x1 = ax.get_xlim()
    xa = x0 * 0.94 + x1 * 0.06
    xb = x0 * 0.06 + x1 * 0.94
    ax.plot([xa, xb], [y_z, y_z], color=color, ls=ls, lw=lw, zorder=5)
    if label:
        if side == "right":
            ax.text(xb + 0.02 * (x1 - x0), y_z + y_off, label, fontsize=6.9, color=color,
                    va="center", ha="left", fontweight="bold")
        else:
            ax.text(xa - 0.02 * (x1 - x0), y_z + y_off, label, fontsize=6.6, color=color,
                    va="center", ha="right")


def _mark_emitter_side(ax, atoms: Atoms, emitter_idx: int = 0):
    """Highlight the emitter position in (-90x,0y,0z) side view so it stays visible behind front rows."""
    pts = atoms.get_positions()
    x_min, z_min = float(pts[:, 0].min()), float(pts[:, 2].min())
    x_span = float(pts[:, 0].max()) - x_min
    z_span = float(pts[:, 2].max()) - z_min
    xl, yl = ax.get_xlim(), ax.get_ylim()
    x_pad = 0.5 * ((xl[1] - xl[0]) - x_span)
    z_pad = 0.5 * ((yl[1] - yl[0]) - z_span)
    ex = (float(pts[emitter_idx, 0]) - x_min) + x_pad
    ez = (float(pts[emitter_idx, 2]) - z_min) + z_pad
    ax.scatter([ex], [ez], s=110, facecolors=MAGENTA, edgecolors="k", linewidths=1.0, zorder=10)


def main():
    j_sbag = json.loads((RES / "e_real1_sbag.json").read_text())
    j_blg = json.loads((RES / "e_real2_blg.json").read_text())
    j_bnrh = json.loads((RES / "e_real3_bnrh.json").read_text())

    sbag_b_info = next(s for s in j_sbag["sites"] if s["site"] == "b")
    sbag_c_info = next(s for s in j_sbag["sites"] if s["site"] == "c")
    blg_ab = next(r for r in j_blg["rows"] if r["model"] == "ab")
    pore_row = next(r for r in j_bnrh["rows"] if r["component"] == "pore")
    wire_row = next(r for r in j_bnrh["rows"] if r["component"] == "wire")

    # 1. Sb/Ag(111) Site (b)
    sb_b, inf_b = load_case(CASES / "sbag_b", exact=False)
    sym_b, pos_b = _crop_xy(list(inf_b["symbols"]), np.asarray(sb_b.pos, float).copy(), r_max=5.2)
    z0_b = float(pos_b[0, 2])
    pos_b[0, 2] += float(sbag_b_info["dz"])
    at_b = Atoms(symbols=sym_b, positions=pos_b)
    col_b = _make_colors(sym_b, 0)

    # 2. Sb/Ag(111) Site (c)
    sb_c, inf_c = load_case(CASES / "sbag_c", exact=False)
    sym_c, pos_c = _crop_xy(list(inf_c["symbols"]), np.asarray(sb_c.pos, float).copy(), r_max=5.2)
    z0_c = float(pos_c[0, 2])
    pos_c[0, 2] += float(sbag_c_info["dz"])
    at_c = Atoms(symbols=sym_c, positions=pos_c)
    col_c = _make_colors(sym_c, 0)

    # 3. BLG/SiC(0001) converged AB stacking (+ compact buffer ring)
    s_blg, _ = load_case(CASES / "blg_ab_bot_azl_R8", exact=False)
    pos_blg_raw = np.asarray(s_blg.pos, float).copy()
    bot_xy = pos_blg_raw[np.abs(pos_blg_raw[:, 2]) < 0.5, :2]
    rad_bot = np.hypot(bot_xy[:, 0], bot_xy[:, 1])
    buf_xy = bot_xy[rad_bot <= 3.0]
    d2_fit = float(blg_ab["d2_A"])
    d1_fit = float(blg_ab["d1_buf_A"])
    top_mask = pos_blg_raw[:, 2] > 1.5
    pos_blg_raw[top_mask, 2] = d2_fit
    buf_pos = np.column_stack([buf_xy[:, 0], buf_xy[:, 1], np.full(len(buf_xy), -d1_fit)])
    pos_blg_all = np.vstack([pos_blg_raw, buf_pos])
    sym_blg_all = ["C"] * len(pos_blg_all)
    sym_blg, pos_blg = _crop_xy(sym_blg_all, pos_blg_all, r_max=5.2)
    at_blg = Atoms(symbols=sym_blg, positions=pos_blg)
    col_blg = _make_colors(sym_blg, 0)
    # Tint buffer layer slightly darker slate-gray so the 3 planes read immediately
    buf_sel = pos_blg[:, 2] < -1.0
    col_blg[buf_sel] = np.array([0.38, 0.42, 0.48])

    # 4. h-BN/Rh(111) pore & wire
    def _build_bnrh(case_name: str, d0: float, d_fit: float, b_fit: float):
        s_bn, inf_bn = load_case(CASES / case_name, exact=False)
        syms = list(inf_bn["symbols"])
        pos = np.asarray(s_bn.pos, float).copy()
        for i, sy in enumerate(syms):
            if sy == "Rh":
                pos[i, 2] -= (d_fit - d0)
            elif sy == "B":
                pos[i, 2] += b_fit
        syms, pos = _crop_xy(syms, pos, r_max=5.2)
        return Atoms(symbols=syms, positions=pos), _make_colors(syms, 0)

    at_pore, col_pore = _build_bnrh("bnrh_pore_R7", 2.20, float(pore_row["d_fit_A"]), float(pore_row["b_fit_A"]))
    at_wire, col_wire = _build_bnrh("bnrh_wirea_R7", 2.98, float(wire_row["d_fit_A"]), float(wire_row["b_fit_A"]))

    panels = [
        ("Sb/Ag(111) — Site (b)\n2nd-layer sub. (R=0.0124)", at_b, col_b, 0.58, [
            (z0_b, "#666666", ":", "init", "left", 0.0),
            (float(pos_b[0, 2]), "#CC00B3", "--", f"dz={sbag_b_info['dz']:+.3f} Å", "right", -0.25),
        ], f"U={sbag_b_info['U']:.4f} Å² | θ_int={sbag_b_info['theta_int']:.1f}°"),
        ("Sb/Ag(111) — Site (c)\nSurface sub. (R=0.0138)", at_c, col_c, 0.58, [
            (z0_c, "#666666", ":", "init", "left", 0.0),
            (float(pos_c[0, 2]), "#CC00B3", "--", f"dz={sbag_c_info['dz']:+.3f} Å", "right", -0.25),
        ], f"U={sbag_c_info['U']:.4f} Å² (phys.) | θ_int={sbag_c_info['theta_int']:.1f}°"),
        ("BLG/SiC(0001) — AB\n+ buffer ring (R=0.263)", at_blg, col_blg, 0.52, [
            (-3.24, "#666666", ":", "d₁₀", "left", 0.0),
            (-d1_fit, "#334455", "--", f"d₁={d1_fit:.2f} Å", "right", 0.0),
            (3.48, "#666666", ":", "d₂₀", "left", 0.0),
            (d2_fit, "#0072B2", "--", f"d₂={d2_fit:.2f}±{blg_ab['d2_sd_A']:.2f} Å", "right", 0.0),
        ], f"U={blg_ab['U_A2']:.4f} Å² | φ₀={blg_ab['phi0_deg']:.1f}°"),
        ("h-BN/Rh(111) — Pore\n(synth. 2% noise, R=0.001)", at_pore, col_pore, 0.56, [
            (0.0, "#CC00B3", "--", "N/B", "right", 0.0),
            (-float(pore_row["d_fit_A"]), "#0072B2", "--", f"d={pore_row['d_fit_A']:.3f} Å", "right", 0.0),
        ], f"b={pore_row['b_fit_A']:.3f} Å (lit d=2.20±0.03 Å)"),
        ("h-BN/Rh(111) — Wire\n(synth. 2% noise, R=0.002)", at_wire, col_wire, 0.56, [
            (0.0, "#CC00B3", "--", "N/B", "right", 0.0),
            (-float(wire_row["d_fit_A"]), "#0072B2", "--", f"d={wire_row['d_fit_A']:.3f} Å", "right", 0.0),
        ], f"Δh={j_bnrh['fitted_corrugation_A']:.3f} Å (lit 0.80±0.10 Å)"),
    ]

    fig, axes = plt.subplots(2, 5, figsize=(17.2, 6.9), gridspec_kw={"height_ratios": [1.0, 1.05]})
    for col_i, (title, atoms, cols, rad, refs, foot) in enumerate(panels):
        ax_top = axes[0, col_i]
        _plot_view(ax_top, atoms, cols, rotation="0x,0y,0z", radii=rad)
        ax_top.set_title(title, fontsize=9.8, fontweight="bold", pad=6)
        if col_i == 0:
            ax_top.text(-0.12, 0.5, "Top View", transform=ax_top.transAxes, rotation=90,
                        va="center", ha="center", fontsize=10.5, fontweight="bold")

        ax_side = axes[1, col_i]
        _plot_view(ax_side, atoms, cols, rotation="-90x,0y,0z", radii=rad)
        _mark_emitter_side(ax_side, atoms, 0)
        for z_val, c_ref, ls, lbl, side, y_off in refs:
            _draw_ref_z(ax_side, atoms, z_val, color=c_ref, ls=ls, lw=1.05, label=lbl, side=side, y_off=y_off)
        # Room on both sides so left init/d10/d20 and right converged labels never clip or collide
        x0, x1 = ax_side.get_xlim()
        span = x1 - x0
        ax_side.set_xlim(x0 - 0.16 * span, x1 + 0.44 * span)
        if col_i == 0:
            ax_side.text(-0.12, 0.5, "Side View", transform=ax_side.transAxes, rotation=90,
                         va="center", ha="center", fontsize=10.5, fontweight="bold")
        ax_side.text(0.5, -0.09, foot, transform=ax_side.transAxes, ha="center", va="top",
                     fontsize=7.8, color="#222222")

    # Compact legend strip at bottom
    handles = [
        plt.Line2D([0], [0], marker="o", color="w", label="Photoemitter (idx 0)", markerfacecolor=MAGENTA, markersize=8.5),
        plt.Line2D([0], [0], marker="o", color="w", label="Ag", markerfacecolor=jmol_colors[47], markersize=8.5),
        plt.Line2D([0], [0], marker="o", color="w", label="C (BLG)", markerfacecolor=jmol_colors[6], markersize=8.5),
        plt.Line2D([0], [0], marker="o", color="w", label="C (buffer)", markerfacecolor=(0.38, 0.42, 0.48), markersize=8.5),
        plt.Line2D([0], [0], marker="o", color="w", label="B", markerfacecolor=jmol_colors[5], markersize=8.5),
        plt.Line2D([0], [0], marker="o", color="w", label="N", markerfacecolor=jmol_colors[7], markersize=8.5),
        plt.Line2D([0], [0], marker="o", color="w", label="Rh", markerfacecolor=jmol_colors[45], markersize=8.5),
        plt.Line2D([0], [0], color="#888888", ls=":", lw=1.2, label="Initial height"),
        plt.Line2D([0], [0], color="#0072B2", ls="--", lw=1.2, label="Converged plane"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=9, fontsize=8.4, frameon=False, bbox_to_anchor=(0.5, 0.005))
    fig.suptitle(
        "JAXspec Sprint 3B — Final Converged Atomic Structures (ASE jmol Colors, Emitter in Magenta)",
        fontsize=12.8, fontweight="bold", y=0.985,
    )
    plt.subplots_adjust(left=0.04, right=0.985, top=0.87, bottom=0.10, wspace=0.16, hspace=0.16)
    out = RES / "converged_structures_real.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
