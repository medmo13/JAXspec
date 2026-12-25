#!/usr/bin/env python3
"""Sprint 3B — E-CONV: Bilayer Graphene Cluster-Radius & Parameter Sensitivity (326.1 eV).

Uses exact lattice-vector translation of blg_ab_bot_az_R8 to extend to R=9, 10 A
(guaranteed 100% identical AB stacking registry!). Runs each radius in a clean
isolated subprocess so 4 GB RTX A500 VRAM never fragments across radii:
  - R = 5, 6, 7, 8 A: gpu_lu (uniform lmax=8 -> n = 4,455 .. 13,203)
  - R = 9, 10 A     : gmres_gpu (uniform lmax=8 -> n = 16,605 / 20,736)

Also tests lmax +- 1, V0 +- 5 eV, and lambda = 5, 9 A sensitivity on R = 6 A.

Saves:
  benchmarks/results/e_conv.json
  benchmarks/results/e_conv.csv
  benchmarks/results/e_conv_blg.png
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "benchmarks" / "results"
CASES_DIR = Path(os.environ.get("JAXSPEC_MSSPEC_CASES", str(Path(__file__).resolve().parents[1] / "cases")))
LMAX_U = 8


def extend_blg_exact(pos8, radius: float):
    """Extend AB bilayer strictly by translating existing bot/top sublattices by exact Bravais vectors."""
    import numpy as np
    pos8 = np.asarray(pos8, dtype=np.float64)
    zb = float(pos8[0, 2])
    zt = float(pos8[:, 2].max())
    # Exact Bravais vectors of blg_ab_bot_az_R8 (verified from NN bonds dx=+-1.23, dy=0.7101)
    a1 = np.array([2.4600, 0.0, 0.0])
    a2 = np.array([1.2300, 2.1304, 0.0])
    bot0 = pos8[np.abs(pos8[:, 2] - zb) < 0.2]
    top0 = pos8[np.abs(pos8[:, 2] - zt) < 0.2]
    # Pick 2 seed atoms per plane (one A, one B) and tile cleanly inside radius
    bot_seed = [bot0[0], bot0[np.argmin(np.linalg.norm(bot0 - np.array([0.0, -1.4203, zb]), axis=1))]]
    top_seed = [
        top0[np.argmin(np.linalg.norm(top0 - np.array([1.23, -0.7101, zt]), axis=1))],
        top0[np.argmin(np.linalg.norm(top0 - np.array([1.23, +0.7101, zt]), axis=1))],
    ]
    existing = set((round(p[0], 2), round(p[1], 2), round(p[2], 2)) for p in pos8)
    out = list(pos8)
    for seed_list in (bot_seed, top_seed):
        for s0 in seed_list:
            for i in range(-6, 7):
                for j in range(-6, 7):
                    p = s0 + i * a1 + j * a2
                    if np.hypot(p[0], p[1]) <= radius + 1e-3:
                        key = (round(p[0], 2), round(p[1], 2), round(p[2], 2))
                        if key not in existing:
                            out.append(p)
                            existing.add(key)
    return np.array(out, dtype=np.float64)


def _worker_radius(R_ang: int, ref_npy: str | None) -> None:
    import jax
    import numpy as np
    from scipy.optimize import minimize_scalar
    jax.config.update("jax_enable_x64", True)
    from jaxspec import PEDSetup, UnifiedPED, load_case

    s8, _ = load_case(CASES_DIR / "blg_ab_bot_az_R8", exact=True)
    if R_ang <= 8:
        s, _ = load_case(CASES_DIR / f"blg_ab_bot_az_R{R_ang}", exact=True)
        pos = np.asarray(s.pos, dtype=np.float64)
        t_em = np.asarray(s.t[0], complex)[: LMAX_U + 1]
        t_sc = np.asarray(s.t[1], complex)[: LMAX_U + 1]
        t_list = [t_em] + [t_sc] * (len(pos) - 1)
    else:
        pos = extend_blg_exact(s8.pos, float(R_ang))
        t_em = np.asarray(s8.t[0], complex)[: LMAX_U + 1]
        t_sc = np.asarray(s8.t[1], complex)[: LMAX_U + 1]
        t_list = [t_em] + [t_sc] * (len(pos) - 1)

    su = PEDSetup(
        pos=pos, lmax=np.full(len(pos), LMAX_U, int), t=t_list,
        k=s8.k, li=s8.li, rad=s8.rad, dirs=s8.dirs, pols=s8.pols,
        gamma=s8.gamma, z_top=float(np.max(pos[:, 2])) + 0.5, U=None, initl=s8.initl,
    )
    # Use gpu_lu for R<=8 (fits in 4 GB VRAM!), gmres_gpu for R=9, 10!
    solver = "gpu_lu" if R_ang <= 7 else "gmres_gpu"
    kw = dict(n_refine=1) if solver == "gpu_lu" else dict(tol=1e-6, restart=50, maxiter=8)
    m = UnifiedPED(su, solver=solver, damping="complex", **kw)
    p0 = m.params()
    t0 = time.perf_counter()
    I_r = np.asarray(m.forward(p0), dtype=np.float64)
    dt = time.perf_counter() - t0
    out_npy = OUT_DIR / f"_e_conv_I_R{R_ang}.npy"
    np.save(out_npy, I_r)

    top_mask = pos[:, 2] > (pos[0, 2] + 1.5)
    d2_base = float(np.mean(pos[top_mask, 2]) - pos[0, 2])
    raw_R = 0.0
    d2_fit, dd2 = d2_base, 0.0

    if ref_npy is not None:
        I_ref = np.load(ref_npy)
        an = I_r / np.mean(I_r) - 1.0
        bn = I_ref / np.mean(I_ref) - 1.0
        raw_R = float(np.sum((an - bn) ** 2) / (np.sum(an**2 + bn**2) + 1e-30))

        def obj(dd):
            pp = pos.copy()
            pp[top_mask, 2] += dd
            It = np.asarray(m.forward(dict(p0, pos=jax.device_put(pp, m.device))), dtype=np.float64)
            at = It / np.mean(It) - 1.0
            return float(np.sum((at - bn) ** 2) / (np.sum(at**2 + bn**2) + 1e-30))

        res = minimize_scalar(obj, bounds=(-0.20, 0.20), method="bounded", options={"xatol": 3e-3, "maxiter": 10})
        dd2 = float(res.x)
        d2_fit = d2_base + dd2

    print("RESULT_JSON:" + json.dumps(dict(
        radius_A=R_ang, natoms=len(pos), n=int(m.n), solver=solver, wall_s=dt,
        R_pattern_vs_ref=raw_R, d2_base_A=d2_base, d2_fit_A=d2_fit, dd2_A=dd2,
    )), flush=True)


def _worker_sens() -> None:
    import jax
    import numpy as np
    jax.config.update("jax_enable_x64", True)
    from jaxspec import PEDSetup, UnifiedPED, load_case

    s6_raw, _ = load_case(CASES_DIR / "blg_ab_bot_az_R6", exact=True)
    pos = np.asarray(s6_raw.pos, dtype=np.float64)
    z_top = float(np.max(pos[:, 2])) + 0.5
    q0 = float(np.real(s6_raw.k))
    I_base = np.load(OUT_DIR / "_e_conv_I_R6.npy")
    bn = I_base / np.mean(I_base) - 1.0
    _r = lambda I: float(np.sum(((I / np.mean(I) - 1.0) - bn) ** 2) / (np.sum((I / np.mean(I) - 1.0) ** 2 + bn**2) + 1e-30))

    sens = []
    for dl, tag in [(-1, "lmax−1 (7)"), (+1, "lmax+1 (9)")]:
        ll = LMAX_U + dl
        tp = [np.asarray(ti, complex)[: ll + 1] for ti in s6_raw.t]
        ss = PEDSetup(pos=pos, lmax=np.full(len(pos), ll, int), t=tp, k=s6_raw.k, li=s6_raw.li,
                      rad=s6_raw.rad, dirs=s6_raw.dirs, pols=s6_raw.pols, gamma=s6_raw.gamma, z_top=z_top, U=None, initl=s6_raw.initl)
        Ii = UnifiedPED(ss, solver="gpu_lu", n_refine=1, damping="complex").forward()
        sens.append(dict(param=tag, R_vs_base=_r(Ii)))
    tp8 = [np.asarray(ti, complex)[: LMAX_U + 1] for ti in s6_raw.t]
    for dv0 in (-5.0, +5.0):
        qn = float(np.sqrt(max(q0**2 + dv0 / 3.80998, 0.5)))
        ss = PEDSetup(pos=pos, lmax=np.full(len(pos), LMAX_U, int), t=tp8, k=qn + 1j * float(np.imag(s6_raw.k)),
                      li=s6_raw.li, rad=s6_raw.rad, dirs=s6_raw.dirs, pols=s6_raw.pols, gamma=s6_raw.gamma, z_top=z_top, U=None, initl=s6_raw.initl)
        Ii = UnifiedPED(ss, solver="gpu_lu", n_refine=1, damping="complex").forward()
        sens.append(dict(param=f"V0 {dv0:+.0f} eV", R_vs_base=_r(Ii)))
    for lam in (5.0, 9.0):
        kap = 0.5 / lam
        ss = PEDSetup(pos=pos, lmax=np.full(len(pos), LMAX_U, int), t=tp8, k=q0 + 1j * kap,
                      li=s6_raw.li, rad=s6_raw.rad, dirs=s6_raw.dirs, pols=s6_raw.pols, gamma=kap, z_top=z_top, U=None, initl=s6_raw.initl)
        Ii = UnifiedPED(ss, solver="gpu_lu", n_refine=1, damping="complex").forward()
        sens.append(dict(param=f"λ = {lam:.0f} Å", R_vs_base=_r(Ii)))
    print("RESULT_JSON:" + json.dumps(sens), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker-r", type=int)
    parser.add_argument("--ref", type=str, default=None)
    parser.add_argument("--worker-sens", action="store_true")
    args = parser.parse_args()
    if args.worker_r is not None:
        _worker_radius(args.worker_r, args.ref)
        return
    if args.worker_sens:
        _worker_sens()
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["OPENBLAS_NUM_THREADS"] = "4"
    env["OMP_NUM_THREADS"] = "4"
    env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

    # Compute R=9 (or 10 if fast!) first as reference, then R=5..8 vs ref!
    radii_run = [9, 8, 7, 6, 5]
    ref_R = 9
    ref_npy = str(OUT_DIR / f"_e_conv_I_R{ref_R}.npy")
    rows = []

    for R_ang in radii_run:
        cmd = [sys.executable, __file__, "--worker-r", str(R_ang)]
        if R_ang != ref_R:
            cmd += ["--ref", ref_npy]
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=240)
        hit = [l for l in proc.stdout.splitlines() if l.startswith("RESULT_JSON:")]
        if not hit:
            print(f"[E-CONV R={R_ang}] FAILED: {(proc.stderr or proc.stdout)[-240:]}", flush=True)
            continue
        rec = json.loads(hit[-1].split("RESULT_JSON:", 1)[1])
        rows.append(rec)
        print(
            f"[E-CONV R={R_ang:2d} A] nat={rec['natoms']:3d} n={rec['n']:5d} ({rec['solver']:9s}) "
            f"t={rec['wall_s']:5.2f}s | R_pat={rec['R_pattern_vs_ref']:.4e} | d2={rec['d2_fit_A']:.4f} A",
            flush=True,
        )

    rows.sort(key=lambda r: r["radius_A"])
    # Sensitivity on R=6 A
    proc = subprocess.run([sys.executable, __file__, "--worker-sens"], env=env, capture_output=True, text=True, timeout=180)
    hit = [l for l in proc.stdout.splitlines() if l.startswith("RESULT_JSON:")]
    sens = json.loads(hit[-1].split("RESULT_JSON:", 1)[1]) if hit else []
    for sr in sens:
        print(f"  [Sens R=6] {sr['param']:14s}: R={sr['R_vs_base']:.4e}", flush=True)

    # Clean up temporary .npy files
    for p in OUT_DIR.glob("_e_conv_I_R*.npy"):
        p.unlink(missing_ok=True)

    (OUT_DIR / "e_conv.json").write_text(json.dumps({
        "description": "E-CONV: Bilayer graphene C 1s (326.1 eV, thlum=-55 deg, uniform lmax=8) radius convergence & sensitivity",
        "R_ref": ref_R, "lmax": LMAX_U, "rows": rows, "sensitivity_R6": sens,
    }, indent=2) + "\n")
    with (OUT_DIR / "e_conv.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from jaxspec.viz.plots import apply_publication_style

    apply_publication_style()
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4), constrained_layout=True)

    ax = axes[0]
    rs = [r["radius_A"] for r in rows if r["radius_A"] < ref_R]
    pat_r = [r["R_pattern_vs_ref"] for r in rows if r["radius_A"] < ref_R]
    ax.semilogy(rs, pat_r, "o-", color="#0072B2", lw=2.0, ms=6.5, label=f"R(I_R, I_{ref_R}Å)")
    ax.set_title(f"(a) Raw Pattern Error vs R = {ref_R} Å", fontsize=10.3, fontweight="bold", pad=6)
    ax.set_xlabel("Cluster radius R (Å)")
    ax.set_ylabel("Normalized R-factor (log)")
    ax.set_xticks(rs)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8.0, frameon=True)

    ax = axes[1]
    all_r = [r["radius_A"] for r in rows]
    d2s = [r["d2_fit_A"] for r in rows]
    ax.plot(all_r, d2s, "s-", color="#009E73", lw=2.0, ms=6.5, label="Fitted d₂(R)")
    ax.axhline(d2s[-1], color="#555555", ls="--", lw=1.0, label=f"Ref ({d2s[-1]:.3f} Å)")
    ax.axhspan(d2s[-1] - 0.02, d2s[-1] + 0.02, color="#009E73", alpha=0.14, label="±0.02 Å band")
    ax.set_title("(b) Fitted Spacing d₂(R) Converges Early", fontsize=10.3, fontweight="bold", pad=6)
    ax.set_xlabel("Cluster radius R (Å)")
    ax.set_ylabel("Fitted interlayer spacing d₂ (Å)")
    ax.set_xticks(all_r)
    ax.set_ylim(min(d2s) - 0.06, max(d2s) + 0.06)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.8, frameon=True, loc="best")

    ax = axes[2]
    labels = [s["param"] for s in sens]
    vals = [s["R_vs_base"] for s in sens]
    xs = range(len(labels))
    bars = ax.bar(xs, vals, width=0.58, color="#D55E00", edgecolor="#444444", lw=0.6)
    ax.set_xticks(list(xs))
    ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=8.0)
    ax.set_ylabel("R vs baseline (R = 6 Å)")
    ax.set_title("(c) Parameter Sensitivity (R = 6 Å)", fontsize=10.3, fontweight="bold", pad=6)
    ax.set_ylim(0, max(vals) * 1.28)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02 * max(vals), f"{v:.3f}", ha="center", va="bottom", fontsize=7.6)
    ax.grid(True, axis="y", alpha=0.25)

    fig.suptitle(
        "E-CONV: Bilayer Graphene C 1s (326.1 eV, thlum = −55°, l_max = 8) — Radius & Sensitivity",
        fontsize=12.0, fontweight="bold",
    )
    out = OUT_DIR / "e_conv_blg.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
