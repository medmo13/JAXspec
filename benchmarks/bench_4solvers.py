#!/usr/bin/env python3
"""Head-to-head benchmark of all 4 JAXspec solvers: lu, gpu_lu, gmres, gmres_gpu.

Saves JSON, CSV, and publication-style PNG under benchmarks/results/.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jnp
import numpy as np

from jaxspec import PEDSetup, UnifiedPED, load_case
from jaxspec.io import save_result_json
from jaxspec.observables.geometry import theta_scan_eps_sets
from jaxspec.viz.plots import plot_4solvers_benchmark

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "benchmarks" / "results"
MSSPEC_CASES = Path(os.environ.get("JAXSPEC_MSSPEC_CASES", str(Path(__file__).resolve().parents[1] / "cases")))


def make_uniform_setup(name: str, pos: np.ndarray, lmax: int, k: complex, n_theta: int = 29, li: int = 1):
    rng = np.random.default_rng(42)
    ls = np.arange(lmax + 1, dtype=np.float64)
    tl_base = (0.04 + 0.05j) * np.exp(-0.45 * ls)
    tl = np.tile(tl_base, (len(pos), 1))
    tl += 0.001 * (rng.normal(size=tl.shape) + 1j * rng.normal(size=tl.shape)) * np.exp(-0.5 * ls)[None, :]
    theta_deg = np.linspace(-60.0, 60.0, n_theta)
    kdir, eps_sets = theta_scan_eps_sets(theta_deg, phi_deg=0.0, th_light_deg=-55.0)
    z_top = float(np.max(pos[:, 2])) + 0.5
    setup = PEDSetup(
        pos=pos,
        lmax=np.full(len(pos), lmax, dtype=int),
        t=[tl[j] for j in range(len(pos))],
        k=k,
        li=li,
        rad=(0.7, 1.3),
        dirs=kdir,
        pols=eps_sets,
        gamma=float(np.imag(k)),
        z_top=z_top,
        U=None,
        initl=2,
    )
    return name, setup


def make_fcc_cluster(a: float = 3.6149, radius: float = 3.2) -> np.ndarray:
    basis = np.array([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]], float) * a
    pts = []
    for ix in range(-2, 3):
        for iy in range(-2, 3):
            for iz in range(-1, 2):
                for b in basis:
                    p = b + np.array([ix, iy, iz]) * a
                    if -0.1 <= p[2] <= 0.5 * a + 0.1 and np.linalg.norm(p) <= radius:
                        pts.append(p)
    pts = np.array(pts, dtype=np.float64)
    return pts[np.argsort(np.linalg.norm(pts, axis=1))]


def bench_one(case_name: str, setup: PEDSetup, solver_name: str, n_rep: int = 3, tol: float = 1e-10):
    m = UnifiedPED(setup, solver=solver_name, tol=tol, restart=60, maxiter=20, n_refine=1)
    p = m.params()
    I_warm = m.forward(p)
    I_tgt = jnp.asarray(I_warm * 1.02)

    def loss(I, _p):
        return jnp.sum((I - jnp.asarray(I_tgt)) ** 2)

    vg = m.value_and_grad(loss, argnames=("pos",))
    _, g_warm = vg(p)
    g_warm_pos = np.asarray(g_warm["pos"])

    t_fwd = []
    for _ in range(n_rep):
        t0 = time.perf_counter()
        I = m.forward(p)
        t_fwd.append(time.perf_counter() - t0)

    t_vg = []
    for _ in range(n_rep):
        t0 = time.perf_counter()
        _, _g = vg(p)
        t_vg.append(time.perf_counter() - t0)

    fwd_s = float(np.median(t_fwd))
    vg_s = float(np.median(t_vg))
    adj_s = max(vg_s - fwd_s, 0.0)
    return (
        dict(
            case=case_name,
            solver=solver_name,
            device=m.device.platform,
            natoms=len(setup.pos),
            n=m.n,
            ndir=len(setup.dirs),
            fwd_s=fwd_s,
            vg_s=vg_s,
            adj_s=adj_s,
            adj_over_fwd=(adj_s / fwd_s) if fwd_s > 0 else float("nan"),
            vg_over_fwd=(vg_s / fwd_s) if fwd_s > 0 else float("nan"),
        ),
        I,
        g_warm_pos,
    )


def main():
    import csv

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cu_s_path = MSSPEC_CASES / "cu001_s"
    s_raw, _ = load_case(cu_s_path, exact=True)
    pos_med = make_fcc_cluster(radius=3.2)
    cases = [
        make_uniform_setup("cu001_5at_u6", np.asarray(s_raw.pos, dtype=np.float64), lmax=6, k=s_raw.k, n_theta=57, li=1),
        make_uniform_setup(f"cu001_{len(pos_med)}at_u7", pos_med, lmax=7, k=s_raw.k, n_theta=57, li=1),
    ]

    rows = []
    for case_name, setup in cases:
        print(f"=== Case {case_name}: natoms={len(setup.pos)}, n={len(setup.pos)*(int(setup.lmax[0])+1)**2} ===", flush=True)
        I_ref = g_ref = None
        for solver_name in ("lu", "gpu_lu", "gmres", "gmres_gpu"):
            row, I, g_pos = bench_one(case_name, setup, solver_name, n_rep=3, tol=1e-10)
            if solver_name == "lu":
                I_ref, g_ref = I, g_pos
                row["max_abs_diff_I"] = row["max_rel_diff_I"] = row["max_rel_diff_g"] = 0.0
            else:
                row["max_abs_diff_I"] = float(np.max(np.abs(I - I_ref)))
                row["max_rel_diff_I"] = float(np.max(np.abs(I - I_ref)) / np.max(np.abs(I_ref)))
                row["max_rel_diff_g"] = float(np.max(np.abs(g_pos - g_ref)) / np.max(np.abs(g_ref)))
            rows.append(row)
            print(
                f"  {solver_name:10s} [{row['device']:3s}] fwd={row['fwd_s']:.4f}s "
                f"vg={row['vg_s']:.4f}s adj/fwd={row['adj_over_fwd']:.2f} "
                f"rel_I={row['max_rel_diff_I']:.2e} rel_g={row['max_rel_diff_g']:.2e}",
                flush=True,
            )

    print(f"=== Case cu001_s_real (non-uniform lmax, n={int(np.sum((s_raw.lmax+1)**2))}) ===", flush=True)
    I_ref = g_ref = None
    for solver_name in ("lu", "gpu_lu"):
        row, I, g_pos = bench_one("cu001_s_real", s_raw, solver_name, n_rep=3)
        if solver_name == "lu":
            I_ref, g_ref = I, g_pos
            row["max_abs_diff_I"] = row["max_rel_diff_I"] = row["max_rel_diff_g"] = 0.0
        else:
            row["max_abs_diff_I"] = float(np.max(np.abs(I - I_ref)))
            row["max_rel_diff_I"] = float(np.max(np.abs(I - I_ref)) / np.max(np.abs(I_ref)))
            row["max_rel_diff_g"] = float(np.max(np.abs(g_pos - g_ref)) / np.max(np.abs(g_ref)))
        rows.append(row)
        print(
            f"  {solver_name:10s} [{row['device']:3s}] fwd={row['fwd_s']:.4f}s "
            f"vg={row['vg_s']:.4f}s adj/fwd={row['adj_over_fwd']:.2f} "
            f"rel_I={row['max_rel_diff_I']:.2e} rel_g={row['max_rel_diff_g']:.2e}",
            flush=True,
        )

    gpu = jax.devices("gpu")[0]
    meta = {
        "python": sys.version.split()[0],
        "jax": jax.__version__,
        "gpu": gpu.device_kind,
        "env": {
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "XLA_PYTHON_CLIENT_PREALLOCATE": os.environ.get("XLA_PYTHON_CLIENT_PREALLOCATE"),
        },
        "results": rows,
    }
    json_path = save_result_json(OUT_DIR / "bench_4solvers.json", meta)
    csv_path = OUT_DIR / "bench_4solvers.csv"
    with csv_path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    png_path = plot_4solvers_benchmark(rows, OUT_DIR / "bench_4solvers.png")[0]
    print(f"Saved {json_path}, {csv_path}, and {png_path}")


if __name__ == "__main__":
    main()
