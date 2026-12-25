#!/usr/bin/env python3
"""Sprint 3A — E-COST: 5-Backend Scaling Benchmark (n = 720 -> 16,209).

Measures each (case, solver) in a CLEAN ISOLATED SUBPROCESS so host peak RSS
and GPU VRAM measurements are uncontaminated:
  - lu_fp64    : CPU dense LU (complex128, mixed=False)
  - lu_mixed   : CPU dense LU (complex64 LU + complex128 refinement)
  - gpu_lu     : CUDA cuSOLVER FP32 LU + FP64 refinement (on-card factor reuse)
  - gmres      : CPU matrix-free RTR-GMRES (custom_linear_solve)
  - gmres_gpu  : CUDA matrix-free RTR-GMRES (custom_linear_solve)

Records:
  - 1st-call JIT+exec time (fwd_jit_s, vg_jit_s)
  - Warmed median time (fwd_warm_s, vg_warm_s, adj_over_fwd)
  - Peak host RSS (MiB)
  - Peak GPU VRAM delta (MiB, sampled during execution via nvidia-smi)
  - Clean OOM / timeout status

Saves:
  benchmarks/results/e_cost.json
  benchmarks/results/e_cost.csv
  benchmarks/results/e_cost_scaling.png
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import resource
import subprocess
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "benchmarks" / "results"
CASES_DIR = Path(os.environ.get("JAXSPEC_MSSPEC_CASES", str(Path(__file__).resolve().parents[1] / "cases")))

# Ordered by matrix dimension n (all real physical PED clusters)
SUITE = [
    ("cu001_s",          ["lu_fp64", "lu_mixed", "gpu_lu", "gmres", "gmres_gpu"]),
    ("cu001_l",          ["lu_fp64", "lu_mixed", "gpu_lu", "gmres", "gmres_gpu"]),
    ("sbag_a",           ["lu_fp64", "lu_mixed", "gpu_lu", "gmres", "gmres_gpu"]),
    ("blg_ab_bot_az_R5", ["lu_fp64", "lu_mixed", "gpu_lu", "gmres_gpu"]),
    ("cu001_xl",         ["lu_fp64", "lu_mixed", "gpu_lu", "gmres_gpu"]),
    ("blg_ab_bot_az_R6", ["lu_fp64", "lu_mixed", "gpu_lu", "gmres_gpu"]),
    ("blg_ab_bot_az_R7", ["gpu_lu", "gmres_gpu"]),
]


def _gpu_used_mib() -> float:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        ).strip()
        return float(out.splitlines()[0])
    except Exception:
        return 0.0


def _worker(case_name: str, backend: str, n_warm: int = 2) -> None:
    """Isolated measurement worker run in a fresh subprocess."""
    import jax
    import numpy as np

    jax.config.update("jax_enable_x64", True)
    from jaxspec import UnifiedPED, load_case

    # Background VRAM peak monitor
    vram_base = _gpu_used_mib()
    vram_peak = [vram_base]
    stop = threading.Event()

    def _poll():
        while not stop.is_set():
            v = _gpu_used_mib()
            if v > vram_peak[0]:
                vram_peak[0] = v
            time.sleep(0.05)

    thr = threading.Thread(target=_poll, daemon=True)
    thr.start()

    try:
        s, _ = load_case(CASES_DIR / case_name, exact=True)
        # Note: use damping="msspec" only? No, default damping="complex" for real production cost!
        if backend == "lu_fp64":
            model = UnifiedPED(s, solver="lu", mixed=False)
        elif backend == "lu_mixed":
            model = UnifiedPED(s, solver="lu", mixed=True, n_refine=1)
        elif backend == "gpu_lu":
            model = UnifiedPED(s, solver="gpu_lu", n_refine=1)
        elif backend == "gmres":
            model = UnifiedPED(s, solver="gmres", tol=1e-8, restart=60, maxiter=10)
        elif backend == "gmres_gpu":
            model = UnifiedPED(s, solver="gmres_gpu", tol=1e-8, restart=60, maxiter=10)
        else:
            raise ValueError(f"Unknown backend {backend}")

        n_eff = int(model.n)
        p0 = model.params()

        # 1st call: JIT compile + execute
        t0 = time.perf_counter()
        I0 = np.asarray(model.forward(p0))
        fwd_jit = time.perf_counter() - t0

        # Warm forward runs
        fwd_times = []
        for _ in range(n_warm):
            t0 = time.perf_counter()
            I1 = np.asarray(model.forward(p0))
            fwd_times.append(time.perf_counter() - t0)
        fwd_warm = float(np.median(fwd_times))

        # 1st value_and_grad call: JIT compile + execute (true reverse-mode adjoint!)
        import jax.numpy as jnp
        target = jax.device_put(jnp.asarray(I0 * 1.05), model.device)

        def loss_fn(I, _p):
            return jnp.mean((I - target) ** 2)

        vg_run = model.value_and_grad(loss_fn, argnames=("pos",))
        t0 = time.perf_counter()
        v0, g0 = vg_run(p0)
        vg_jit = time.perf_counter() - t0

        vg_times = []
        for _ in range(n_warm):
            t0 = time.perf_counter()
            v1, g1 = vg_run(p0)
            vg_times.append(time.perf_counter() - t0)
        vg_warm = float(np.median(vg_times))
        grad_pos = np.asarray(g0["pos"])

        rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        stop.set()
        thr.join(timeout=1.0)
        vram_delta = max(0.0, vram_peak[0] - vram_base)
        adj_ratio = (vg_warm - fwd_warm) / max(fwd_warm, 1e-12)

        res = dict(
            case=case_name,
            backend=backend,
            status="ok",
            natoms=len(s.pos),
            n=n_eff,
            n_dir=len(s.dirs),
            fwd_jit_s=fwd_jit,
            fwd_warm_s=fwd_warm,
            vg_jit_s=vg_jit,
            vg_warm_s=vg_warm,
            adj_over_fwd=adj_ratio,
            peak_rss_mib=rss_mib,
            peak_vram_delta_mib=vram_delta,
            peak_vram_total_mib=vram_peak[0],
            I_mean=float(np.mean(I0)),
            grad_norm=float(np.linalg.norm(grad_pos)),
        )
        print("RESULT_JSON:" + json.dumps(res), flush=True)
    except Exception as exc:
        stop.set()
        thr.join(timeout=1.0)
        rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        msg = f"{type(exc).__name__}: {exc}".splitlines()[0][:240]
        res = dict(
            case=case_name,
            backend=backend,
            status="oom" if ("memory" in msg.lower() or "oom" in msg.lower() or "alloc" in msg.lower()) else "error",
            error=msg,
            peak_rss_mib=rss_mib,
            peak_vram_delta_mib=max(0.0, vram_peak[0] - vram_base),
        )
        print("RESULT_JSON:" + json.dumps(res), flush=True)


def plot_e_cost(rows: list[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from jaxspec.viz.plots import apply_publication_style

    apply_publication_style()
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.4), constrained_layout=True)

    style = {
        "lu_fp64":   dict(label="lu (FP64, CPU)",       color="#222222", marker="s", ls="-"),
        "lu_mixed":  dict(label="lu (mixed, CPU)",      color="#666666", marker="^", ls="--"),
        "gpu_lu":    dict(label="gpu_lu (cuSOLVER)",    color="#009E73", marker="D", ls="-"),
        "gmres":     dict(label="gmres (RTR, CPU)",     color="#D55E00", marker="v", ls="--"),
        "gmres_gpu": dict(label="gmres_gpu (RTR, GPU)", color="#0072B2", marker="o", ls="-"),
    }

    ok = [r for r in rows if r.get("status") == "ok"]
    # (a) Warm Forward Time vs n
    ax = axes[0, 0]
    for b, st in style.items():
        pts = sorted([r for r in ok if r["backend"] == b], key=lambda x: x["n"])
        if pts:
            ax.loglog([p["n"] for p in pts], [p["fwd_warm_s"] for p in pts], lw=1.7, ms=5.5, **st)
    ax.set_title("(a) Warm Forward Time vs Matrix Size n", fontsize=10.4, fontweight="bold", pad=6)
    ax.set_xlabel("System dimension n = Σ(l_max + 1)²")
    ax.set_ylabel("Warm forward time (s)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=7.6, frameon=True, loc="upper left")

    # (b) Warm Forward + Adjoint Time vs n
    ax = axes[0, 1]
    for b, st in style.items():
        pts = sorted([r for r in ok if r["backend"] == b], key=lambda x: x["n"])
        if pts:
            ax.loglog([p["n"] for p in pts], [p["vg_warm_s"] for p in pts], lw=1.7, ms=5.5, **st)
    ax.set_title("(b) Warm Forward + Adjoint Time vs n", fontsize=10.4, fontweight="bold", pad=6)
    ax.set_xlabel("System dimension n = Σ(l_max + 1)²")
    ax.set_ylabel("Warm value+grad time (s)")
    ax.grid(True, which="both", alpha=0.25)

    # (c) Peak Host RSS (MiB) vs n
    ax = axes[1, 0]
    for b, st in style.items():
        pts = sorted([r for r in ok if r["backend"] == b], key=lambda x: x["n"])
        if pts:
            ax.loglog([p["n"] for p in pts], [p["peak_rss_mib"] for p in pts], lw=1.7, ms=5.5, **st)
    ax.set_title("(c) Peak Host RSS vs n (Isolated Subprocess)", fontsize=10.4, fontweight="bold", pad=6)
    ax.set_xlabel("System dimension n = Σ(l_max + 1)²")
    ax.set_ylabel("Peak host RSS (MiB)")
    ax.grid(True, which="both", alpha=0.25)

    # (d) Adjoint / Forward Cost Ratio & Peak GPU VRAM annotation
    ax = axes[1, 1]
    for b, st in style.items():
        pts = sorted([r for r in ok if r["backend"] == b], key=lambda x: x["n"])
        if pts:
            ax.semilogx([p["n"] for p in pts], [p["adj_over_fwd"] for p in pts], lw=1.7, ms=5.5, **st)
    ax.axhline(1.0, color="#888888", ls=":", lw=1.0, label="1.0× fwd parity")
    ax.set_title("(d) Reverse-Mode Adjoint / Forward Cost Ratio", fontsize=10.4, fontweight="bold", pad=6)
    ax.set_xlabel("System dimension n = Σ(l_max + 1)²")
    ax.set_ylabel("(t_vg − t_fwd) / t_fwd")
    ax.set_ylim(0.0, max(2.2, max((r["adj_over_fwd"] for r in ok), default=2.0) * 1.15))
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=7.6, frameon=True, loc="upper right")

    fig.suptitle(
        "E-COST: 5-Backend Scaling & Memory (CPU / RTX A500 4 GB VRAM, Default complex h_l)",
        fontsize=12.4, fontweight="bold",
    )
    out = OUT_DIR / "e_cost_scaling.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Saved {out}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", nargs=2, metavar=("CASE", "BACKEND"))
    parser.add_argument("--n-warm", type=int, default=2)
    args = parser.parse_args()

    if args.worker:
        _worker(args.worker[0], args.worker[1], n_warm=args.n_warm)
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    env = dict(os.environ)
    env["OPENBLAS_NUM_THREADS"] = "4"
    env["OMP_NUM_THREADS"] = "4"
    env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

    for case_name, backends in SUITE:
        for backend in backends:
            print(f"Running {case_name:18s} | {backend:10s} ...", end=" ", flush=True)
            try:
                proc = subprocess.run(
                    [sys.executable, __file__, "--worker", case_name, backend, "--n-warm", str(args.n_warm)],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=180,
                )
                hit = [l for l in proc.stdout.splitlines() if l.startswith("RESULT_JSON:")]
                if hit:
                    rec = json.loads(hit[-1].split("RESULT_JSON:", 1)[1])
                else:
                    rec = dict(
                        case=case_name,
                        backend=backend,
                        status="oom" if proc.returncode in (-9, 137) else "error",
                        error=f"rc={proc.returncode} {(proc.stderr or proc.stdout).strip()[-180:]}",
                    )
            except subprocess.TimeoutExpired:
                rec = dict(case=case_name, backend=backend, status="timeout", error=">180s")
            rows.append(rec)
            if rec.get("status") == "ok":
                print(
                    f"n={rec['n']:5d} fwd={rec['fwd_warm_s']:.3f}s (jit {rec['fwd_jit_s']:.2f}s) "
                    f"vg={rec['vg_warm_s']:.3f}s adj/fwd={rec['adj_over_fwd']:.2f} "
                    f"RSS={rec['peak_rss_mib']:.0f}M VRAM+={rec['peak_vram_delta_mib']:.0f}M",
                    flush=True,
                )
            else:
                print(f"{rec['status'].upper()}: {rec.get('error', '')}", flush=True)

    (OUT_DIR / "e_cost.json").write_text(json.dumps({"rows": rows}, indent=2) + "\n")
    fieldnames = sorted({k for r in rows for k in r.keys()})
    with (OUT_DIR / "e_cost.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"Saved {OUT_DIR / 'e_cost.json'} and .csv")
    plot_e_cost(rows)


if __name__ == "__main__":
    main()
