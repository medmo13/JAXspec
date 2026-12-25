#!/usr/bin/env python3
"""Sprint 3A — E-OPT (Main Paper 3 Figure): Optimizer Scaling vs Parameter Count P.

Compares 5 optimization strategies on ONE consistent 42-atom Cu(001) cluster
(cu001_xl geometry & Phagen t_l truncated to lmax=4, n=1,050, 300 eV,
25 polar angles, fixed z_top — apples-to-apples forward solve cost across all P):
  - L-BFGS-B (exact AD)            : reverse-mode adjoint (measured fwd-equiv cost)
  - L-BFGS-B (FD, forward diff)    : P+1 forward evals per gradient
  - Nelder-Mead                    : derivative-free simplex
  - Differential Evolution (DE)    : standard black-box global PED search
  - Grid search (P <= 3 only)      : 11x11 uniform grid at P=2

Sweeps P = 2, 6, 20, 60, 120 continuous atomic-position parameters across
10 random starts inside the ~lambda/4 basin (uniform +-0.08 A perturbation).

Saves:
  benchmarks/results/e_opt.json
  benchmarks/results/e_opt.csv
  benchmarks/results/e_opt_scaling.png
"""
from __future__ import annotations

import csv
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
from scipy.optimize import differential_evolution, minimize  # noqa: E402

from jaxspec import PEDSetup, UnifiedPED, load_case
from jaxspec.viz.plots import apply_publication_style

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "benchmarks" / "results"
CASES_DIR = Path(os.environ.get("JAXSPEC_MSSPEC_CASES", str(Path(__file__).resolve().parents[1] / "cases")))

P_LIST = [2, 6, 20, 60, 120]
N_STARTS = 10
DELTA_BASIN = 0.08  # Angstrom (~half of lambda/4 = 0.18 A at 300 eV -> inside basin)
BOUND_HALF = 0.15   # Box bound around truth (A)
R_SUCCESS = 1e-4    # Noiseless target: R <= 1e-4 counts as converged
RMSE_SUCCESS = 0.015  # Angstrom


def build_eopt_model(lmax_cap: int = 6):
    s_raw, _ = load_case(CASES_DIR / "cu001_xl", exact=True)
    # 42 atoms total: atom 0 = emitter (fixed), atoms 1..40 = 40 scatterers (120 coords!)
    t_trunc = [np.asarray(ti[: lmax_cap + 1], dtype=np.complex128) for ti in s_raw.t]
    lmax_arr = np.full(len(s_raw.pos), lmax_cap, dtype=int)
    # Subsample 25 polar directions for crisp FF sensitivity & super fast wall time
    idx_dir = np.linspace(0, len(s_raw.dirs) - 1, 25, dtype=int)
    z_top = float(np.max(s_raw.pos[:, 2])) + 0.5  # Fixed above movable atoms -> no z_surf kink!
    setup = PEDSetup(
        pos=np.asarray(s_raw.pos, dtype=np.float64),
        lmax=lmax_arr,
        t=t_trunc,
        k=s_raw.k,
        li=s_raw.li,
        rad=s_raw.rad,
        dirs=s_raw.dirs[idx_dir],
        pols=s_raw.pols[idx_dir],
        gamma=s_raw.gamma,
        z_top=z_top,
        U=None,
        initl=s_raw.initl,
    )
    model = UnifiedPED(setup, solver="lu", mixed=True, n_refine=1)
    return setup, model


def make_r_factor_loss(I_target_np: np.ndarray, device):
    I_t = jax.device_put(jnp.asarray(I_target_np, dtype=jnp.float64), device)
    t_mean = jnp.mean(I_t)
    chi_t = I_t / t_mean - 1.0
    den_t = jnp.sum(chi_t**2)

    def loss(I, _p):
        chi = I / jnp.mean(I) - 1.0
        return jnp.sum((chi - chi_t) ** 2) / (jnp.sum(chi**2) + den_t + 1e-30)

    return loss


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    setup, model = build_eopt_model(lmax_cap=4)
    p0 = model.params()
    pos_true = np.asarray(setup.pos, dtype=np.float64)
    I_true = np.asarray(model.forward(p0), dtype=np.float64)
    loss_fn = make_r_factor_loss(I_true, model.device)
    vg_run = model.value_and_grad(loss_fn, argnames=("pos",))

    # Measure exact warm fwd and vg costs on this model (for honest fwd-equiv accounting!)
    _ = vg_run(p0)
    tf = []
    for _ in range(3):
        t0 = time.perf_counter()
        _ = model.forward(p0)
        tf.append(time.perf_counter() - t0)
    tvg = []
    for _ in range(3):
        t0 = time.perf_counter()
        _ = vg_run(p0)
        tvg.append(time.perf_counter() - t0)
    t_fwd_ref = float(np.median(tf))
    t_vg_ref = float(np.median(tvg))
    vg_equiv = t_vg_ref / max(t_fwd_ref, 1e-12)
    print(f"[E-OPT setup] nat={len(pos_true)}, n={model.n}, t_fwd={t_fwd_ref:.4f}s, t_vg={t_vg_ref:.4f}s (1 vg = {vg_equiv:.2f} fwd-equiv)", flush=True)

    # Coordinate mapping: first P free scalar coords of scatterers 1..40 (120 max)
    all_coords = [(ai, ci) for ai in range(1, 41) for ci in range(3)]
    assert len(all_coords) == 120

    def unpack_pos(x: np.ndarray, coords):
        pos = pos_true.copy()
        for k, (ai, ci) in enumerate(coords):
            pos[ai, ci] = x[k]
        return pos

    def eval_fwd(x: np.ndarray, coords) -> float:
        pos = unpack_pos(x, coords)
        I = np.asarray(model.forward(dict(p0, pos=jax.device_put(pos, model.device))), dtype=np.float64)
        ct = I_true / np.mean(I_true) - 1.0
        c = I / np.mean(I) - 1.0
        return float(np.sum((c - ct) ** 2) / (np.sum(c**2) + np.sum(ct**2) + 1e-30))

    def eval_vg(x: np.ndarray, coords):
        pos = unpack_pos(x, coords)
        val, grad = vg_run(dict(p0, pos=jax.device_put(pos, model.device)))
        g_pos = np.asarray(grad["pos"], dtype=np.float64)
        g_x = np.array([g_pos[ai, ci] for ai, ci in coords], dtype=np.float64)
        return float(val), g_x

    rng = np.random.default_rng(42)
    rows = []

    for P in P_LIST:
        coords = all_coords[:P]
        x_true = np.array([pos_true[ai, ci] for ai, ci in coords], dtype=np.float64)
        bounds = [(xt - BOUND_HALF, xt + BOUND_HALF) for xt in x_true]
        starts = [x_true + rng.uniform(-DELTA_BASIN, DELTA_BASIN, size=P) for _ in range(N_STARTS)]

        # --- 1. L-BFGS-B (exact AD) ---
        ad_evals, ad_times, ad_rmse, ad_R, ad_ok = [], [], [], [], []
        for s_idx, x0 in enumerate(starts):
            cnt = [0]
            def fun(x):
                cnt[0] += 1
                return eval_vg(x, coords)
            t0 = time.perf_counter()
            res = minimize(fun, x0, method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": 60, "ftol": 1e-12, "gtol": 1e-8})
            dt = time.perf_counter() - t0
            rmse = float(np.sqrt(np.mean((res.x - x_true) ** 2)))
            ok = (res.fun <= R_SUCCESS) or (rmse <= RMSE_SUCCESS)
            ad_evals.append(cnt[0] * vg_equiv)
            ad_times.append(dt)
            ad_rmse.append(rmse)
            ad_R.append(float(res.fun))
            ad_ok.append(ok)
        rows.append(_summarize("L-BFGS-B (AD)", P, ad_evals, ad_times, ad_rmse, ad_R, ad_ok, "maxiter=60"))

        # --- 2. L-BFGS-B (forward FD: P+1 evals/grad, generous to FD!) ---
        # Cap starts at 10 for P<=6, 5 for P=20, 3 for P=60, 2 for P=120 to keep runtime clean
        n_fd = 10 if P <= 6 else (5 if P == 20 else 2)
        fd_evals, fd_times, fd_rmse, fd_R, fd_ok = [], [], [], [], []
        h_fd = 1e-4
        maxit_fd = 35 if P <= 20 else (15 if P == 60 else 8)
        for x0 in starts[:n_fd]:
            cnt = [0]
            def fun_fd(x):
                f0 = eval_fwd(x, coords)
                cnt[0] += 1
                g = np.empty(P, dtype=np.float64)
                for k in range(P):
                    xp = x.copy(); xp[k] += h_fd
                    g[k] = (eval_fwd(xp, coords) - f0) / h_fd
                    cnt[0] += 1
                return f0, g
            t0 = time.perf_counter()
            res = minimize(fun_fd, x0, method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": maxit_fd, "ftol": 1e-10, "gtol": 1e-7})
            dt = time.perf_counter() - t0
            rmse = float(np.sqrt(np.mean((res.x - x_true) ** 2)))
            ok = (res.fun <= R_SUCCESS) or (rmse <= RMSE_SUCCESS)
            fd_evals.append(float(cnt[0]))
            fd_times.append(dt)
            fd_rmse.append(rmse)
            fd_R.append(float(res.fun))
            fd_ok.append(ok)
        rows.append(_summarize("L-BFGS-B (FD)", P, fd_evals, fd_times, fd_rmse, fd_R, fd_ok, f"n={n_fd}, maxit={maxit_fd}"))

        # --- 3. Nelder-Mead ---
        n_nm = 10 if P <= 20 else 3
        cap_nm = 250 if P <= 20 else 300
        nm_evals, nm_times, nm_rmse, nm_R, nm_ok = [], [], [], [], []
        for x0 in starts[:n_nm]:
            cnt = [0]
            def f_nm(x):
                if np.any(x < x_true - BOUND_HALF) or np.any(x > x_true + BOUND_HALF):
                    return 1.5
                cnt[0] += 1
                return eval_fwd(x, coords)
            t0 = time.perf_counter()
            res = minimize(f_nm, x0, method="Nelder-Mead", options={"maxfev": cap_nm, "xatol": 1e-3, "fatol": 1e-5})
            dt = time.perf_counter() - t0
            rmse = float(np.sqrt(np.mean((res.x - x_true) ** 2)))
            ok = (res.fun <= R_SUCCESS) or (rmse <= RMSE_SUCCESS)
            nm_evals.append(float(cnt[0]))
            nm_times.append(dt)
            nm_rmse.append(rmse)
            nm_R.append(float(res.fun))
            nm_ok.append(ok)
        rows.append(_summarize("Nelder-Mead", P, nm_evals, nm_times, nm_rmse, nm_R, nm_ok, f"n={n_nm}, cap={cap_nm}"))

        # --- 4. Differential Evolution (standard PED black-box search) ---
        n_de = 5 if P <= 6 else (3 if P == 20 else 2)
        cap_de = 240 if P <= 6 else (300 if P == 20 else 320)
        de_evals, de_times, de_rmse, de_R, de_ok = [], [], [], [], []
        for s_idx in range(n_de):
            cnt = [0]
            def f_de(x):
                if cnt[0] >= cap_de:
                    return 1.5
                cnt[0] += 1
                return eval_fwd(x, coords)
            pop = max(4, min(6, max(2, 60 // max(P, 1))))
            maxit_de = max(3, cap_de // max(pop * P, 1))
            t0 = time.perf_counter()
            res = differential_evolution(f_de, bounds, maxiter=maxit_de, popsize=pop, tol=1e-3, seed=100 + s_idx, polish=False)
            dt = time.perf_counter() - t0
            rmse = float(np.sqrt(np.mean((res.x - x_true) ** 2)))
            ok = (res.fun <= R_SUCCESS) or (rmse <= RMSE_SUCCESS)
            de_evals.append(float(cnt[0]))
            de_times.append(dt)
            de_rmse.append(rmse)
            de_R.append(float(res.fun))
            de_ok.append(ok)
        rows.append(_summarize("DE (black-box)", P, de_evals, de_times, de_rmse, de_R, de_ok, f"n={n_de}, cap={cap_de}"))

        # --- 5. Grid search (P <= 3 only) ---
        if P == 2:
            g1 = np.linspace(x_true[0] - DELTA_BASIN, x_true[0] + DELTA_BASIN, 11)
            g2 = np.linspace(x_true[1] - DELTA_BASIN, x_true[1] + DELTA_BASIN, 11)
            t0 = time.perf_counter()
            best_f, best_x = 1e9, None
            cnt = 0
            for v1 in g1:
                for v2 in g2:
                    fv = eval_fwd(np.array([v1, v2]), coords)
                    cnt += 1
                    if fv < best_f:
                        best_f, best_x = fv, np.array([v1, v2])
            dt = time.perf_counter() - t0
            rmse = float(np.sqrt(np.mean((best_x - x_true) ** 2)))
            ok = (best_f <= R_SUCCESS) or (rmse <= RMSE_SUCCESS)
            rows.append(_summarize("Grid (11x11)", P, [float(cnt)], [dt], [rmse], [best_f], [ok], "P<=3 only"))

        print(f"--- P={P} done ---", flush=True)
        for r in [x for x in rows if x["P"] == P]:
            print(
                f"  {r['method']:16s} | evals={r['evals_med']:7.1f} | t={r['time_med_s']:6.2f}s | "
                f"R={r['R_med']:.2e} | rmse={r['rmse_med_A']:.4f} A | ok={r['success_rate']:.0%}",
                flush=True,
            )

    (OUT_DIR / "e_opt.json").write_text(json.dumps({
        "description": "E-OPT: Optimizer scaling on 42-atom Cu(001) (lmax=4, n=1050, 300 eV, fixed z_top)",
        "vg_equiv_fwd": vg_equiv,
        "t_fwd_s": t_fwd_ref,
        "t_vg_s": t_vg_ref,
        "basin_half_A": DELTA_BASIN,
        "rows": rows,
    }, indent=2) + "\n")
    fieldnames = sorted({k for r in rows for k in r.keys()})
    with (OUT_DIR / "e_opt.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"Saved {OUT_DIR / 'e_opt.json'} and .csv")
    plot_e_opt(rows)


def _summarize(method, P, evals, times, rmses, Rs, oks, note):
    return dict(
        method=method,
        P=int(P),
        n_starts=len(evals),
        evals_med=float(np.median(evals)),
        evals_q25=float(np.percentile(evals, 25)),
        evals_q75=float(np.percentile(evals, 75)),
        time_med_s=float(np.median(times)),
        rmse_med_A=float(np.median(rmses)),
        R_med=float(np.median(Rs)),
        success_rate=float(np.mean(oks)),
        note=note,
    )


def plot_e_opt(rows: list[dict]) -> None:
    apply_publication_style()
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.6), constrained_layout=True)

    styles = {
        "L-BFGS-B (AD)":  dict(color="#0072B2", marker="o", ls="-", lw=2.0),
        "L-BFGS-B (FD)":  dict(color="#D55E00", marker="s", ls="--", lw=1.7),
        "Nelder-Mead":    dict(color="#009E73", marker="^", ls="-.", lw=1.6),
        "DE (black-box)": dict(color="#CC79A7", marker="D", ls=":", lw=1.6),
        "Grid (11x11)":   dict(color="#555555", marker="*", ls="none"),
    }

    # (a) Forward-equivalent evaluations vs P
    ax = axes[0]
    for m, st in styles.items():
        pts = sorted([r for r in rows if r["method"] == m], key=lambda x: x["P"])
        if pts:
            xs = np.array([p["P"] for p in pts])
            ys = np.array([p["evals_med"] for p in pts])
            ax.loglog(xs, ys, label=m, ms=6.0 if m != "Grid (11x11)" else 9.5, **st)
    ax.set_title("(a) Forward-Equivalent Evals vs P", fontsize=10.6, fontweight="bold", pad=6)
    ax.set_xlabel("Free atomic-position parameters P")
    ax.set_ylabel("Median fwd-equiv evals (capped if stalled)")
    ax.set_xticks(P_LIST)
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=7.8, frameon=True, loc="upper left")

    # (b) Wall time vs P
    ax = axes[1]
    for m, st in styles.items():
        pts = sorted([r for r in rows if r["method"] == m], key=lambda x: x["P"])
        if pts:
            xs = np.array([p["P"] for p in pts])
            ys = np.array([p["time_med_s"] for p in pts])
            ax.loglog(xs, ys, label=m, ms=6.0 if m != "Grid (11x11)" else 9.5, **st)
    ax.set_title("(b) Median Wall Time vs P", fontsize=10.6, fontweight="bold", pad=6)
    ax.set_xlabel("Free atomic-position parameters P")
    ax.set_ylabel("Median wall time per start (s)")
    ax.set_xticks(P_LIST)
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.grid(True, which="both", alpha=0.25)

    # (c) Final Position RMSE vs P (shows AD converges to ~1e-4 A while black-box stalls!)
    ax = axes[2]
    for m, st in styles.items():
        pts = sorted([r for r in rows if r["method"] == m], key=lambda x: x["P"])
        if pts:
            xs = np.array([p["P"] for p in pts])
            ys = np.maximum(np.array([p["rmse_med_A"] for p in pts]), 1e-6)
            ax.loglog(xs, ys, label=m, ms=6.0 if m != "Grid (11x11)" else 9.5, **st)
            if m == "L-BFGS-B (AD)":
                for p in pts:
                    if p["P"] == 2:
                        ax.text(p["P"] * 1.15, max(p["rmse_med_A"], 1e-6) * 0.18, f"{int(round(100*p['success_rate']))}%", ha="left", va="top", fontsize=7.0, color="#0072B2", fontweight="bold")
                    else:
                        ax.text(p["P"], max(p["rmse_med_A"], 1e-6) * 0.48, f"{int(round(100*p['success_rate']))}%", ha="center", va="top", fontsize=7.0, color="#0072B2", fontweight="bold")
    ax.axhline(RMSE_SUCCESS, color="#888888", ls="--", lw=1.0, label="Success (0.015 Å)")
    ax.set_title("(c) Final Position RMSE vs P (AD % shown)", fontsize=10.6, fontweight="bold", pad=6)
    ax.set_xlabel("Free atomic-position parameters P")
    ax.set_ylabel("Median position RMSE (Å)")
    ax.set_xticks(P_LIST)
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=7.3, frameon=True, loc="lower right")

    fig.suptitle(
        "E-OPT: Exact Reverse-Mode AD vs FD & Black-Box Optimizers on 42-Atom Cu(001) (n=1,050, P = 2 → 120)",
        fontsize=12.2, fontweight="bold",
    )
    out = OUT_DIR / "e_opt_scaling.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
