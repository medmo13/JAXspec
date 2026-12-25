#!/usr/bin/env python3
"""Sprint 3B — E-REAL-2: Bilayer Graphene / SiC(0001) vs Razado-Colambo et al. Sci. Rep. 8, 10190 (2018).

Fits all 5 digitized C 1s (326.1 eV) azimuthal traces in benchmarks/data/blg_razado2018_fig6.txt
(polar angles 37.5, 32.7, 26.7, 20.2, 12.2 deg) using exact-AD continuous refinement on the
stored R=8 A AB & AA sublattice cases, augmented with a compact carbon buffer layer at d1 = 3.24 A
below the lower graphene sheet:
  - Explicit 5 x 30 unpolarized azimuthal grids (thlum = -55 deg)
  - Periodic Fourier interpolation over 120 deg
  - Joint continuous parameters: x = (d2, d1_buffer, phi0/twist_deg, V0_eV, U, lambda_A)
  - Compares AB vs AA vs AB+twist stacking (R_min error bars, target d2 = 3.48 +- 0.10 A)

Saves:
  benchmarks/results/e_real2_blg.json
  benchmarks/results/e_real2_blg.csv
  benchmarks/results/e_real2_blg.png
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
from scipy.optimize import minimize  # noqa: E402

from jaxspec import PEDSetup, UnifiedPED, load_case
from jaxspec.observables.geometry import theta_scan_eps_sets
from jaxspec.viz.plots import apply_publication_style

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "benchmarks" / "results"
CASES_DIR = Path(os.environ.get("JAXSPEC_MSSPEC_CASES", str(Path(__file__).resolve().parents[1] / "cases")))
EXP_FILE = ROOT / "benchmarks" / "data" / "blg_razado2018_fig6.txt"

THETA = np.array([37.5, 32.7, 26.7, 20.2, 12.2], dtype=np.float64)
N_AZ = 30
KE_EV = 326.1
D2_LIT = 3.48
D1_BUF = 3.24  # Buffer layer distance below lower graphene sheet (Razado-Colambo 2018)
PERIOD_DEG = 120.0
BUF_R_MAX = 3.0


def make_5trace_dirs_pols(thlum_deg: float = -55.0):
    """Build (5 * N_AZ, 3) detector dirs and (5 * N_AZ, 2, 3) unpolarized eps sets over 120 deg."""
    az_grid = np.linspace(0.0, PERIOD_DEG, N_AZ, endpoint=False)
    dirs_all, pols_all = [], []
    for th in THETA:
        for ph in az_grid:
            kd, ep = theta_scan_eps_sets([th], phi_deg=float(ph), th_light_deg=thlum_deg)
            dirs_all.append(kd[0])
            pols_all.append(ep[0])
    return np.asarray(dirs_all, dtype=np.float64), np.asarray(pols_all, dtype=np.float64)


def fourier_eval_np(samples: np.ndarray, psi: np.ndarray, period_deg: float = PERIOD_DEG) -> np.ndarray:
    """Periodic Fourier interpolation of (..., N) over period_deg at angles psi (deg)."""
    N = samples.shape[-1]
    c = np.fft.rfft(samples, axis=-1)
    h = np.arange(c.shape[-1])
    w = np.where((h == 0) | (h == N // 2), 1.0, 2.0)
    ph = np.exp(2j * np.pi * np.outer(psi / period_deg, h))
    return np.real(ph @ (c * w)) / N


def fourier_eval_jax(samples, psi, period_deg: float = PERIOD_DEG):
    N = samples.shape[-1]
    c = jnp.fft.rfft(samples, axis=-1)
    h = jnp.arange(c.shape[-1])
    w = jnp.where((h == 0) | (h == N // 2), 1.0, 2.0)
    ph = jnp.exp(2j * jnp.pi * jnp.outer(psi / period_deg, h))
    return jnp.real(ph @ (c * w)) / N


def _compact_buffer_ring(xy_bot: np.ndarray, z_buf: float, r_max: float = BUF_R_MAX) -> np.ndarray:
    """Compact graphene buffer-layer carbon ring (xy copied from lower sheet within r_max)."""
    rad = np.hypot(xy_bot[:, 0], xy_bot[:, 1])
    sel = xy_bot[rad <= r_max]
    return np.column_stack([sel[:, 0], sel[:, 1], np.full(len(sel), z_buf, dtype=np.float64)])


def build_sublattice_model(case_name: str, dirs_5: np.ndarray, pols_5: np.ndarray, lmax_cap: int = 6):
    """Load an R=8 BLG sublattice case with buffer ring and 5-trace dirs onto gpu_lu."""
    s_raw, _ = load_case(CASES_DIR / case_name, exact=True)
    t_base = [np.asarray(ti, complex)[: lmax_cap + 1] for ti in s_raw.t]
    pos_raw = np.asarray(s_raw.pos, dtype=np.float64)
    z0 = float(pos_raw[0, 2])
    top_raw = pos_raw[:, 2] > z0 + 1.5
    bot_raw = pos_raw[:, 2] < z0 - 1.5

    if "_bot" in case_name:
        bot_sheet_xy = pos_raw[np.abs(pos_raw[:, 2] - z0) < 0.5, :2]
        z_buf = z0 - D1_BUF
    else:
        bot_sheet_xy = pos_raw[bot_raw, :2]
        z_buf = float(np.min(pos_raw[bot_raw, 2])) - D1_BUF
    buf_pos = _compact_buffer_ring(bot_sheet_xy, z_buf=z_buf, r_max=BUF_R_MAX)
    pos = np.vstack([pos_raw, buf_pos])
    t_c = np.asarray(t_base[1], complex)
    t_tr = t_base + [t_c.copy() for _ in range(len(buf_pos))]

    top_mask = np.concatenate([top_raw, np.zeros(len(buf_pos), dtype=bool)])
    bot_mask = np.concatenate([bot_raw, np.zeros(len(buf_pos), dtype=bool)])
    buf_mask = np.concatenate([np.zeros(len(pos_raw), dtype=bool), np.ones(len(buf_pos), dtype=bool)])

    setup = PEDSetup(
        pos=pos,
        lmax=np.full(len(pos), lmax_cap, dtype=int),
        t=t_tr,
        k=s_raw.k,
        li=s_raw.li,
        rad=s_raw.rad,
        dirs=dirs_5,
        pols=pols_5,
        gamma=s_raw.gamma,
        z_top=float(np.max(pos[:, 2])) + 0.5,
        U=np.zeros(len(pos), dtype=np.float64),
        initl=s_raw.initl,
    )
    m = UnifiedPED(setup, solver="gpu_lu", n_refine=1, damping="complex")
    p0 = m.params()
    # Pre-compile a single forward+vjp helper per sublattice (no re-JIT per optimizer iteration!)
    dev = m.device

    def _dot_sub(pos_j, q_j, U_j, rest, ct_j):
        p = dict(rest, pos=pos_j, q=q_j, U=U_j)
        I = m.intensity(p)
        return jnp.dot(I, ct_j)

    dot_grad = jax.jit(jax.grad(_dot_sub, argnums=(0, 1, 2)))
    return {
        "name": case_name,
        "model": m,
        "p0": p0,
        "rest": {k: v for k, v in p0.items() if k not in ("pos", "q", "U")},
        "dot_grad": dot_grad,
        "device": dev,
        "top_mask": top_mask,
        "bot_mask": bot_mask,
        "buf_mask": buf_mask,
        "q0": float(np.real(s_raw.k)),
    }


def run_stacking_fit(
    stack: str,
    az_exp: np.ndarray,
    Y_exp: np.ndarray,
    dirs_5: np.ndarray,
    pols_5: np.ndarray,
    allow_twist: bool = False,
    cached_scan=None,
):
    """Compute (5, N_AZ) sublattice patterns and run joint AD fit of (d2, d1, phi0, V0, U, lambda)."""
    if stack == "ab":
        names = ["blg_ab_top_azl_R8", "blg_ab_topB_azl_R8", "blg_ab_bot_azl_R8", "blg_ab_botB_azl_R8"]
    else:
        names = ["blg_aa_top_azl_R8", "blg_aa_bot_azl_R8"]

    sub_models = [build_sublattice_model(nm, dirs_5, pols_5, lmax_cap=6) for nm in names]
    q0_ref = sub_models[0]["q0"]
    n_buf = int(np.sum(sub_models[0]["buf_mask"]))
    print(
        f"[E-REAL-2 {stack.upper()}{'+twist' if allow_twist else ''}] "
        f"loaded {len(names)} sublattices, nat={len(sub_models[0]['p0']['pos'])} (buf={n_buf}), "
        f"n={sub_models[0]['model'].n}, n_az={N_AZ}",
        flush=True,
    )

    def _shift_pos(entry, d2: float, d1: float) -> np.ndarray:
        dd2 = d2 - D2_LIT
        dd1 = d1 - D1_BUF
        pos = np.asarray(entry["p0"]["pos"], dtype=np.float64).copy()
        if "_bot" in entry["name"]:
            pos[entry["top_mask"], 2] += dd2
            pos[entry["buf_mask"], 2] -= dd1
        else:
            pos[entry["bot_mask"], 2] -= dd2
            pos[entry["buf_mask"], 2] -= dd2 + dd1
        return pos

    def eval_sub_pats(d2: float, d1: float, v0: float, U_val: float) -> dict[str, np.ndarray]:
        q_val = float(np.sqrt(max(q0_ref**2 + v0 / 3.80998, 1.0)))
        pats = {}
        for entry in sub_models:
            pos = _shift_pos(entry, d2, d1)
            u_arr = np.full(len(pos), U_val, dtype=np.float64)
            u_arr[0] = 0.0
            p = dict(
                entry["p0"],
                pos=jax.device_put(pos, entry["device"]),
                q=jax.device_put(jnp.asarray(q_val), entry["device"]),
                U=jax.device_put(u_arr, entry["device"]),
            )
            pats[entry["name"]] = np.asarray(entry["model"].forward(p), dtype=np.float64).reshape(5, N_AZ)
        return pats

    def merge_top_bot(pats: dict[str, np.ndarray]):
        if stack == "ab":
            return pats[names[0]] + pats[names[1]], pats[names[2]] + pats[names[3]]
        half = N_AZ // 2
        top = pats[names[0]] + np.roll(pats[names[0]], -half, axis=1)
        bot = pats[names[1]] + np.roll(pats[names[1]], -half, axis=1)
        return top, bot

    def combine(top, bot, d2: float, lam: float, v0: float):
        u = v0 / (KE_EV + v0)
        thi = np.arcsin(np.sqrt(np.clip(np.sin(np.radians(THETA)) ** 2 * (1.0 - u), 0.0, 1.0)))
        rho = np.exp(-d2 / (lam * np.cos(thi)))
        return top + rho[:, None] * bot

    def best_align(P):
        best = None
        for sgn in (1.0, -1.0):
            for phi0 in np.arange(0.0, PERIOD_DEG, 1.0):
                psi = sgn * (az_exp - phi0)
                Rk = np.empty(5)
                preds = []
                for k in range(5):
                    mk = fourier_eval_np(P[k], psi)
                    A = np.stack([mk, np.ones_like(mk)], axis=1)
                    coef = np.linalg.lstsq(A, Y_exp[:, k], rcond=None)[0]
                    pr = A @ coef
                    r = pr - Y_exp[:, k]
                    Rk[k] = float(r @ r / np.sum((Y_exp[:, k] - Y_exp[:, k].mean()) ** 2))
                    preds.append(pr)
                Rm = float(Rk.mean())
                if best is None or Rm < best[0]:
                    best = (Rm, phi0, sgn, Rk, np.stack(preds, axis=1))
        return best

    # Scan d2 in [3.20, 3.80] step 0.08 to lock global (phi0, mirror) basin (reuse across ab / ab+twist)
    t0 = time.perf_counter()
    if cached_scan is not None:
        scan_Rs, best_d2_info = cached_scan
    else:
        d2_scan = np.arange(3.20, 3.81, 0.08)
        scan_Rs = []
        best_d2_info = None
        for d2_v in d2_scan:
            pats = eval_sub_pats(float(d2_v), D1_BUF, 0.0, 0.004)
            top, bot = merge_top_bot(pats)
            P = combine(top, bot, float(d2_v), 7.0, 0.0)
            Rm, phi0, sgn, Rk, preds = best_align(P)
            scan_Rs.append((float(d2_v), Rm))
            print(f"  [scan {stack}] d2={d2_v:.2f} A -> R={Rm:.4f} (phi0={phi0:.0f}°, sgn={int(sgn)})", flush=True)
            if best_d2_info is None or Rm < best_d2_info[0]:
                best_d2_info = (Rm, float(d2_v), phi0, sgn, Rk, preds)

    _, d2_init, phi0_init, sgn_opt, _, _ = best_d2_info

    az_j = jnp.asarray(az_exp, dtype=jnp.float64)
    Y_j = jnp.asarray(Y_exp, dtype=jnp.float64)
    th_rad = jnp.radians(THETA)

    def outer_loss(P_dict, d2_j, phi0_j, v0_j, lam_j):
        if stack == "ab":
            top = P_dict[names[0]] + P_dict[names[1]]
            bot = P_dict[names[2]] + P_dict[names[3]]
        else:
            half = N_AZ // 2
            top = P_dict[names[0]] + jnp.roll(P_dict[names[0]], -half, axis=1)
            bot = P_dict[names[1]] + jnp.roll(P_dict[names[1]], -half, axis=1)
        uj = v0_j / (KE_EV + v0_j)
        th_j = jnp.arcsin(jnp.sqrt(jnp.clip(jnp.sin(th_rad) ** 2 * (1.0 - uj), 1e-6, 1.0 - 1e-6)))
        rh = jnp.exp(-d2_j / (lam_j * jnp.cos(th_j)))
        P_tot = top + rh[:, None] * bot
        ps = sgn_opt * (az_j - phi0_j)
        total = 0.0
        for k in range(5):
            mk = fourier_eval_jax(P_tot[k], ps)
            yk = Y_j[:, k]
            A = jnp.stack([mk, jnp.ones_like(mk)], axis=1)
            pr = A @ jnp.linalg.solve(A.T @ A, A.T @ yk)
            total = total + jnp.sum((pr - yk) ** 2) / jnp.sum((yk - jnp.mean(yk)) ** 2)
        return total / 5.0

    outer_vg = jax.jit(jax.value_and_grad(outer_loss, argnums=(0, 1, 2, 3, 4)))

    def loss_and_grad_x(x):
        d2, d1, phi0, v0, U_val, lam = [float(v) for v in x]
        q_val = float(np.sqrt(max(q0_ref**2 + v0 / 3.80998, 1.0)))
        pats = eval_sub_pats(d2, d1, v0, U_val)
        P_j = {k: jnp.asarray(v) for k, v in pats.items()}
        L_j, (ct_P, g_d2_o, g_phi0, g_v0_o, g_lam) = outer_vg(
            P_j, jnp.asarray(d2), jnp.asarray(phi0), jnp.asarray(v0), jnp.asarray(lam)
        )
        g_d2 = float(g_d2_o)
        g_d1 = 0.0
        g_v0 = float(g_v0_o)
        g_U = 0.0
        dq_dv0 = 0.5 / (3.80998 * max(q_val, 1e-6))

        for entry in sub_models:
            ct = np.asarray(ct_P[entry["name"]], dtype=np.float64).reshape(-1)
            pos = _shift_pos(entry, d2, d1)
            u_arr = np.full(len(pos), U_val, dtype=np.float64)
            u_arr[0] = 0.0
            with jax.default_device(entry["device"]):
                gp_j, gq_j, gU_j = entry["dot_grad"](
                    jax.device_put(pos, entry["device"]),
                    jax.device_put(jnp.asarray(q_val), entry["device"]),
                    jax.device_put(u_arr, entry["device"]),
                    entry["rest"],
                    jax.device_put(ct, entry["device"]),
                )
                jax.block_until_ready((gp_j, gq_j, gU_j))
            gp = np.asarray(gp_j, dtype=np.float64)
            if "_bot" in entry["name"]:
                g_d2 += float(np.sum(gp[entry["top_mask"], 2]))
                g_d1 -= float(np.sum(gp[entry["buf_mask"], 2]))
            else:
                g_d2 -= float(np.sum(gp[entry["bot_mask"], 2]) + np.sum(gp[entry["buf_mask"], 2]))
                g_d1 -= float(np.sum(gp[entry["buf_mask"], 2]))
            g_v0 += float(gq_j) * dq_dv0
            g_U += float(np.sum(np.asarray(gU_j)[1:]))

        return float(L_j), np.array([g_d2, g_d1, float(g_phi0), g_v0, g_U, float(g_lam)], dtype=np.float64)

    x0 = np.array([d2_init, D1_BUF, phi0_init, 0.0, 0.004, 7.0], dtype=np.float64)
    phi_lo, phi_hi = (phi0_init - 25.0, phi0_init + 25.0) if allow_twist else (phi0_init - 3.0, phi0_init + 3.0)
    lo = np.array([3.15, 2.95, phi_lo, -6.0, 0.0005, 4.5], dtype=np.float64)
    hi = np.array([3.85, 3.55, phi_hi, 6.0, 0.025, 11.0], dtype=np.float64)
    scale = hi - lo
    u0 = np.clip((x0 - lo) / scale, 0.0, 1.0)
    tag = f"{stack}_twist" if allow_twist else stack
    ev_count = [0]

    def fg_u(u):
        ev_count[0] += 1
        x = lo + u * scale
        L, g = loss_and_grad_x(x)
        print(
            f"  [opt {tag} #{ev_count[0]:02d}] R={L:.4f} | d2={x[0]:.3f} d1={x[1]:.3f} "
            f"phi0={x[2]:.1f}° V0={x[3]:+.2f} U={x[4]:.4f} lam={x[5]:.2f}",
            flush=True,
        )
        return L, g * scale

    res = minimize(
        fg_u, u0, method="L-BFGS-B", jac=True, bounds=[(0.0, 1.0)] * 6,
        options=dict(maxiter=12, ftol=1e-6, gtol=1e-4),
    )
    wall = time.perf_counter() - t0
    xf = lo + res.x * scale
    pats_f = eval_sub_pats(float(xf[0]), float(xf[1]), float(xf[3]), float(xf[4]))
    top_f, bot_f = merge_top_bot(pats_f)
    P_f = combine(top_f, bot_f, float(xf[0]), float(xf[5]), float(xf[3]))

    psi_f = sgn_opt * (az_exp - float(xf[2]))
    Rk_f, preds_f = [], []
    for k in range(5):
        mk = fourier_eval_np(P_f[k], psi_f)
        A = np.stack([mk, np.ones_like(mk)], axis=1)
        pr = A @ np.linalg.lstsq(A, Y_exp[:, k], rcond=None)[0]
        r = pr - Y_exp[:, k]
        Rk_f.append(float(r @ r / np.sum((Y_exp[:, k] - Y_exp[:, k].mean()) ** 2)))
        preds_f.append(pr)
    preds_f = np.stack(preds_f, axis=1)
    R_f = float(np.mean(Rk_f))

    # d2 uncertainty from scan curvature (R_min rule)
    d2_vals = np.array([v[0] for v in scan_Rs])
    r_vals = np.array([v[1] for v in scan_Rs])
    c_poly = np.polyfit(d2_vals - xf[0], r_vals, 2)
    d2_sd = float(np.sqrt(max(R_f * 0.05 / max(c_poly[0], 1e-4), 1e-5)))

    tag = f"{stack}_twist" if allow_twist else stack
    row = dict(
        model=tag, stack=stack, twisted=allow_twist, R=R_f,
        d2_A=float(xf[0]), d2_sd_A=d2_sd, d1_buf_A=float(xf[1]),
        phi0_deg=float(xf[2]), mirror=int(sgn_opt),
        V0_eV=float(xf[3]), U_A2=float(xf[4]), lambda_A=float(xf[5]),
        n_iter=int(res.nit), n_fev=int(res.nfev), wall_s=wall,
        **{f"R_{t:.1f}": float(v) for t, v in zip(THETA, Rk_f)},
    )
    print(
        f"[E-REAL-2 {tag:8s}] R={R_f:.4f} | d2={xf[0]:.3f}±{d2_sd:.3f} A (lit 3.48±0.10) | "
        f"d1={xf[1]:.3f} A phi0={xf[2]:.1f}° V0={xf[3]:+.2f} eV U={xf[4]:.4f} lam={xf[5]:.2f} A | "
        f"nit={res.nit} {wall:.1f}s",
        flush=True,
    )
    return row, scan_Rs, preds_f, (scan_Rs, best_d2_info)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    d = np.loadtxt(EXP_FILE)
    az, Y = d[:, 0], d[:, 1:]
    dirs_5, pols_5 = make_5trace_dirs_pols(thlum_deg=-55.0)

    rows = []
    scans = {}
    preds = {}
    scan_cache = {}
    for stack, tw in [("ab", False), ("aa", False), ("ab", True)]:
        row, sc, pr, cval = run_stacking_fit(
            stack, az, Y, dirs_5, pols_5, allow_twist=tw, cached_scan=scan_cache.get(stack)
        )
        scan_cache[stack] = cval
        rows.append(row)
        scans[row["model"]] = sc
        preds[row["model"]] = pr

    best = min(rows, key=lambda r: r["R"])
    ab_R = next(r["R"] for r in rows if r["model"] == "ab")
    aa_R = next(r["R"] for r in rows if r["model"] == "aa")
    (OUT_DIR / "e_real2_blg.json").write_text(json.dumps({
        "description": "E-REAL-2: Bilayer graphene / SiC(0001) C 1s (326.1 eV) vs Razado-Colambo 2018 Fig. 6",
        "lit_d2_A": D2_LIT, "lit_d2_sd_A": 0.10, "buffer_d1_init_A": D1_BUF,
        "buffer_r_max_A": BUF_R_MAX, "lmax_cap": 6, "n_az": N_AZ,
        "ab_vs_aa_delta_R": aa_R - ab_R,
        "rows": rows,
        "scans": {k: [[float(a), float(b)] for a, b in v] for k, v in scans.items()},
    }, indent=2) + "\n")
    with (OUT_DIR / "e_real2_blg.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # Clean 3-panel figure
    apply_publication_style()
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.7), constrained_layout=True)

    # (a) 5 azimuthal traces: experiment vs best AD fit
    ax = axes[0]
    p_best = preds[best["model"]]
    for k in range(5):
        off = k * 1.1
        yk = (Y[:, k] - Y[:, k].mean()) / (np.std(Y[:, k]) + 1e-12) * 0.25 + off
        pk = (p_best[:, k] - Y[:, k].mean()) / (np.std(Y[:, k]) + 1e-12) * 0.25 + off
        ax.plot(az, yk, color="#222222", lw=1.0, alpha=0.8, label="Razado-Colambo 2018" if k == 0 else None)
        ax.plot(az, pk, color="#0072B2", lw=1.35, label=f"JAXspec ({best['model'].upper()})" if k == 0 else None)
        ax.text(az[-1] + 1.5, off, f"{THETA[k]:.1f}°", va="center", fontsize=7.5)
    ax.set_title("(a) 5 Polar Traces (C 1s, 326.1 eV)", fontsize=10.3, fontweight="bold", pad=6)
    ax.set_xlabel("Azimuth φ (deg)")
    ax.set_ylabel("Normalized intensity (stacked)")
    ax.set_xlim(az[0], az[-1] + 14)
    ax.legend(fontsize=7.6, frameon=True, loc="upper left")
    ax.grid(True, alpha=0.25)

    # (b) d2 scan landscape: AB vs AA
    ax = axes[1]
    for mkey, lbl, col, ls in [("ab", "AB stacking", "#0072B2", "-"), ("aa", "AA stacking", "#D55E00", "--")]:
        sc = np.array(scans[mkey])
        ax.plot(sc[:, 0], sc[:, 1], marker="o", ms=4.5, color=col, ls=ls, lw=1.8, label=lbl)
    ax.axvline(D2_LIT, color="#009E73", ls=":", lw=1.5, label="Lit. d₂ = 3.48 ± 0.10 Å")
    ax.axvspan(D2_LIT - 0.10, D2_LIT + 0.10, color="#009E73", alpha=0.12)
    ax.set_title("(b) Interlayer Spacing d₂ Landscape", fontsize=10.3, fontweight="bold", pad=6)
    ax.set_xlabel("Interlayer spacing d₂ (Å)")
    ax.set_ylabel("Mean R-factor (5 traces)")
    ax.legend(fontsize=7.8, frameon=True, loc="best")
    ax.grid(True, alpha=0.25)

    # (c) Stacking comparison bar chart (AB vs AA vs AB+twist)
    ax = axes[2]
    xs = np.arange(len(rows))
    Rs = [r["R"] for r in rows]
    cols = ["#0072B2", "#D55E00", "#009E73"]
    bars = ax.bar(xs, Rs, width=0.55, color=cols[: len(rows)], edgecolor="#444444", lw=0.6)
    ax.set_xticks(xs)
    ax.set_xticklabels([r["model"].upper().replace("_", "\n+") for r in rows], fontsize=9.0)
    ax.set_ylabel("Mean R-factor (5 traces)")
    ax.set_title("(c) Stacking Discrimination (AD-Refined)", fontsize=10.3, fontweight="bold", pad=6)
    ax.set_ylim(0, max(Rs) * 1.38)
    for b, r in zip(bars, rows):
        ax.text(
            b.get_x() + b.get_width() / 2, r["R"] + 0.015 * max(Rs),
            f"R={r['R']:.3f}\nd₂={r['d2_A']:.2f} Å", ha="center", va="bottom", fontsize=7.6,
        )
    ax.grid(True, axis="y", alpha=0.25)

    fig.suptitle(
        "E-REAL-2: Bilayer Graphene / SiC(0001) — Joint AD Refinement vs Razado-Colambo 2018",
        fontsize=12.1, fontweight="bold",
    )
    out = OUT_DIR / "e_real2_blg.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
