#!/usr/bin/env python3
"""Sprint 3A — E-IC: No-Inverse-Crime Synthetic Validation & Cramér-Rao Coverage.

Truth data (FRESH Fortran MsSpec, zero stale files, inside .cache/ref_codes/msspec/e_ic/):
  - Displaced Cu(001) geometry (12 continuous coordinates: dx, dy, dz of 4 NN scatterers)
  - Truth Phagen phase shifts (hedin_lundqvist_complex, computed AT displaced truth!)
  - 41 polar angles x 2 azimuths (0 deg, 45 deg) = 82 observations, 200 eV, unpol -55 deg
  - ALSO runs a 26-atom (+1.5 A outer shell) MsSpec truncation check to quantify cluster-truncation bias!

Fit model (deliberate genuine model mismatch — ZERO inverse crime!):
  - Frozen Phagen phase shifts computed at the UNDISPLACED ideal starting geometry
  - JAXspec default damping='complex' (exact h_l(k_tilde r))

Poisson noise levels: 1e5, 1e6, 1e7 total counts, 8 draws each (24 full L-BFGS-B fits).
Reports: mean bias, empirical std, Gauss-Newton sigma_GN, z-scores, 1-sigma & 2-sigma coverage.

Saves:
  benchmarks/results/e_ic.json
  benchmarks/results/e_ic.csv
  benchmarks/results/e_ic_no_inverse_crime.png
"""
from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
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

from jaxspec import PEDSetup, UnifiedPED
from jaxspec.inverse.uq import cramer_rao_bounds
from jaxspec.io import read_clu, read_tl
from jaxspec.observables.geometry import theta_scan_eps_sets
from jaxspec.viz.plots import apply_publication_style

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "benchmarks" / "results"
MS_DIR = ROOT / ".cache" / "ref_codes" / "msspec" / "e_ic"
MSSPEC_PY = os.environ.get("MSSPEC_PYTHON", "python3")
MSSPEC_SRC = os.environ.get("MSSPEC_SRC", "")

A_CU = 3.6149
KE_EV = 200.0
MFP = 10.0
LMAX = 10  # Fast, converged at 200 eV for 3-code parity & 24 fits!
TH_GRID = np.arange(0.0, 81.0, 2.0)  # 41 angles
PH_LIST = [0.0, 45.0]                # 2 azimuths -> 82 observations
COUNTS_LIST = [1e5, 1e6, 1e7]
N_DRAWS = 8

# Displacements of the 4 nearest-neighbor scatterers (atoms 1..4 at z=a/2) in Angstroms
NN_DISP = np.array([
    [+0.045, -0.025, +0.050],
    [-0.040, +0.030, +0.035],
    [+0.020, +0.055, -0.040],
    [-0.030, -0.045, +0.045],
], dtype=np.float64)


def make_cu_fit_cluster():
    """14-atom fcc(001) Cu fit cluster (radius ~3.62 A)."""
    a = A_CU
    pts = [
        (0.0, 0.0, 0.0),  # 0: emitter
        (-a / 2, 0.0, a / 2), (a / 2, 0.0, a / 2), (0.0, -a / 2, a / 2), (0.0, a / 2, a / 2),  # 1..4: 4 NN
        (0.0, 0.0, a), (-a / 2, -a / 2, a), (-a / 2, a / 2, a), (a / 2, -a / 2, a), (a / 2, a / 2, a),
        (-a, 0.0, a), (a, 0.0, a), (0.0, -a, a), (0.0, a, a),
    ]
    return np.array(pts, dtype=np.float64)


def make_cu_truth_cluster(disp: np.ndarray):
    """Larger (+1.5 A radius, ~22-25 atoms, fits Phagen RDX_) Cu(001) truth cluster with displaced 4 NN."""
    a = A_CU
    base = make_cu_fit_cluster()
    base[1:5] += disp
    seen = set((round(p[0], 3), round(p[1], 3), round(p[2], 3)) for p in base)
    extras = []
    # Add outer coordination shell atoms around the 14-atom fit cluster (still within Phagen RDX_)
    candidates = [
        (-a, -a/2, a/2), (-a, a/2, a/2), (a, -a/2, a/2), (a, a/2, a/2),
        (-a/2, -a, a/2), (a/2, -a, a/2), (-a/2, a, a/2), (a/2, a, a/2),
        (-a, -a, a), (-a, a, a), (a, -a, a), (a, a, a),
    ]
    for x, y, z in candidates:
        key = (round(x, 3), round(y, 3), round(z, 3))
        if key not in seen:
            extras.append((x, y, z))
            seen.add(key)
    return np.vstack([base, np.array(extras, dtype=np.float64)])


def generate_fresh_msspec_data():
    """Run fresh Fortran MsSpec for:
      1) 14-atom displaced truth cluster (truth Phagen phases AT displaced geometry)
      2) 14-atom undisplaced ideal fit cluster -> frozen start-geometry Phagen t_l
      3) 26-atom larger displaced cluster (+1.5 A outer shell) -> truncation-bias audit
    """
    if MS_DIR.exists():
        shutil.rmtree(MS_DIR)
    MS_DIR.mkdir(parents=True, exist_ok=True)
    pos_fit = make_cu_fit_cluster()
    pos_disp14 = pos_fit.copy()
    pos_disp14[1:5] += NN_DISP
    pos_truth26 = make_cu_truth_cluster(NN_DISP)
    np.savez(
        MS_DIR / "geoms.npz",
        pos_fit=pos_fit, pos_disp14=pos_disp14, pos_truth26=pos_truth26,
        nn_disp=NN_DISP, th=TH_GRID, ph=np.array(PH_LIST),
    )

    helper = f"""
import os, numpy as np
if not hasattr(np, 'chararray'):
    np.chararray = np.char.chararray
from ase import Atoms
from msspec.calculator import MSSPEC

g = np.load('geoms.npz')
th = g['th']
ph_list = g['ph']

def parse_res(path):
    cs = []
    for line in open(path).read().splitlines():
        toks = line.split()
        if len(toks) == 6:
            try:
                if int(toks[0]) == -1:
                    cs.append(float(toks[5]))
            except ValueError:
                pass
    return np.array(cs, dtype=float)

def run_one(tag, pos):
    os.makedirs(tag, exist_ok=True)
    cwd = os.getcwd()
    os.chdir(tag)
    try:
        cl = Atoms('Cu' * len(pos), positions=pos)
        cl.absorber = 0
        cl.set_cell([30.0, 30.0, 30.0])
        for at in cl:
            at.tag = at.index
        calc = MSSPEC(spectroscopy='PED', algorithm='inversion', folder='calc')
        calc.set_atoms(cl)
        calc.tmatrix_parameters.exchange_correlation = 'hedin_lundqvist_complex'
        calc.tmatrix_parameters.potential = 'muffin_tin'
        calc.tmatrix_parameters.lmax_mode = 'imposed'
        calc.tmatrix_parameters.lmaxt = {LMAX}
        calc.calculation_parameters.vibrational_damping = None
        calc.calculation_parameters.mean_free_path = {MFP}
        calc.source_parameters.theta = -55.0
        calc.source_parameters.phi = 0.0
        I_all = []
        for ph in ph_list:
            calc.get_theta_scan(level='3s', kinetic_energy={KE_EV}, theta=th, phi=float(ph))
            I_all.append(parse_res('calc/output/results.dat'))
        np.save('I_' + tag + '.npy', np.concatenate(I_all))
        print(f'MS_OK {{tag}} nat={{len(pos)}} len={{sum(len(x) for x in I_all)}}', flush=True)
    finally:
        os.chdir(cwd)

run_one('truth14', g['pos_disp14'])
run_one('fit0', g['pos_fit'])
run_one('truth26', g['pos_truth26'])
"""
    (MS_DIR / "gen.py").write_text(helper)
    env = dict(os.environ)
    env["PYTHONPATH"] = MSSPEC_SRC
    env["OPENBLAS_NUM_THREADS"] = "4"
    env["OMP_NUM_THREADS"] = "4"
    t0 = time.perf_counter()
    proc = subprocess.run([MSSPEC_PY, "gen.py"], cwd=MS_DIR, env=env, capture_output=True, text=True, timeout=300)
    if proc.returncode != 0:
        raise RuntimeError(f"Fresh MsSpec E-IC generation failed:\n{proc.stderr[-1000:]}")
    dt = time.perf_counter() - t0
    for l in proc.stdout.splitlines():
        if "MS_OK" in l:
            print(f"[E-IC MsSpec] {l}", flush=True)
    print(f"[E-IC MsSpec] total wall={dt:.2f}s", flush=True)
    return pos_fit, pos_truth26, np.load(MS_DIR / "truth14" / "I_truth14.npy"), np.load(MS_DIR / "truth26" / "I_truth26.npy")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pos_fit0, pos_truth26, I_truth, I_truth26 = generate_fresh_msspec_data()

    # Load FROZEN start-geometry Phagen t_l (computed at undisplaced 14-atom fit cluster!)
    clu0 = read_clu(MS_DIR / "fit0" / "calc" / "output" / "cluster.clu")
    tl0 = read_tl(MS_DIR / "fit0" / "calc" / "output" / "tmatrix.tl")
    order0 = np.argsort(clu0["proto"], kind="stable")
    pos_c0 = clu0["pos"].astype(np.float64)[order0]
    proto0 = clu0["proto"][order0]
    # Map atom indices 1..4 in pos_c0 (nearest neighbors to emitter at z=a/2)
    d_orig = np.linalg.norm(pos_c0 - pos_c0[0], axis=1)
    nn_idx = [int(i) for i in np.argsort(d_orig) if i != 0][:4]
    # Match each nn_idx to the exact same NN_DISP vector by coordinate lookup against pos_fit0[1:5]
    x_true = np.zeros(12, dtype=np.float64)
    x_init = np.zeros(12, dtype=np.float64)
    for k, ci in enumerate(nn_idx):
        j = int(np.argmin(np.linalg.norm(pos_fit0[1:5] - pos_c0[ci], axis=1)))
        x_init[3 * k : 3 * k + 3] = pos_c0[ci]
        x_true[3 * k : 3 * k + 3] = pos_c0[ci] + NN_DISP[j]

    tl_type = np.stack(tl0["t"], axis=0)
    k_phagen = float(tl0["k"].real)
    kd_list, ep_list = [], []
    for ph in PH_LIST:
        kd, ep = theta_scan_eps_sets(TH_GRID, ph, -55.0)
        kd_list.append(kd)
        ep_list.append(ep)
    dirs = np.concatenate(kd_list, axis=0)
    pols = np.concatenate(ep_list, axis=0)
    z_top_fixed = float(pos_c0[:, 2].max()) + 0.5  # Fixed plane above NN atoms -> zero z_surf kink!

    setup = PEDSetup(
        pos=pos_c0,
        lmax=np.full(len(pos_c0), LMAX, dtype=int),
        t=[tl_type[p] for p in proto0],
        k=k_phagen + 1j * (0.5 / MFP),
        li=0,
        rad=(0.0, 1.0),
        dirs=dirs,
        pols=pols,
        gamma=0.5 / MFP,
        z_top=z_top_fixed,
        U=None,
        initl=2,
    )
    model = UnifiedPED(setup, solver="lu", mixed=True, n_refine=1)
    assert model.damping == "complex"
    p0 = model.params()

    # Vectorized intensity(x) + Poisson NLL(x) + exact Jacobian via JAX
    nn_arr = jnp.asarray(nn_idx)
    pos_base = jnp.asarray(pos_c0, dtype=jnp.float64)

    def intensity_from_x(x):
        pos = pos_base.at[nn_arr].set(x.reshape(4, 3))
        return model.intensity(dict(p0, pos=pos))

    with jax.default_device(model.device):
        jac_fn = jax.jit(jax.jacrev(intensity_from_x))
        fwd_fn = jax.jit(intensity_from_x)

    I0_check = np.asarray(fwd_fn(jnp.asarray(x_init)))
    # Check mismatch at x_true (captures genuine cluster-size + frozen-phase model mismatch!)
    I_fit_at_true = np.asarray(fwd_fn(jnp.asarray(x_true)))
    _r = lambda a, b: float(
        np.sum(((a / a.mean() - 1) - (b / b.mean() - 1)) ** 2)
        / np.sum((a / a.mean() - 1) ** 2 + (b / b.mean() - 1) ** 2)
    )
    r_mismatch = _r(I_fit_at_true, I_truth)
    r_trunc26 = _r(I_fit_at_true, I_truth26)
    print(
        f"[E-IC setup] n_fit={len(pos_c0)} at (n={model.n}), n_obs={len(I_truth)}, n_par=12 | "
        f"frozen-phase mismatch R0={r_mismatch:.4e} | 26-at truncation R_trunc={r_trunc26:.4f}",
        flush=True,
    )

    rng = np.random.default_rng(2026)
    p_truth = I_truth / np.sum(I_truth)
    bounds = [(xi - 0.15, xi + 0.15) for xi in x_init]

    all_records = []
    summary_rows = []
    rep_plot = None

    for n_cnt in COUNTS_LIST:
        errs_all = []
        sig_gn_all = []
        z_all = []
        r_finals = []
        for draw in range(N_DRAWS):
            counts = rng.poisson(n_cnt * p_truth).astype(np.float64)
            sig_y = np.sqrt(np.maximum(counts, 1.0))
            y_j = jnp.asarray(counts, dtype=jnp.float64)
            s_j = jnp.asarray(sig_y, dtype=jnp.float64)

            def chi2_loss(x):
                I_m = intensity_from_x(x)
                scale = jnp.sum(y_j * I_m / (s_j**2)) / (jnp.sum((I_m / s_j) ** 2) + 1e-30)
                return 0.5 * jnp.sum(((scale * I_m - y_j) / s_j) ** 2)

            with jax.default_device(model.device):
                vg_fn = jax.jit(jax.value_and_grad(chi2_loss))

            def fun(x):
                v, g = vg_fn(jnp.asarray(x, dtype=jnp.float64))
                return float(v), np.asarray(g, dtype=np.float64)

            res = minimize(fun, x_init, method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": 60, "ftol": 1e-12, "gtol": 1e-8})
            x_hat = res.x
            I_hat = np.asarray(fwd_fn(jnp.asarray(x_hat)))
            scale_hat = float(np.sum(counts * I_hat / sig_y**2) / np.sum((I_hat / sig_y) ** 2))
            J_hat = scale_hat * np.asarray(jac_fn(jnp.asarray(x_hat)), dtype=np.float64)
            sd_gn, _, cond = cramer_rao_bounds(J_hat, sig_y)

            err = x_hat - x_true
            z = err / np.maximum(sd_gn, 1e-12)
            chi2_red = float(np.sum(((scale_hat * I_hat - counts) / sig_y) ** 2) / (len(counts) - 12))
            r_fit = float(
                np.sum(((I_hat / I_hat.mean() - 1) - (counts / counts.mean() - 1)) ** 2)
                / np.sum((I_hat / I_hat.mean() - 1) ** 2 + (counts / counts.mean() - 1) ** 2)
            )
            errs_all.append(err)
            sig_gn_all.append(sd_gn)
            z_all.append(z)
            r_finals.append(r_fit)
            all_records.append(dict(
                counts=n_cnt, draw=draw, R_fit=r_fit, chi2_red=chi2_red,
                cond_F=cond, rmse_A=float(np.sqrt(np.mean(err**2))),
                bias_mean_A=float(np.mean(err)), sd_gn_mean_A=float(np.mean(sd_gn)),
                cov_1sig=float(np.mean(np.abs(z) <= 1.0)),
                cov_2sig=float(np.mean(np.abs(z) <= 2.0)),
            ))
            if n_cnt == 1e6 and draw == 0:
                rep_plot = dict(
                    counts=counts, sig=sig_y, I_fit=scale_hat * I_hat, I_true=n_cnt * p_truth,
                    R_fit=r_fit, rmse=float(np.sqrt(np.mean(err**2))),
                )

        E_mat = np.array(errs_all)      # (N_DRAWS, 12)
        S_mat = np.array(sig_gn_all)
        Z_mat = np.array(z_all)
        # Per-parameter empirical std vs mean GN sigma
        emp_std_per_par = np.std(E_mat, axis=0, ddof=1)
        gn_sd_per_par = np.mean(S_mat, axis=0)
        bias_per_par = np.mean(E_mat, axis=0)
        srow = dict(
            counts=n_cnt,
            n_draws=N_DRAWS,
            mean_abs_bias_A=float(np.mean(np.abs(bias_per_par))),
            mean_emp_std_A=float(np.mean(emp_std_per_par)),
            mean_gn_sigma_A=float(np.mean(gn_sd_per_par)),
            std_ratio_emp_over_gn=float(np.mean(emp_std_per_par) / np.mean(gn_sd_per_par)),
            cov_1sig=float(np.mean(np.abs(Z_mat) <= 1.0)),
            cov_2sig=float(np.mean(np.abs(Z_mat) <= 2.0)),
            R_fit_med=float(np.median(r_finals)),
            emp_std_per_par=[float(v) for v in emp_std_per_par],
            gn_sd_per_par=[float(v) for v in gn_sd_per_par],
            z_flat=[float(v) for v in Z_mat.ravel()],
        )
        summary_rows.append(srow)
        print(
            f"[E-IC N={n_cnt:.0e}] |bias|={srow['mean_abs_bias_A']:.4f} A | "
            f"emp_std={srow['mean_emp_std_A']:.4f} A | GN_sd={srow['mean_gn_sigma_A']:.4f} A "
            f"(ratio={srow['std_ratio_emp_over_gn']:.2f}) | cov1s={srow['cov_1sig']:.1%}, cov2s={srow['cov_2sig']:.1%} | R={srow['R_fit_med']:.4f}",
            flush=True,
        )

    (OUT_DIR / "e_ic.json").write_text(json.dumps({
        "description": "E-IC: No-inverse-crime validation (fresh Fortran MsSpec displaced truth + truth phases vs JAXspec frozen start phases + complex h_l)",
        "n_atoms_truth14": 14,
        "n_atoms_truth26_trunc_check": len(pos_truth26),
        "n_atoms_fit": len(pos_c0),
        "n_obs": len(I_truth),
        "n_par": 12,
        "mismatch_R_frozen_phase_at_true": r_mismatch,
        "mismatch_R_26at_truncation_at_true": r_trunc26,
        "summary": summary_rows,
        "draws": all_records,
    }, indent=2) + "\n")
    with (OUT_DIR / "e_ic.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_records[0].keys()))
        w.writeheader()
        w.writerows(all_records)
    print(f"Saved {OUT_DIR / 'e_ic.json'} and .csv")
    plot_e_ic(summary_rows, rep_plot, r_mismatch)


def plot_e_ic(summary_rows: list[dict], rep_plot: dict, r_mismatch: float) -> None:
    apply_publication_style()
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.6), constrained_layout=True)

    # (a) Representative noisy MsSpec truth vs JAXspec fit (phi=0 and phi=45 cuts)
    ax = axes[0]
    n_th = len(TH_GRID)
    for idx_ph, (ph, col, off) in enumerate([(0.0, "#0072B2", 0.0), (45.0, "#D55E00", 1.2e4)]):
        s0, s1 = idx_ph * n_th, (idx_ph + 1) * n_th
        ax.errorbar(TH_GRID, rep_plot["counts"][s0:s1] + off, yerr=rep_plot["sig"][s0:s1], fmt="o", ms=2.8, color="#333333", alpha=0.75, elinewidth=0.7, label="MsSpec truth + Poisson" if idx_ph == 0 else None)
        ax.plot(TH_GRID, rep_plot["I_fit"][s0:s1] + off, color=col, lw=1.7, label=f"JAXspec fit (φ={ph:.0f}°)")
    ax.set_title("(a) Fresh MsSpec Truth vs Frozen-Phase Fit (10⁶ cts)", fontsize=10.0, fontweight="bold", pad=6)
    ax.set_xlabel("Polar angle θ (deg)")
    ax.set_ylabel("Counts (offset for φ=45°)")
    ax.set_xlim(0, 80)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.6, frameon=True, loc="upper right")
    ax.text(
        0.03, 0.96, f"R_fit = {rep_plot['R_fit']:.4f}\nRMSE = {rep_plot['rmse']:.4f} Å\nFrozen-T R₀ = {r_mismatch:.2e}",
        transform=ax.transAxes, va="top", ha="left", fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.26", facecolor="white", edgecolor="#cccccc", alpha=0.92),
    )

    # (b) Empirical std vs Gauss-Newton sigma_GN (all 12 params x 3 count levels)
    ax = axes[1]
    cols = ["#0072B2", "#009E73", "#D55E00"]
    all_v = []
    for sr, col in zip(summary_rows, cols):
        gx = np.array(sr["gn_sd_per_par"])
        ey = np.array(sr["emp_std_per_par"])
        all_v.extend(gx); all_v.extend(ey)
        ax.loglog(gx, ey, "o", color=col, ms=5.5, alpha=0.88, label=f"N = {sr['counts']:.0e} (ratio={sr['std_ratio_emp_over_gn']:.2f})")
    pos_v = [v for v in all_v if v > 0]
    lo, hi = min(pos_v) * 0.6, max(pos_v) * 1.6
    ax.loglog([lo, hi], [lo, hi], "k--", lw=1.1, label="y = x (exact CRB)")
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_title("(b) Empirical Std vs Gauss–Newton σ_GN", fontsize=10.2, fontweight="bold", pad=6)
    ax.set_xlabel("Predicted Gauss–Newton σ_GN (Å)")
    ax.set_ylabel("Empirical std across 8 draws (Å)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=7.4, frameon=True, loc="upper left")

    # (c) z-score distribution across all draws & parameters vs N(0, 1)
    ax = axes[2]
    z_all = np.concatenate([np.array(sr["z_flat"]) for sr in summary_rows])
    z_clip = np.clip(z_all, -5.0, 5.0)
    ax.hist(z_clip, bins=22, density=True, color="#0072B2", alpha=0.65, edgecolor="white", label=f"All fits (n={len(z_all)})")
    xg = np.linspace(-4.5, 4.5, 200)
    ax.plot(xg, np.exp(-0.5 * xg**2) / np.sqrt(2 * np.pi), "k-", lw=1.8, label="Standard N(0, 1)")
    c1 = float(np.mean(np.abs(z_all) <= 1.0))
    c2 = float(np.mean(np.abs(z_all) <= 2.0))
    ax.set_title("(c) Standardized Error z = (fit − true) / σ_GN", fontsize=10.2, fontweight="bold", pad=6)
    ax.set_xlabel("z-score (clipped to ±5)")
    ax.set_ylabel("Density")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.6, frameon=True, loc="upper right")
    ax.text(
        0.03, 0.96, f"1σ cov: {c1:.1%} (ideal 68.3%)\n2σ cov: {c2:.1%} (ideal 95.4%)",
        transform=ax.transAxes, va="top", ha="left", fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.26", facecolor="white", edgecolor="#cccccc", alpha=0.92),
    )

    fig.suptitle(
        "E-IC: No-Inverse-Crime Validation (Fresh MsSpec Truth Phases vs Frozen-Phase JAXspec Fit)",
        fontsize=12.2, fontweight="bold",
    )
    out = OUT_DIR / "e_ic_no_inverse_crime.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
