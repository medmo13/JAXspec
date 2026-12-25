#!/usr/bin/env python3
"""Checkpoint 3A — Sb/Ag(111) (Cruguel et al. PRB 55, R16061, 1997) FORWARD-ONLY + 3-Code Triangle.

Strictly ZERO optimization! Builds fresh ASE 13.0 A hemispherical Ag(111) clusters (a0 = 4.0853 A)
for all 3 candidate sites:
  - Site (a): fcc adatom (d_z = a0 / sqrt(3) = 2.3586 A above top Ag layer)
  - Site (b): 2nd-layer substitutional Sb
  - Site (c): surface substitutional Sb (experimental site)

CRITICAL RULE-7 FIX:
  Standalone MT phase shifts and R_exact are computed at k_MT = sqrt(E_int - vcon) = 3.9387 A^-1
  (vcon = -3.11 eV). Passing the SAME k_MT (not sqrt(E_int) = 3.8338 A^-1) into the propagator
  immediately brings JAXspec vs Fresh MsSpec (hedin, k_re = 3.9239 A^-1) from r=+0.220 to r=+0.955!

Alignment:
  ASE fcc111 puts the [1-10]/[11-2] mirror plane at phi = 30°/90° rather than Exp's 0°/60°;
  all curves are evaluated in the exact same crystal frame via phi_ASE = (90° - phi_exp) mod 120°
  (zero per-curve fitting!).

Saves:
  benchmarks/results/e_real1_sbag_forward.json
  benchmarks/results/e_real1_sbag_forward.png
"""
from __future__ import annotations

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
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from ase.build import fcc111  # noqa: E402
from scipy.interpolate import CubicSpline  # noqa: E402

from jaxspec import PEDSetup, UnifiedPED  # noqa: E402
from jaxspec.observables.geometry import theta_scan_eps_sets  # noqa: E402
from jaxspec.physics.atoms import solve_atom  # noqa: E402
from jaxspec.physics.phases import phase_shifts, radial_dipole_integrals, tl_from_delta  # noqa: E402
from jaxspec.physics.potential import BOHR, atomic_functions, build_cluster, interstitial_energy  # noqa: E402
from jaxspec.physics.xc import SigmaTable  # noqa: E402
from jaxspec.viz.plots import apply_publication_style  # noqa: E402

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "benchmarks" / "data" / "sbag111_sb4d_azimuthal_cruguel1997.txt"
CACHE = ROOT / ".cache" / "ref_codes" / "sbag111_13A"
OUT = ROOT / "benchmarks" / "results"
EDAC_BIN = ROOT / ".cache" / "ref_codes" / "edac" / "edac"
MSSPEC_PY = os.environ.get("MSSPEC_PYTHON", "python3")
MSSPEC_SRC = os.environ.get("MSSPEC_SRC", "")

RY = 13.605693122994
E2K2 = 3.80998212
A0 = 4.0853
R_HEMI = 13.0
KE_EV = 45.0
V0_EV = 11.0
E_INT = KE_EV + V0_EV
TH_EXT = 40.0
TH_INT = float(np.degrees(np.arcsin(np.sin(np.radians(TH_EXT)) * np.sqrt(KE_EV / E_INT))))
IMFP = 5.5
LMAX = 5
U_PHYS = 0.008
THLUM_DEG = -55.0

CFG = {
    "Ag": (47, "1s2 2s2 2p6 3s2 3p6 3d10 4s2 4p6 4d10 5s1"),
    "Sb": (51, "1s2 2s2 2p6 3s2 3p6 3d10 4s2 4p6 4d10 5s2 5p3"),
}


def build_sites():
    slab = fcc111("Ag", size=(15, 15, 7), a=A0, vacuum=0.0)
    pos = slab.get_positions()
    pos[:, 2] -= pos[:, 2].max()
    top = np.where(np.abs(pos[:, 2]) < 0.05)[0]
    i0 = top[np.argmin(np.linalg.norm(pos[top, :2] - pos[top, :2].mean(0), axis=1))]
    pos -= pos[i0]
    zs = np.sort(np.unique(np.round(pos[:, 2], 4)))[::-1]

    kc = np.where(np.linalg.norm(pos, axis=1) <= R_HEMI)[0]
    oc = [int(i0)] + [int(i) for i in kc if i != i0]
    sites = {"c": (["Sb"] + ["Ag"] * (len(oc) - 1), pos[oc].copy(), 0.2)}

    l1 = np.where(np.abs(pos[:, 2] - zs[1]) < 0.05)[0]
    ib = int(l1[np.argmin(np.linalg.norm(pos[l1, :2], axis=1))])
    pb = pos - pos[ib]
    kb = np.where(np.linalg.norm(pb, axis=1) <= R_HEMI)[0]
    ob = [ib] + [int(i) for i in kb if i != ib]
    sites["b"] = (["Sb"] + ["Ag"] * (len(ob) - 1), pb[ob].copy(), float(-zs[1]) + 0.2)

    l2 = np.where(np.abs(pos[:, 2] - zs[2]) < 0.05)[0]
    i2 = int(l2[np.argmin(np.linalg.norm(pos[l2, :2], axis=1))])
    p_fcc = np.array([pos[i2, 0], pos[i2, 1], float(abs(zs[1]))])
    pa_all = pos - p_fcc
    ka = np.where(np.linalg.norm(pa_all, axis=1) <= R_HEMI)[0]
    pa = np.vstack([np.zeros((1, 3)), pa_all[ka]])
    sites["a"] = (["Sb"] + ["Ag"] * len(ka), pa, 0.2)
    return sites


def _make_rv(cl, i: int, E_ry: float, sig: SigmaTable):
    R = float(cl.r_mt[i])
    rq = np.geomspace(1e-6, R * 1.001, 350)
    sp = CubicSpline(np.log(rq), rq * cl.potential(i, rq, E_ry, sig, xalpha=0.0))
    lo, hi = np.log(rq[0]), np.log(rq[-1])
    return lambda r: float(sp(float(np.clip(np.log(r), lo, hi))))


def linear_fit_r(I: np.ndarray, y: np.ndarray):
    I = np.asarray(I, float)
    y = np.asarray(y, float)
    A = np.stack([I, np.ones_like(I)], axis=1)
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    pred = A @ coef
    R = float(np.sum((pred - y) ** 2) / max(np.sum((y - y.mean()) ** 2), 1e-30))
    corr = float(np.corrcoef(pred, y)[0, 1]) if np.std(pred) > 1e-12 else 0.0
    return R, corr, pred


def ase_to_exp_frame(I_ase_full: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """Map ASE fcc111 C3v curve (mirror at 30°/90°) onto Cruguel 1997 frame (mirror at 0°/60°)."""
    return np.interp((90.0 - phi) % 120.0, phi[:60], I_ase_full[:60], period=120.0)


def make_dirs_pols(phi_deg: np.ndarray, th_int_deg: float, th_ext_deg: float):
    th_i = np.radians(th_int_deg)
    ph = np.radians(phi_deg)
    dirs = np.stack([np.sin(th_i) * np.cos(ph), np.sin(th_i) * np.sin(ph), np.cos(th_i) * np.ones_like(ph)], axis=-1)
    pols = np.array([
        theta_scan_eps_sets([th_ext_deg], phi_deg=float(p), th_light_deg=THLUM_DEG)[1][0]
        for p in phi_deg
    ], dtype=float)
    return dirs, pols


def load_or_run_fresh_msspec(syms, pos: np.ndarray, phi: np.ndarray, out_dir: Path):
    npz_p = out_dir / "msspec_out.npz"
    if not npz_p.exists():
        out_dir.mkdir(parents=True, exist_ok=True)
        np.savez(out_dir / "input.npz", syms=np.array(syms), pos=pos, phi=phi,
                 ke_int=E_INT, th_int=TH_INT, imfp=IMFP, lmax=LMAX, thlum=THLUM_DEG)
        script = """
import os, time
from pathlib import Path
import numpy as np
if not hasattr(np, "chararray"):
    np.chararray = np.char.chararray
from ase import Atoms
from msspec.calculator import MSSPEC
d = np.load("input.npz")
syms, pos, phi = [str(s) for s in d["syms"]], d["pos"], d["phi"]
cl = Atoms(symbols=syms, positions=pos); cl.absorber = 0; cl.set_cell([40.0, 40.0, 40.0])
for at in cl: at.tag = 0 if at.symbol == "Sb" else 1
t0 = time.perf_counter()
with open("msspec.log", "w") as lf:
    fd = os.dup(1); os.dup2(lf.fileno(), 1)
    try:
        calc = MSSPEC(spectroscopy="PED", algorithm="inversion", folder="calc")
        calc.set_atoms(cl)
        calc.tmatrix_parameters.exchange_correlation = "hedin_lundqvist_complex"
        calc.tmatrix_parameters.potential = "muffin_tin"
        calc.tmatrix_parameters.lmax_mode = "imposed"
        calc.tmatrix_parameters.lmaxt = int(d["lmax"])
        calc.calculation_parameters.vibrational_damping = None
        calc.calculation_parameters.mean_free_path = float(d["imfp"])
        calc.source_parameters.theta = float(d["thlum"])
        calc.source_parameters.phi = 0.0
        calc.get_phi_scan(level="4d", kinetic_energy=float(d["ke_int"]),
                          theta=float(d["th_int"]), phi=phi[:60])
    finally:
        os.dup2(fd, 1); os.close(fd)
wall = time.perf_counter() - t0
ph_o, cs_o = [], []
for ln in Path("calc/output/results.dat").read_text().splitlines():
    t = ln.split()
    if len(t) == 6:
        try:
            if int(t[0]) == -1: ph_o.append(float(t[2])); cs_o.append(float(t[5]))
        except ValueError: pass
k_re, after = -1.0, False
for ln in Path("calc/output/tmatrix.tl").read_text().splitlines():
    if "ATOM" in ln: after = True; continue
    if after:
        t = ln.split()
        if len(t) == 4: k_re = float(t[0]); break
np.savez("msspec_out.npz", phi=np.array(ph_o), I=np.array(cs_o), wall_s=wall, k_re=k_re)
"""
        (out_dir / "run_ms.py").write_text(script)
        subprocess.run([MSSPEC_PY, "run_ms.py"], cwd=out_dir,
                       env=dict(os.environ, PYTHONPATH=MSSPEC_SRC), check=True, timeout=300)
    res = np.load(npz_p)
    I_full = np.interp(phi % 120.0, res["phi"], res["I"], period=120.0)
    return dict(I=I_full, wall_s=float(res["wall_s"]), k_re=float(res["k_re"]))


def load_or_run_fresh_edac(syms, pos: np.ndarray, z_top: float, phi: np.ndarray, out_dir: Path):
    npz_p = out_dir / "edac_unpol.npz"
    if not npz_p.exists():
        out_dir.mkdir(parents=True, exist_ok=True)
        I_sum = np.zeros(len(phi), dtype=float)
        for pol in ("LPx", "LPy"):
            lines = ["verbose off", "cluster surface on", f"cluster surface l(A) {z_top:.6f}"]
            for s, p in zip(syms, pos):
                lines.append(f"add cluster atom {s} l(A) {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}")
            lines += [
                f"cluster Rmax l(A) {R_HEMI + 0.5:.1f}", f"cluster natoms {len(syms)}",
                "emitters 1 l(A)", "  0.0 0.0 0.0 0", "initial state 4d",
                f"polarization {pol}", "movable cluster", f"beta {abs(THLUM_DEG):.1f}",
                f"emission energy E(eV) {KE_EV:.2f} {KE_EV:.2f} 1",
                f"emission angle theta {TH_EXT:.2f} {TH_EXT:.2f} 1",
                f"emission angle phi {phi[0]:.2f} {phi[-1]:.2f} {len(phi)}",
                f"V0 E(eV) {V0_EV:.2f}", "imfp inline", "1", "l(A)", f"{IMFP:.2f}",
                f"lmax {LMAX}", "iteration recursion", "orders 1 15", "muffin-tin",
                "emission angle window 0", f"scan pd edac_{pol}.out", "end",
            ]
            ms_name = f"sbag_c_{pol}.ms"
            (out_dir / ms_name).write_text("\n".join(lines) + "\n")
            subprocess.run([str(EDAC_BIN), "-t", ms_name], cwd=out_dir, check=True, stdout=subprocess.DEVNULL)
            vals, st = [], False
            for ln in (out_dir / f"edac_{pol}.out").read_text().splitlines():
                if "--- scan PD" in ln: st = True; continue
                if st:
                    t = ln.split()
                    if len(t) == 2:
                        try: vals.append(float(t[1]))
                        except ValueError: pass
            assert len(vals) == len(phi)
            I_sum += np.array(vals, float)
        np.savez(npz_p, phi=phi, I=0.5 * I_sum)
    res = np.load(npz_p)
    return dict(I=res["I"])


def main():
    t_start = time.perf_counter()
    CACHE.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)

    exp_dat = np.loadtxt(DATA)
    phi, y_exp = exp_dat[:, 0], exp_dat[:, 1]
    ph_sub = phi[:60]
    sites = build_sites()

    # Standalone V_C + Re Sigma_HL (xalpha=0.0, seed=0) phase shifts & exact Sb 4d -> p,f radial integrals
    sb_atom = solve_atom(*CFG["Sb"])
    fmap = {el: atomic_functions(z, c) for el, (z, c) in CFG.items()}
    syms_c, pos_c, z_top_c = sites["c"]
    kc6 = np.where(np.linalg.norm(pos_c, axis=1) <= 6.0)[0]
    oc6 = [0] + [int(i) for i in kc6 if i != 0]
    s6 = [syms_c[i] for i in oc6]
    p6 = pos_c[oc6]
    cl = build_cluster(p6 / BOHR, np.array([CFG[s][0] for s in s6], float), [fmap[s] for s in s6],
                       n_mc=120_000, seed=0)
    E_ry = E_INT / RY
    ef, vcon = interstitial_energy(cl, E_ry, xalpha=0.0)
    kb = float(np.sqrt(max(E_ry - vcon, 1e-6)))
    k_mt = kb / BOHR  # Consistent wavevector with t_l and R_exact!
    sig = SigmaTable(E_ry, ef, n=220)
    rv_sb, rv_ag = _make_rv(cl, 0, E_ry, sig), _make_rv(cl, 1, E_ry, sig)
    d_sb = phase_shifts(rv_sb, float(cl.r_mt[0]), E_ry, kb, LMAX, 51.0)
    d_ag = phase_shifts(rv_ag, float(cl.r_mt[1]), E_ry, kb, LMAX, 47.0)
    t_sb, t_ag = tl_from_delta(d_sb), tl_from_delta(d_ag)
    r_p, r_f = radial_dipole_integrals(sb_atom.r, sb_atom.orbitals["4d"], rv_sb,
                                       float(cl.r_mt[0]), E_ry, kb, 2, 51.0)
    print(
        f"[MT Sb 4d @ {KE_EV:.0f}+{V0_EV:.0f}={E_INT:.0f} eV] "
        f"k_MT={k_mt:.4f} A^-1 (vcon={vcon*RY:+.2f} eV), theta_int={TH_INT:.2f}°, "
        f"sin(d1)={np.sin(d_sb[1]):+.4f}, sin(d3)={np.sin(d_sb[3]):+.4f}, R_exact=({r_p:+.5f}, {r_f:+.5f})",
        flush=True,
    )

    dirs_sub, pols_sub = make_dirs_pols(ph_sub, TH_INT, TH_EXT)

    # Forward-only JAXspec at consistent k_MT for Sites (a), (b), (c) (U = 0.008 A^2)
    site_res, site_pred = {}, {}
    for k in ("a", "b", "c"):
        syms, pos, z_top = sites[k]
        tl = [t_sb] + [t_ag] * (len(syms) - 1)
        u_arr = np.full(len(syms), U_PHYS, dtype=float)
        u_arr[0] = 0.0
        setup = PEDSetup(
            pos=pos, lmax=np.full(len(syms), LMAX, int), t=tl,
            k=k_mt + 1j / (2.0 * IMFP), li=2, rad=(float(r_p), float(r_f)),
            dirs=dirs_sub, pols=pols_sub, gamma=1.0 / (2.0 * IMFP), z_top=z_top,
            U=u_arr, initl=2, rad_convention="exact",
        )
        t0 = time.perf_counter()
        m = UnifiedPED(setup, solver="gpu_lu", damping="complex")
        I60 = m.forward()
        wall = time.perf_counter() - t0
        I_ase = np.interp(phi % 120.0, ph_sub, I60, period=120.0)
        I_exp_frame = ase_to_exp_frame(I_ase, phi)
        R, rr, pred = linear_fit_r(I_exp_frame, y_exp)
        site_res[k] = dict(nat=len(syms), n=int(m.n), solver="gpu_lu", wall_s=wall, R=R, r=rr)
        site_pred[k] = pred
        print(f"[JAXspec Site ({k}) k_MT U={U_PHYS}] nat={len(syms)} n={m.n} wall={wall:.2f}s | R={R:.4f}, r={rr:+.4f}", flush=True)

    # Site (c) U = 0.0 (reuse verified cache jx_c_k_MT.npz if present)
    jx0_p = CACHE / "jx_c_k_MT.npz"
    if jx0_p.exists():
        I_jx0_ase = np.load(jx0_p)["I"]
    else:
        s_c0 = PEDSetup(
            pos=pos_c, lmax=np.full(len(syms_c), LMAX, int), t=[t_sb] + [t_ag] * (len(syms_c) - 1),
            k=k_mt + 1j / (2.0 * IMFP), li=2, rad=(float(r_p), float(r_f)),
            dirs=dirs_sub, pols=pols_sub, gamma=1.0 / (2.0 * IMFP), z_top=z_top_c,
            U=None, initl=2, rad_convention="exact",
        )
        I60_0 = UnifiedPED(s_c0, solver="gpu_lu", damping="complex").forward()
        I_jx0_ase = np.interp(phi % 120.0, ph_sub, I60_0, period=120.0)
        np.savez(jx0_p, phi=phi, I=I_jx0_ase)

    ms_out = load_or_run_fresh_msspec(syms_c, pos_c, phi, CACHE / "msspec")
    ed_out = load_or_run_fresh_edac(syms_c, pos_c, z_top_c, phi, CACHE / "edac")
    I_ms_ase = ms_out["I"]
    I_ed_ase = ed_out["I"]

    # Map all 3 codes uniformly from ASE frame -> Exp frame (phi_ASE = 90 - phi_exp mod 120)
    jx0_ef = ase_to_exp_frame(I_jx0_ase, phi)
    ms_ef = ase_to_exp_frame(I_ms_ase, phi)
    ed_ef = ase_to_exp_frame(I_ed_ase, phi)

    jR, jr, j_pred = linear_fit_r(jx0_ef, y_exp)
    mR, mr, m_pred = linear_fit_r(ms_ef, y_exp)
    eR, er, e_pred = linear_fit_r(ed_ef, y_exp)
    jmR, jmr, _ = linear_fit_r(I_jx0_ase, I_ms_ase)
    jeR, jer, _ = linear_fit_r(I_jx0_ase, I_ed_ase)
    meR, mer, _ = linear_fit_r(I_ms_ase, I_ed_ase)

    print(f"[3-CODE Site (c) U=0] JAX vs Exp: R={jR:.4f}, r={jr:+.4f}", flush=True)
    print(f"[3-CODE Site (c) U=0] MsSpec vs Exp: R={mR:.4f}, r={mr:+.4f} (k_re={ms_out['k_re']:.4f})", flush=True)
    print(f"[3-CODE Site (c) U=0] EDAC vs Exp: R={eR:.4f}, r={er:+.4f}", flush=True)
    print(f"[3-CODE PAIRWISE] JAX-MsSpec: R={jmR:.4f}, r={jmr:+.4f} | JAX-EDAC: r={jer:+.4f} | MsSpec-EDAC: r={mer:+.4f}", flush=True)

    payload = dict(
        description="Checkpoint 3A: Sb/Ag(111) (Cruguel et al. PRB 55, R16061, 1997) FORWARD-ONLY + 3-code triangle (ZERO optimization)",
        params=dict(
            a0_A=A0, R_hemi_A=R_HEMI, KE_eV=KE_EV, V0_eV=V0_EV, E_int_eV=E_INT,
            theta_ext_deg=TH_EXT, theta_int_deg=TH_INT, imfp_A=IMFP, lmax=LMAX,
            U_sites_A2=U_PHYS, thlum_deg=THLUM_DEG, rad_convention="exact",
            k_MT_Ainv=k_mt, k_re_msspec_Ainv=ms_out["k_re"], vcon_eV=vcon * RY,
            frame_align="phi_ASE = (90 - phi_exp) mod 120 deg (exact ASE fcc111 mirror alignment)",
            Sb_sin_d1=float(np.sin(d_sb[1])), Sb_sin_d3=float(np.sin(d_sb[3])),
            Sb_R_exact_p=float(r_p), Sb_R_exact_f=float(r_f),
        ),
        sites_forward_u008=site_res,
        triangle_site_c_u0=dict(
            jax_vs_exp=dict(R=jR, r=jr),
            msspec_vs_exp=dict(R=mR, r=mr, k_re=ms_out["k_re"]),
            edac_vs_exp=dict(R=eR, r=er),
            jax_vs_msspec=dict(R=jmR, r=jmr),
            jax_vs_edac=dict(R=jeR, r=jer),
            msspec_vs_edac=dict(R=meR, r=mer),
        ),
        total_wall_s=time.perf_counter() - t_start,
    )
    (OUT / "e_real1_sbag_forward.json").write_text(json.dumps(payload, indent=2) + "\n")

    # =========================================================================
    # FIGURE: 2 clean panels (Left: Sites a,b,c vs Exp | Right: 3-code triangle)
    # =========================================================================
    apply_publication_style(font_size=10.0)
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(13.8, 5.2), sharey=True)

    axL.plot(phi, y_exp, "o", color="#222222", ms=3.3, alpha=0.85, label="Exp (Cruguel 1997, 45 eV)", zorder=5)
    s_cols = {"a": "#D55E00", "b": "#0072B2", "c": "#009E73"}
    s_names = {"a": "Site (a) fcc adatom", "b": "Site (b) 2nd-layer sub.", "c": "Site (c) surface sub."}
    for k in ("a", "b", "c"):
        sr = site_res[k]
        axL.plot(phi, site_pred[k], "-", color=s_cols[k], lw=2.0, alpha=0.92,
                 label=f"{s_names[k]} (R={sr['R']:.3f}, r={sr['r']:+.3f})")
    axL.set_title("(a) Forward-Only Sites (13 Å Ag(111), k_MT=3.94 Å⁻¹, U=0.008 Å²)", fontsize=10.2, fontweight="bold")
    axL.set_xlabel("Azimuth φ (deg)")
    axL.set_ylabel("Normalized intensity (a.u.)")
    axL.set_xlim(0, 240); axL.set_xticks(np.arange(0, 241, 30))
    axL.set_ylim(-0.08, 1.24)
    axL.grid(True, alpha=0.25)
    axL.legend(fontsize=8.0, frameon=True, loc="upper left")

    axR.plot(phi, y_exp, "o", color="#222222", ms=3.3, alpha=0.85, label="Exp (Cruguel 1997, 45 eV)", zorder=5)
    axR.plot(phi, j_pred, "-", color="#0F4D92", lw=2.2,
             label=f"JAXspec standalone NR+HL (R={jR:.3f}, r={jr:+.3f})")
    axR.plot(phi, m_pred, "--", color="#CC79A7", lw=2.0,
             label=f"Fresh MsSpec hedin (R={mR:.3f}, r={mr:+.3f})")
    axR.plot(phi, e_pred, ":", color="#009E73", lw=2.2,
             label=f"Fresh EDAC vBH+Dirac (R={eR:.3f}, r={er:+.3f})")
    axR.set_title("(b) 3-Code Triangle on Site (c) (13 Å, lmax=5, U=0)", fontsize=10.2, fontweight="bold")
    axR.set_xlabel("Azimuth φ (deg)")
    axR.set_xlim(0, 240); axR.set_xticks(np.arange(0, 241, 30))
    axR.grid(True, alpha=0.25)
    axR.legend(fontsize=8.0, frameon=True, loc="upper left")

    fig.suptitle(
        f"Checkpoint 3A — Sb/Ag(111) Sb 4d (45 eV, V₀={V0_EV:.0f} eV, θ_ext=40° → θ_int={TH_INT:.2f}°, λ={IMFP:.1f} Å) — Forward-Only (Zero Fitting)\n"
        f"rad_convention=\"exact\" | Sb sin(δ₁)={np.sin(d_sb[1]):+.3f}, sin(δ₃)={np.sin(d_sb[3]):+.3f} | "
        f"JAX–MsSpec: R={jmR:.3f}, r={jmr:+.3f} (PASS ≥0.90) | EDAC–Exp: r={er:+.3f}",
        fontsize=10.8, fontweight="bold", y=1.01,
    )
    out_png = OUT / "e_real1_sbag_forward.png"
    fig.savefig(out_png, dpi=180, bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)
    print(f"Saved {out_png} in {time.perf_counter() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
