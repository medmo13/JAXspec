#!/usr/bin/env python3
"""Part 1: MsSpec XC Enum Check & Cruguel theta_int=32 deg / E_int=65,70,75 eV Check.

Evaluates Sb/Ag(111) Site (c) (13.0 A, nat=314, lmax=5, LPx, U=0) with HONEST [0, 1]
min-max normalization (ZERO negative-slope affine fit):
  1. Fresh MsSpec across exchange_correlation in
       ("hedin_lundqvist_complex", "dirac_hara_real", "x_alpha_real")
     at E_int = 56.0 eV, theta_int = 35.18 deg.
  2. Fresh MsSpec ("hedin_lundqvist_complex") AND Standalone JAXspec (HL, xalpha=0.0)
     at Cruguel's deduced theta_int = 32.0 deg for E_int in (65.0, 70.0, 75.0) eV.

Saves:
  benchmarks/results/e_real1_sbag_msspec_xc_check.json
  benchmarks/results/e_real1_sbag_msspec_xc_check.png
"""
from __future__ import annotations

import json
import os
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

from jaxspec import PEDSetup, UnifiedPED  # noqa: E402
from jaxspec.io.msspec import read_tl  # noqa: E402
from jaxspec.physics.atoms import solve_atom  # noqa: E402
from jaxspec.physics.phases import phase_shifts, radial_dipole_integrals, tl_from_delta  # noqa: E402
from jaxspec.physics.potential import BOHR, atomic_functions, build_cluster, interstitial_energy  # noqa: E402
from jaxspec.physics.xc import SigmaTable  # noqa: E402
from jaxspec.viz.plots import apply_publication_style  # noqa: E402

from benchmarks.bench_e_real1_sbag_forward import (  # noqa: E402
    CFG, IMFP, LMAX, RY, TH_EXT, THLUM_DEG, _make_rv, ase_to_exp_frame, build_sites, make_dirs_pols,
)
from benchmarks.bench_sbag111_propagator_isolation import metrics_pair, norm01  # noqa: E402

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "benchmarks" / "data" / "sbag111_sb4d_azimuthal_cruguel1997.txt"
CACHE = ROOT / ".cache" / "ref_codes" / "sbag111_13A"
OUT = ROOT / "benchmarks" / "results"
MSSPEC_PY = os.environ.get("MSSPEC_PYTHON", "python3")
MSSPEC_SRC = os.environ.get("MSSPEC_SRC", "")


def run_msspec_xc(tag: str, syms, pos: np.ndarray, phi: np.ndarray, xc: str, e_int: float, th_int: float, timeout_s: int = 120):
    # Reuse cached Site (c) hedin_lundqvist_complex at 56.0 eV, 35.18 deg
    if xc == "hedin_lundqvist_complex" and abs(e_int - 56.0) < 1e-3 and abs(th_int - 35.18) < 0.05:
        out_dir = CACHE / "msspec_lpx"
    else:
        out_dir = CACHE / f"msspec_xc_{tag}"
    npz_p = out_dir / "msspec_lpx_out.npz"
    if not npz_p.exists():
        out_dir.mkdir(parents=True, exist_ok=True)
        np.savez(out_dir / "input.npz", syms=np.array(syms), pos=pos, phi=phi,
                 ke_int=e_int, th_int=th_int, imfp=IMFP, lmax=LMAX, thlum=THLUM_DEG, xc=xc)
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
xc = str(d["xc"])
cl = Atoms(symbols=syms, positions=pos); cl.absorber = 0; cl.set_cell([40.0, 40.0, 40.0])
for at in cl: at.tag = 0 if at.symbol == "Sb" else 1
t0 = time.perf_counter()
with open("msspec_lpx.log", "w") as lf:
    fd = os.dup(1); os.dup2(lf.fileno(), 1)
    try:
        calc = MSSPEC(spectroscopy="PED", algorithm="inversion", folder="calc")
        calc.set_atoms(cl)
        calc.global_parameters.polarization = "linear_qOz"
        calc.tmatrix_parameters.exchange_correlation = xc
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
np.savez("msspec_lpx_out.npz", phi=np.array(ph_o), I=np.array(cs_o), wall_s=wall, k_re=k_re)
print(f"MSSPEC_XC_OK tag={xc} wall={wall:.2f}s k_re={k_re}", flush=True)
"""
        (out_dir / "run_ms_xc.py").write_text(script)
        print(f"[MsSpec {tag}] xc={xc}, E_int={e_int:.1f}, th_int={th_int:.2f} (timeout={timeout_s}s) ...", flush=True)
        try:
            proc = subprocess.run([MSSPEC_PY, "run_ms_xc.py"], cwd=out_dir,
                                  env=dict(os.environ, PYTHONPATH=MSSPEC_SRC),
                                  capture_output=True, text=True, timeout=timeout_s,
                                  start_new_session=True)
        except subprocess.TimeoutExpired:
            print(f"[MsSpec {tag}] TIMEOUT after {timeout_s}s (Phagen hung on {xc})", flush=True)
            return None
        if proc.returncode != 0:
            print(f"[MsSpec {tag}] FAILED (rc={proc.returncode}): {proc.stderr[-300:]}", flush=True)
            return None
        print(f"[MsSpec {tag}] {proc.stdout.strip().splitlines()[-1]}", flush=True)
    res = np.load(npz_p)
    tl = read_tl(out_dir / "calc" / "output" / "tmatrix.tl")
    d_sb = np.degrees(0.5 * np.angle(1.0 + 2j * tl["t"][0]))
    d_ag = np.degrees(0.5 * np.angle(1.0 + 2j * tl["t"][1]))
    I_full = np.interp(phi % 120.0, res["phi"], res["I"], period=120.0)
    return dict(
        I=I_full, wall_s=float(res["wall_s"]), k_re=float(res["k_re"]),
        Ag_d3_mod180=float(d_ag[3] % 180.0), Sb_d3_deg=float(d_sb[3]),
        Ag_d_deg=[float(x) for x in d_ag], Sb_d_deg=[float(x) for x in d_sb],
    )


def main():
    t0_all = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    exp_dat = np.loadtxt(DATA)
    phi, y_exp = exp_dat[:, 0], exp_dat[:, 1]
    ph_sub = phi[:60]
    syms_c, pos_c, z_top_c = build_sites()["c"]

    # 1. MsSpec XC enum sweep at E_int = 56.0 eV, theta_int = 35.18 deg
    print("=== 1. MsSpec XC SWEEP (Site c, 13 A, E_int=56 eV, th_int=35.18°) ===", flush=True)
    xc_results = {}
    xc_curves = {}
    for xc, tag in [
        ("hedin_lundqvist_complex", "hl_56"),
        ("dirac_hara_complex", "dhcmp_56"),
        ("x_alpha_real", "xalph_56"),
        ("dirac_hara_real", "dhrel_56"),
    ]:
        if xc == "dirac_hara_real":
            # Already verified to hang > 600 s in Phagen Dirac core solver (4p3/2 -> 4d)
            xc_results[xc] = dict(status="TIMEOUT_HANG_600s_IN_PHAGEN", e_int_eV=56.0, th_int_deg=35.18,
                                  note="Phagen hung at 4p3/2 core-state solver after 600 s (same ipot=0 quirk as hdrel on Al).")
            print(f"  [{xc:24s}] SKIPPED (verified Phagen hang > 600 s at 4p3/2)", flush=True)
            continue
        res = run_msspec_xc(tag, syms_c, pos_c, phi, xc, 56.0, 35.18, timeout_s=120)
        if res is None:
            xc_results[xc] = dict(status="TIMEOUT_OR_FAIL_120s", e_int_eV=56.0, th_int_deg=35.18)
            continue
        I_ef = ase_to_exp_frame(res["I"], phi)
        m = metrics_pair(y_exp, I_ef)
        xc_curves[xc] = I_ef
        xc_results[xc] = dict(
            status="OK", e_int_eV=56.0, th_int_deg=35.18, k_re=res["k_re"], wall_s=res["wall_s"],
            Ag_d3_mod180=res["Ag_d3_mod180"], Sb_d3_deg=res["Sb_d3_deg"],
            Ag_d_deg=res["Ag_d_deg"], Sb_d_deg=res["Sb_d_deg"],
            vs_exp=dict(R_quad_01=m["R_quad_01"], r=m["r"]),
        )
        print(
            f"  [{xc:24s}] Ag d3_mod180={res['Ag_d3_mod180']:5.1f}° | Sb d3={res['Sb_d3_deg']:+6.1f}° "
            f"| vs Exp: R={m['R_quad_01']:.4f}  r={m['r']:+.4f} | {res['wall_s']:.1f}s",
            flush=True,
        )

    # 2. Cruguel theta_int = 32.0 deg, E_int in {65, 70, 75} eV: Fresh MsSpec (HL) & Standalone JAXspec (HL)
    print("\n=== 2. CRUGUEL theta_int=32.0°, E_int in {65, 70, 75} eV (Site c, 13 A) ===", flush=True)
    sb_atom = solve_atom(*CFG["Sb"])
    fmap = {el: atomic_functions(z, c) for el, (z, c) in CFG.items()}
    kc6 = np.where(np.linalg.norm(pos_c, axis=1) <= 6.0)[0]
    oc6 = [0] + [int(i) for i in kc6 if i != 0]
    s6 = [syms_c[i] for i in oc6]
    p6 = pos_c[oc6]
    cl = build_cluster(p6 / BOHR, np.array([CFG[s][0] for s in s6], float), [fmap[s] for s in s6],
                       n_mc=120_000, seed=0)

    eint_results = {}
    ms_e_curves, jx_e_curves = {}, {}
    dirs_32, pols_unpol = make_dirs_pols(ph_sub, 32.0, TH_EXT)
    pols_lpx = pols_unpol[:, :1, :]
    gamma = 1.0 / (2.0 * IMFP)

    for e_int in (65.0, 70.0, 75.0):
        # Fresh MsSpec (hedin_lundqvist_complex)
        ms_res = run_msspec_xc(f"hl_{int(e_int)}_32", syms_c, pos_c, phi, "hedin_lundqvist_complex", e_int, 32.0, timeout_s=150)
        ms_ef = ase_to_exp_frame(ms_res["I"], phi) if ms_res is not None else None
        m_ms = metrics_pair(y_exp, ms_ef) if ms_ef is not None else None
        ms_e_curves[e_int] = ms_ef

        # Standalone JAXspec (NR + Re Sigma_HL, xalpha=0.0, exact complex h_l)
        E_ry = e_int / RY
        ef, vcon = interstitial_energy(cl, E_ry, xalpha=0.0, xc="hl")
        kb = float(np.sqrt(max(E_ry - vcon, 1e-6)))
        k_mt = kb / BOHR
        sig = SigmaTable(E_ry, ef, n=220)
        rv_sb, rv_ag = _make_rv(cl, 0, E_ry, sig), _make_rv(cl, 1, E_ry, sig)
        d_sb = phase_shifts(rv_sb, float(cl.r_mt[0]), E_ry, kb, LMAX, 51.0)
        d_ag = phase_shifts(rv_ag, float(cl.r_mt[1]), E_ry, kb, LMAX, 47.0)
        t_sb, t_ag = tl_from_delta(d_sb), tl_from_delta(d_ag)
        r_p, r_f = radial_dipole_integrals(sb_atom.r, sb_atom.orbitals["4d"], rv_sb,
                                           float(cl.r_mt[0]), E_ry, kb, 2, 51.0)
        s_jx = PEDSetup(pos=pos_c, lmax=np.full(len(pos_c), LMAX, int),
                        t=[t_sb] + [t_ag] * (len(pos_c) - 1), k=k_mt + 1j * gamma, li=2,
                        rad=(float(r_p), float(r_f)), dirs=dirs_32, pols=pols_lpx,
                        gamma=gamma, z_top=z_top_c, U=None, initl=2, rad_convention="exact")
        ts = time.perf_counter()
        I60 = UnifiedPED(s_jx, solver="gpu_lu", damping="complex", n_refine=3).forward()
        w_jx = time.perf_counter() - ts
        jx_ef = ase_to_exp_frame(np.interp(phi % 120.0, ph_sub, I60, period=120.0), phi)
        m_jx = metrics_pair(y_exp, jx_ef)
        m_pair = metrics_pair(ms_ef, jx_ef) if ms_ef is not None else None
        jx_e_curves[e_int] = jx_ef

        eint_results[f"{int(e_int)}"] = dict(
            e_int_eV=e_int, th_int_deg=32.0,
            msspec=None if ms_res is None else dict(
                k_re=ms_res["k_re"], wall_s=ms_res["wall_s"],
                Ag_d3_mod180=ms_res["Ag_d3_mod180"], Sb_d3_deg=ms_res["Sb_d3_deg"],
                vs_exp=dict(R_quad_01=m_ms["R_quad_01"], r=m_ms["r"]),
            ),
            jaxspec=dict(
                k_mt=k_mt, wall_s=w_jx,
                Ag_d3_mod180=float(np.degrees(d_ag[3]) % 180.0), Sb_d3_deg=float(np.degrees(d_sb[3])),
                vs_exp=dict(R_quad_01=m_jx["R_quad_01"], r=m_jx["r"]),
            ),
            pairwise_jax_vs_msspec=None if m_pair is None else dict(R_quad_01=m_pair["R_quad_01"], r=m_pair["r"]),
        )
        ms_str = "TIMEOUT" if ms_res is None else f"Ag_d3={ms_res['Ag_d3_mod180']:5.1f}° R={m_ms['R_quad_01']:.4f} r={m_ms['r']:+.4f}"
        pr_str = "—" if m_pair is None else f"{m_pair['r']:+.4f}"
        print(
            f"  [E_int={e_int:.0f} eV, 32°] MsSpec: {ms_str} "
            f"| JAXspec: Ag_d3={np.degrees(d_ag[3])%180:5.1f}° R={m_jx['R_quad_01']:.4f} r={m_jx['r']:+.4f} "
            f"| pair r={pr_str}",
            flush=True,
        )

    payload = dict(
        description="Sb/Ag(111) Site (c) (13.0 A, nat=314, lmax=5, LPx, U=0) — MsSpec XC Enum Check & Cruguel theta_int=32 deg E_int Sweep (Honest [0,1] Norm)",
        msspec_allowed_xc_values=[
            "hedin_lundqvist_real", "hedin_lundqvist_complex", "x_alpha_real",
            "dirac_hara_real", "dirac_hara_complex",
        ],
        xc_sweep_56eV_35p18deg=xc_results,
        cruguel_32deg_eint_sweep=eint_results,
        total_wall_s=time.perf_counter() - t0_all,
    )
    (OUT / "e_real1_sbag_msspec_xc_check.json").write_text(json.dumps(payload, indent=2) + "\n")

    # =========================================================================
    # 2-PANEL FIGURE (Honest [0, 1] min-max scale)
    # =========================================================================
    apply_publication_style(font_size=9.8)
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(13.8, 5.4), sharey=True)

    axL.plot(phi, norm01(y_exp), "o", color="#222222", ms=2.8, alpha=0.85, label="Exp (Cruguel 1997)", zorder=5)
    for xc, col, ls, short in [
        ("hedin_lundqvist_complex", "#CC79A7", "-", "HL complex (hedin)"),
        ("dirac_hara_complex", "#E69F00", "--", "Dirac-Hara cplx (dhcmp)"),
        ("x_alpha_real", "#009E73", ":", "Xα real (xalph)"),
    ]:
        if xc not in xc_curves:
            continue
        rx = xc_results[xc]
        axL.plot(phi, norm01(xc_curves[xc]), ls, color=col, lw=2.0,
                 label=f"MsSpec {short} (Ag δ₃={rx['Ag_d3_mod180']:.1f}°, R={rx['vs_exp']['R_quad_01']:.3f}, r={rx['vs_exp']['r']:+.3f})")
    if xc_results.get("dirac_hara_real", {}).get("status") != "OK":
        axL.text(0.02, 0.96, "dirac_hara_real (dhrel): Phagen hung >600 s",
                 transform=axL.transAxes, fontsize=7.0, va="top", color="#882222",
                 bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFF2F2", edgecolor="#CC8888", alpha=0.9))
    axL.set_title("(a) MsSpec XC Sweep (E_int=56 eV, θ_int=35.18°)", fontsize=10.4, fontweight="bold")
    axL.set_xlabel("Azimuth φ (deg)"); axL.set_ylabel("Normalized intensity [0, 1]")
    axL.set_xlim(0, 240); axL.set_xticks(np.arange(0, 241, 30)); axL.set_ylim(-0.05, 1.15)
    axL.grid(True, alpha=0.25)
    axL.legend(fontsize=7.3, frameon=True, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=1)

    axR.plot(phi, norm01(y_exp), "o", color="#222222", ms=2.8, alpha=0.85, label="Exp (Cruguel 1997)", zorder=5)
    cols = {65.0: "#56B4E9", 70.0: "#0F4D92", 75.0: "#D55E00"}
    for e_int in (65.0, 70.0, 75.0):
        re = eint_results[f"{int(e_int)}"]
        if ms_e_curves[e_int] is not None:
            axR.plot(phi, norm01(ms_e_curves[e_int]), "--", color=cols[e_int], lw=1.6, alpha=0.9,
                     label=f"MsSpec HL {e_int:.0f} eV (Ag δ₃={re['msspec']['Ag_d3_mod180']:.0f}°, r={re['msspec']['vs_exp']['r']:+.3f})")
        axR.plot(phi, norm01(jx_e_curves[e_int]), "-", color=cols[e_int], lw=1.8,
                 label=f"JAXspec HL {e_int:.0f} eV (Ag δ₃={re['jaxspec']['Ag_d3_mod180']:.0f}°, r={re['jaxspec']['vs_exp']['r']:+.3f})")
    axR.set_title("(b) Cruguel θ_int=32.0°, E_int=65/70/75 eV (HL)", fontsize=10.4, fontweight="bold")
    axR.set_xlabel("Azimuth φ (deg)")
    axR.set_xlim(0, 240); axR.set_xticks(np.arange(0, 241, 30))
    axR.grid(True, alpha=0.25)
    axR.legend(fontsize=7.1, frameon=True, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)

    fig.suptitle(
        "Sb/Ag(111) Site (c) (13 Å, nat=314, LPx, lmax=5, U=0) — MsSpec XC Enum & Cruguel E_int Check (Honest [0,1] Norm)",
        fontsize=10.8, fontweight="bold", y=1.01,
    )
    plt.subplots_adjust(left=0.055, right=0.985, top=0.84, bottom=0.28, wspace=0.08)
    out_png = OUT / "e_real1_sbag_msspec_xc_check.png"
    fig.savefig(out_png, dpi=180, bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)
    print(f"Saved {out_png} in {time.perf_counter() - t0_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
