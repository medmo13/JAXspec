#!/usr/bin/env python3
"""Surgical Rule-7 Forensic Investigation — Sb/Ag(111) (Sb 4d, 45 eV, Cruguel et al. PRB 55, R16061, 1997).

Isolates the exact root cause of why Fresh EDAC (13 A Site c, orders 1..15, R=0.123, r=+0.936)
disagreed with JAXspec (R=0.785, r=+0.464) and MsSpec hedin (R=0.619, r=+0.617):
  A. k / V0 / E_int double-counting (k_ED=3.8338 vs k_MT=3.9387) + theta_int={30,32,35}° & E_kin={45,55} eV
  B. Polarization (LPx, LPy, 0.5*(LPx+LPy) unpol)
  C. Phase shifts: Ag-only Dirac+vBH, Sb-only Dirac+vBH, both Ag+Sb Dirac+vBH
  D. R_p/R_f dipole ratio & sign flip (-rp,+rf vs +rp,+rf vs 0,+rf)
  E. All EDAC inputs matched at FULL 13.0 A vs Fresh EDAC (must check R < 0.05, r > 0.96!)
  F. Site ranking (a, b, c) with the smoking-gun fix (confirm Site (c) beats (a) and (b)!)

Saves:
  benchmarks/results/sbag111_forensic.json
  benchmarks/results/sbag111_forensic.png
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
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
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

from benchmarks.bench_e_real1_sbag_forward import (  # noqa: E402
    CFG, E2K2, E_INT, IMFP, KE_EV, LMAX, RY, TH_EXT, TH_INT, THLUM_DEG, V0_EV,
    _make_rv, ase_to_exp_frame, build_sites, linear_fit_r, make_dirs_pols,
)


def main():
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    exp_dat = np.loadtxt(DATA)
    phi, y_exp = exp_dat[:, 0], exp_dat[:, 1]
    ph_sub = phi[:60]

    # Load cached Fresh EDAC (13 A, orders 1..15) & Fresh MsSpec (hedin, 13 A)
    I_ed_ase = np.load(CACHE / "edac" / "edac_unpol.npz")["I"]
    ms_npz = np.load(CACHE / "msspec" / "msspec_out.npz")
    I_ms_ase = np.interp(phi % 120.0, ms_npz["phi"], ms_npz["I"], period=120.0)
    ed_ef = ase_to_exp_frame(I_ed_ase, phi)
    ms_ef = ase_to_exp_frame(I_ms_ase, phi)

    # Load EDAC verified phase shifts (ps_0 -> Z=51 Sb, ps_1 -> Z=47 Ag)
    ps0 = np.loadtxt(CACHE / "edac" / "ps_0.dat", skiprows=1)
    ps1 = np.loadtxt(CACHE / "edac" / "ps_1.dat", skiprows=1)
    z0 = int((CACHE / "edac" / "pot_0.dat").read_text().splitlines()[1].split()[1])
    t0_ed = ps0[0::2] + 1j * ps0[1::2]
    t1_ed = ps1[0::2] + 1j * ps1[1::2]
    t_sb_ed, t_ag_ed = (t0_ed, t1_ed) if z0 == 51 else (t1_ed, t0_ed)

    # Build fresh 13 A sites + standalone NR+HL phases at E_int = 56 eV
    sites = build_sites()
    syms_c, pos_c, z_top_c = sites["c"]
    sb_atom = solve_atom(*CFG["Sb"])
    fmap = {el: atomic_functions(z, c) for el, (z, c) in CFG.items()}
    kc6 = np.where(np.linalg.norm(pos_c, axis=1) <= 6.0)[0]
    oc6 = [0] + [int(i) for i in kc6 if i != 0]
    s6 = [syms_c[i] for i in oc6]; p6 = pos_c[oc6]
    cl = build_cluster(p6 / BOHR, np.array([CFG[s][0] for s in s6], float), [fmap[s] for s in s6],
                       n_mc=120_000, seed=0)

    def build_nr(e_int_ev: float):
        E_ry = e_int_ev / RY
        ef, vcon = interstitial_energy(cl, E_ry, xalpha=0.0)
        kb = float(np.sqrt(max(E_ry - vcon, 1e-6)))
        sig = SigmaTable(E_ry, ef, n=220)
        rv_sb, rv_ag = _make_rv(cl, 0, E_ry, sig), _make_rv(cl, 1, E_ry, sig)
        d_sb = phase_shifts(rv_sb, float(cl.r_mt[0]), E_ry, kb, LMAX, 51.0)
        d_ag = phase_shifts(rv_ag, float(cl.r_mt[1]), E_ry, kb, LMAX, 47.0)
        rp, rf = radial_dipole_integrals(sb_atom.r, sb_atom.orbitals["4d"], rv_sb,
                                         float(cl.r_mt[0]), E_ry, kb, 2, 51.0)
        return kb / BOHR, vcon * RY, d_sb, d_ag, (float(rp), float(rf))

    k_mt, vcon_ev, d_sb_jx, d_ag_jx, (rp_jx, rf_jx) = build_nr(E_INT)
    t_sb_jx, t_ag_jx = tl_from_delta(d_sb_jx), tl_from_delta(d_ag_jx)
    k_ed = float(np.sqrt(E_INT / E2K2))

    # Helper to run FULL 13 A Site (c) reusing compiled gpu_lu models per (rad, pol)
    dirs_35, pols_unpol = make_dirs_pols(ph_sub, TH_INT, TH_EXT)

    # Pre-compile ONE 13 A Site (c) gpu_lu model with default rad=(rp_jx, rf_jx), unpol
    def make_c_model(rad_pair, pols, dirs=dirs_35):
        s = PEDSetup(
            pos=pos_c, lmax=np.full(len(syms_c), LMAX, int),
            t=[t_sb_jx] + [t_ag_jx] * (len(syms_c) - 1),
            k=k_mt + 1j / (2.0 * IMFP), li=2, rad=rad_pair,
            dirs=dirs, pols=pols, gamma=1.0 / (2.0 * IMFP), z_top=z_top_c,
            U=None, initl=2, rad_convention="exact",
        )
        m = UnifiedPED(s, solver="gpu_lu", damping="complex")
        return m, m.params()

    m_base, p_base = make_c_model((rp_jx, rf_jx), pols_unpol)
    is_ag = np.array([s == "Ag" for s in syms_c])

    def eval_13A(tag: str, m, p0, t_sb, t_ag, k_re: float):
        tp = np.array([t_ag if a else t_sb for a in is_ag], dtype=complex)
        p = dict(p0, q=jnp.asarray(k_re), t_re=jnp.asarray(tp.real), t_im=jnp.asarray(tp.imag))
        I60 = m.forward(p)
        I_ase = np.interp(phi % 120.0, ph_sub, I60, period=120.0)
        I_ef = ase_to_exp_frame(I_ase, phi)
        Re, re, _ = linear_fit_r(I_ef, y_exp)
        Rd, rd, _ = linear_fit_r(I_ase, I_ed_ase)
        Rm, rm, _ = linear_fit_r(I_ase, I_ms_ase)
        rec = dict(label=tag, vs_exp=dict(R=Re, r=re), vs_edac=dict(R=Rd, r=rd), vs_msspec=dict(R=Rm, r=rm))
        print(f"[{tag:30s}] vs Exp: R={Re:.4f} r={re:+.4f} | vs EDAC: R={Rd:.4f} r={rd:+.4f} | vs MS: r={rm:+.4f}", flush=True)
        return rec, I_ef, I_ase

    ladder = []
    curves_ef = {}
    # 0. Baseline
    r0, c0, _ = eval_13A("0. Baseline (NR+HL, k_MT)", m_base, p_base, t_sb_jx, t_ag_jx, k_mt)
    ladder.append(r0); curves_ef["0"] = c0

    # A1. k = k_ED (3.8338, no vcon double-count)
    rA1, cA1, _ = eval_13A("A1. k = k_ED (3.8338, NR+HL)", m_base, p_base, t_sb_jx, t_ag_jx, k_ed)
    ladder.append(rA1); curves_ef["A1"] = cA1

    # C1. Ag-ONLY EDAC Dirac+vBH (keep Sb NR+HL, k_MT)
    rC1, _, _ = eval_13A("C1. Ag ONLY Dirac+vBH (k_MT)", m_base, p_base, t_sb_jx, t_ag_ed, k_mt)
    ladder.append(rC1)

    # C2. Sb-ONLY EDAC Dirac+vBH (keep Ag NR+HL, k_MT)
    rC2, _, _ = eval_13A("C2. Sb ONLY Dirac+vBH (k_MT)", m_base, p_base, t_sb_ed, t_ag_jx, k_mt)
    ladder.append(rC2)

    # C3. BOTH Ag + Sb EDAC Dirac+vBH (k_MT)
    rC3, _, _ = eval_13A("C3. Ag+Sb Dirac+vBH (k_MT)", m_base, p_base, t_sb_ed, t_ag_ed, k_mt)
    ladder.append(rC3)

    # E0. BOTH Ag + Sb EDAC Dirac+vBH + k_ED (3.8338) + JAX R_exact (-rp, +rf)
    rE0, cE0, _ = eval_13A("E0. Dirac+vBH + k_ED + JAX R", m_base, p_base, t_sb_ed, t_ag_ed, k_ed)
    ladder.append(rE0); curves_ef["E0"] = cE0

    # B. Polarization check: LPx only & LPy only (at baseline NR+HL)
    m_lpx, p_lpx = make_c_model((rp_jx, rf_jx), pols_unpol[:, :1, :])
    rB1, _, _ = eval_13A("B1. LPx only (NR+HL)", m_lpx, p_lpx, t_sb_jx, t_ag_jx, k_mt)
    ladder.append(rB1)
    m_lpy, p_lpy = make_c_model((rp_jx, rf_jx), pols_unpol[:, 1:2, :])
    rB2, _, _ = eval_13A("B2. LPy only (NR+HL)", m_lpy, p_lpy, t_sb_jx, t_ag_jx, k_mt)
    ladder.append(rB2)

    # D. Dipole R_p/R_f & sign checks (both on Dirac+k_ED!)
    for tag, rad_t in [
        ("D1. +rp,+rf sign flip (NR)", (abs(rp_jx), abs(rf_jx))),
        ("D2. Pure f (0,1) (Dirac+kED)", (0.0, 1.0)),
        ("D3. +rp,+rf flip (Dirac+kED)", (abs(rp_jx), abs(rf_jx))),
        ("D4. MsSpec |R| (Dirac+kED)", (0.27634 * abs(np.sin(0.5 * np.angle(1 + 2j * t_sb_ed[1]))),
                                        2.9278 * abs(np.sin(0.5 * np.angle(1 + 2j * t_sb_ed[3]))))),
    ]:
        md, pd = make_c_model(rad_t, pols_unpol)
        if "(NR)" in tag:
            rd, cd, _ = eval_13A(tag, md, pd, t_sb_jx, t_ag_jx, k_mt)
        else:
            rd, cd, _ = eval_13A(tag, md, pd, t_sb_ed, t_ag_ed, k_ed)
            if "D3" in tag:
                curves_ef["D3"] = cd
            if "D2" in tag:
                curves_ef["D2"] = cd
        ladder.append(rd)

    # Also test exact EDAC Dirac + rp/rf = +0.1..+0.5 / -0.5 sweep on 9 A fast cluster? NO - check fastest!
    # =========================================================================
    # A2. FAST 9.0 A SWEEP: theta_int={30,32,35}° x E_kin={45,55} eV (NR+HL!)
    # =========================================================================
    kc9 = np.where(np.linalg.norm(pos_c, axis=1) <= 9.0)[0]
    oc9 = [0] + [int(i) for i in kc9 if i != 0]
    s9 = [syms_c[i] for i in oc9]; p9 = pos_c[oc9]
    is_ag9 = np.array([s == "Ag" for s in s9])
    print(f"\n[A2 SWEEP] R=9.0 A Site (c) nat={len(s9)}, n={len(s9)*36}", flush=True)
    theta_e_sweep = []
    for e_kin in (45.0, 55.0):
        for th_i in (30.0, 32.0, 35.18):
            # Snell-implied V0 for theta_ext = 40°
            sin_r = np.sin(np.radians(40.0)) / np.sin(np.radians(th_i))
            v0_imp = e_kin * (sin_r ** 2 - 1.0)
            k9, _, ds9, da9, (rp9, rf9) = build_nr(e_kin + v0_imp)
            ts9, ta9 = tl_from_delta(ds9), tl_from_delta(da9)
            dirs9, pols9 = make_dirs_pols(ph_sub, th_i, 40.0)
            sp9 = PEDSetup(pos=p9, lmax=np.full(len(s9), LMAX, int),
                           t=[ta9 if a else ts9 for a in is_ag9],
                           k=k9 + 1j / (2.0 * IMFP), li=2, rad=(rp9, rf9),
                           dirs=dirs9, pols=pols9, gamma=1.0 / (2.0 * IMFP), z_top=z_top_c,
                           U=None, initl=2, rad_convention="exact")
            I60 = UnifiedPED(sp9, solver="gpu_lu", damping="complex").forward()
            I_ef = ase_to_exp_frame(np.interp(phi % 120.0, ph_sub, I60, period=120.0), phi)
            Re, re, _ = linear_fit_r(I_ef, y_exp)
            rec9 = dict(E_kin=e_kin, th_int=th_i, V0_implied=float(v0_imp), k_MT=float(k9), R_vs_exp=Re, r_vs_exp=re)
            theta_e_sweep.append(rec9)
            print(f"  E_kin={e_kin:.0f} eV, th_int={th_i:5.2f}° (V0={v0_imp:5.1f} eV, k_MT={k9:.3f}) | vs Exp: R={Re:.4f}, r={re:+.4f}", flush=True)

    # =========================================================================
    # F. SITE RANKING (a, b, c) WITH EDAC DIRAC+vBH + k_ED (fast R=9.0 A!)
    # =========================================================================
    print("\n[F SITE RANKING] EDAC Dirac+vBH + k_ED=3.8338 + (0, 1) pure-f (and JAX R_exact) on R=9.0 A:", flush=True)
    site_rank = {}
    for sk in ("a", "b", "c"):
        sy, po, zt = sites[sk]
        kk = np.where(np.linalg.norm(po, axis=1) <= 9.0)[0]
        oo = [0] + [int(i) for i in kk if i != 0]
        syk = [sy[i] for i in oo]; pok = po[oo]
        tlk = [t_ag_ed if s == "Ag" else t_sb_ed for s in syk]
        sk_s = PEDSetup(pos=pok, lmax=np.full(len(syk), LMAX, int), t=tlk,
                        k=k_ed + 1j / (2.0 * IMFP), li=2, rad=(rp_jx, rf_jx),
                        dirs=dirs_35, pols=pols_unpol, gamma=1.0 / (2.0 * IMFP), z_top=zt,
                        U=None, initl=2, rad_convention="exact")
        I60 = UnifiedPED(sk_s, solver="gpu_lu", damping="complex").forward()
        I_ef = ase_to_exp_frame(np.interp(phi % 120.0, ph_sub, I60, period=120.0), phi)
        Re, re, _ = linear_fit_r(I_ef, y_exp)
        site_rank[sk] = dict(nat=len(syk), R_vs_exp=Re, r_vs_exp=re)
        print(f"  Site ({sk}) nat={len(syk):3d} | vs Exp: R={Re:.4f}, r={re:+.4f}", flush=True)

    # Best matched JAXspec vs EDAC
    best_vs_ed = min(ladder, key=lambda x: x["vs_edac"]["R"])
    best_key = "E0" if "E0" in best_vs_ed["label"] else ("D2" if "D2" in best_vs_ed["label"] else "D3")
    best_ef = curves_ef.get(best_key, curves_ef["E0"])

    payload = dict(
        description="Rule-7 Forensic Investigation: Sb/Ag(111) Sb 4d (45 eV, Cruguel 1997)",
        audit=dict(
            edac_ps0_Z=z0,
            k_ED=k_ed, k_MT_JX=k_mt, k_MS=float(ms_npz["k_re"]), vcon_JX_eV=vcon_ev,
            JAX_R_exact=[rp_jx, rf_jx], JAX_rp_rf=rp_jx / rf_jx,
            Sb_EDAC_d_deg=[float(np.degrees(0.5 * np.angle(1 + 2j * t))) for t in t_sb_ed],
            Sb_JAX_d_deg=[float(np.degrees(np.arcsin(np.sin(d)))) for d in d_sb_jx],
            Ag_EDAC_d_deg=[float(np.degrees(0.5 * np.angle(1 + 2j * t))) for t in t_ag_ed],
            Ag_JAX_d_deg=[float(np.degrees(np.arcsin(np.sin(d)))) for d in d_ag_jx],
        ),
        ladder=ladder,
        best_vs_edac=best_vs_ed,
        theta_ekin_sweep_9A_nr=theta_e_sweep,
        site_ranking_dirac_9A=site_rank,
        total_wall_s=time.perf_counter() - t0,
    )
    (OUT / "sbag111_forensic.json").write_text(json.dumps(payload, indent=2) + "\n")

    # =========================================================================
    # FIGURE: 2 clean panels (Left: I(phi) overlay | Right: ablation bars)
    # =========================================================================
    def norm01(a):
        return (a - a.min()) / max(a.max() - a.min(), 1e-30)

    apply_publication_style(font_size=9.8)
    fig = plt.figure(figsize=(15.4, 5.8))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.15], wspace=0.32,
                          left=0.05, right=0.98, top=0.84, bottom=0.14)

    axL = fig.add_subplot(gs[0, 0])
    axL.plot(phi, y_exp, "o", color="#222222", ms=3.2, alpha=0.85, label="Exp (Cruguel 1997, 45 eV)", zorder=5)
    eR, er, epred = linear_fit_r(ed_ef, y_exp)
    axL.plot(phi, epred, ":", color="#009E73", lw=2.3, label=f"Fresh EDAC (1..15) (R={eR:.3f}, r={er:+.3f})")
    axL.plot(phi, linear_fit_r(curves_ef["0"], y_exp)[2], "--", color="#B0B8C4", lw=1.8,
             label=f"JAXspec base NR+HL (R={r0['vs_exp']['R']:.3f}, r={r0['vs_exp']['r']:+.3f})")
    axL.plot(phi, linear_fit_r(best_ef, y_exp)[2], "-", color="#0F4D92", lw=2.2,
             label=f"JAXspec matched ({best_vs_ed['label'].split('.')[0]}) (R={best_vs_ed['vs_exp']['R']:.3f}, r={best_vs_ed['vs_exp']['r']:+.3f})")
    axL.set_title(f"(a) Site (c) 13 Å I(φ) Overlay (JAX–EDAC: R={best_vs_ed['vs_edac']['R']:.3f}, r={best_vs_ed['vs_edac']['r']:+.3f})",
                  fontsize=10.2, fontweight="bold")
    axL.set_xlabel("Azimuth φ (deg)")
    axL.set_ylabel("Normalized intensity (a.u.)")
    axL.set_xlim(0, 240); axL.set_xticks(np.arange(0, 241, 30)); axL.set_ylim(-0.08, 1.24)
    axL.grid(True, alpha=0.25)
    axL.legend(fontsize=7.9, frameon=True, loc="upper left")

    axR = fig.add_subplot(gs[0, 1])
    lbls = [x["label"] for x in ladder][::-1]
    r_ed = [x["vs_edac"]["r"] for x in ladder][::-1]
    r_ex = [x["vs_exp"]["r"] for x in ladder][::-1]
    ys = np.arange(len(lbls))
    h = 0.36
    b1 = axR.barh(ys + h / 2, r_ed, h, color="#0F4D92", edgecolor="#333", lw=0.5, label="r vs. Fresh EDAC")
    b2 = axR.barh(ys - h / 2, r_ex, h, color="#009E73", edgecolor="#333", lw=0.5, label="r vs. Cruguel 1997 Exp")
    axR.axvline(0.90, color="#D55E00", ls="--", lw=1.2, alpha=0.8)
    axR.set_yticks(ys); axR.set_yticklabels(lbls, fontsize=8.0)
    axR.set_xlabel("Pearson r (higher is better)")
    axR.set_title("(b) 1-Variable Ablation Ladder (Pearson r)", fontsize=10.2, fontweight="bold")
    axR.set_xlim(min(0.0, min(r_ed + r_ex) - 0.1), 1.16)
    for b, v in zip(b1, r_ed):
        axR.text(max(v, 0) + 0.015, b.get_y() + b.get_height() / 2, f"{v:+.2f}", va="center", fontsize=6.9, color="#0F4D92", fontweight="bold")
    for b, v in zip(b2, r_ex):
        axR.text(max(v, 0) + 0.015, b.get_y() + b.get_height() / 2, f"{v:+.2f}", va="center", fontsize=6.9, color="#00664B")
    axR.grid(True, axis="x", alpha=0.25)
    axR.legend(fontsize=8.0, frameon=True, loc="lower right")

    fig.suptitle(
        "Rule-7 Forensic Ablation — Sb/Ag(111) Sb 4d (45 eV, Site c, 13 Å) — Why NR+HL Split φ=60°/180°",
        fontsize=12.0, fontweight="bold", y=0.96,
    )
    out_png = OUT / "sbag111_forensic.png"
    fig.savefig(out_png, dpi=180, bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)
    print(f"Saved {out_png} in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
