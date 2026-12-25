#!/usr/bin/env python3
"""Exact Conv_EYE Fig. 6a Sb/Ag(111) 3-Code Forward-Only Check (ZERO fitting, honest [0,1] norm).

Reproduces Conv_EYE/benchmarks/exp_sbag111_benchmark.py Fig. 6a:
  - hv = 80 eV, KE = 47.0 eV, V0 = 20.0 eV, theta_ext = 40.0 deg -> theta_int = 32.56 deg
  - theta_light = +45.0 deg (grazing light = 85 deg, pol ~ (0.087, 0, -0.996) ~ z-polarized!)
  - polarization = linear_qOz / LPx, lmax = 7 (MsSpec auto), IMFP = 4.739 A (Seah-Dench)
  - Cluster: 13.0 A hemispherical Ag(111) (a0 = 4.0853 A), +x aligned over nearest 2nd-layer Ag
  - Note: MsSpec's spec.dat passed E0 = 47.00 eV (k_re = 3.6185 A^-1) with VINT = 20.00 eV
    for Snell refraction (40 -> 32.57 deg), and vibrational_damping = None (rigid).

Compares on honest [0, 1] min-max scale (phi in [-120, 120] deg, 81 pts, C3v folded):
  1. Fresh MsSpec (Conv_EYE Fig. 6a exact: rigid & averaged_tl 300K/225K)
  2. Standalone JAXspec (xc="hl" and xc="vbh", rad_convention="exact", lmax=5/6/7)
  3. Fresh EDAC (LPx, beta=-45.0 -> e_th=85 deg AND beta=+45.0 check, KE=47, V0=20, lmax=7, orders 1 25, IMFP=4.739)
  4. Forward-only Sites (a), (b), (c) ranking under standalone JAXspec (Conv_EYE recipe)

Saves:
  benchmarks/results/e_real1_sbag_conv_eye_recipe.json
  benchmarks/results/e_real1_sbag_conv_eye_recipe.png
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
from scipy.interpolate import CubicSpline  # noqa: E402

from jaxspec import PEDSetup, UnifiedPED  # noqa: E402
from jaxspec.io.msspec import read_clu, read_rad, read_tl  # noqa: E402
from jaxspec.observables.geometry import polarizations, theta_scan_eps_sets  # noqa: E402
from jaxspec.physics.atoms import solve_atom  # noqa: E402
from jaxspec.physics.phases import phase_shifts, radial_dipole_integrals, tl_from_delta  # noqa: E402
from jaxspec.physics.potential import BOHR, atomic_functions, build_cluster, interstitial_energy  # noqa: E402
from jaxspec.physics.xc import SigmaTable  # noqa: E402
from jaxspec.viz.plots import apply_publication_style  # noqa: E402

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parents[1]
CE_EXP = Path(os.environ.get("JAXSPEC_SBAG_CSV", str(Path(__file__).resolve().parent / "data/sbag111_sb4d_azimuthal_cruguel1997.txt")))
JX_EXP = ROOT / "benchmarks" / "data" / "sbag111_sb4d_azimuthal_cruguel1997.txt"
CACHE = ROOT / ".cache" / "ref_codes" / "sbag111_conv_eye"
OUT = ROOT / "benchmarks" / "results"
EDAC_BIN = ROOT / ".cache" / "ref_codes" / "edac" / "edac"

RY = 13.605693122994
KE_EV = 47.0
V0_EV = 20.0
TH_EXT = 40.0
TH_INT = float(np.degrees(np.arcsin(np.sin(np.radians(TH_EXT)) * np.sqrt(KE_EV / (KE_EV + V0_EV)))))
THLUM_DEG = 45.0
IMFP = 4.739  # Exact Seah-Dench printed by MsSpec calc_none
CFG = {
    "Ag": (47, "1s2 2s2 2p6 3s2 3p6 3d10 4s2 4p6 4d10 5s1"),
    "Sb": (51, "1s2 2s2 2p6 3s2 3p6 3d10 4s2 4p6 4d10 5s2 5p3"),
}


def norm01(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, float)
    return (a - a.min()) / max(a.max() - a.min(), 1e-30)


def fold_c3v(cs_half: np.ndarray) -> np.ndarray:
    """Fold 41-point [0, 120] deg curve onto 81-point [-120, 120] deg (exact Conv_EYE rule)."""
    cs_half = np.asarray(cs_half, float)
    assert len(cs_half) == 41
    left = 0.5 * (cs_half + cs_half[::-1])
    out = np.empty(81, float)
    out[:41] = left
    out[40:] = left
    return out


def metrics01(ref_raw: np.ndarray, sim_raw: np.ndarray) -> dict:
    s, e = norm01(sim_raw), norm01(ref_raw)
    rq = float(np.sum((s - e) ** 2) / max(np.sum(s**2 + e**2), 1e-30))
    rr = float(np.corrcoef(s, e)[0, 1]) if np.std(s) > 1e-12 and np.std(e) > 1e-12 else 0.0
    return dict(R_quad_01=rq, r=rr)


def load_site_emitter0(sk: str):
    d = np.load(CACHE / f"site_{sk}.npz")
    syms = [str(s) for s in d["syms"]]
    pos = np.asarray(d["pos"], float)
    ai = int(d["ai"])
    z_top = float(d["z_top"])
    if ai != 0:
        order = [ai] + [i for i in range(len(syms)) if i != ai]
        syms = [syms[i] for i in order]
        pos = pos[order]
    return syms, pos, z_top


def make_dirs_pols(phi_deg: np.ndarray, th_int_deg: float, th_ext_deg: float, th_light_deg: float):
    th_i = np.radians(th_int_deg)
    ph = np.radians(phi_deg)
    dirs = np.stack([np.sin(th_i) * np.cos(ph), np.sin(th_i) * np.sin(ph), np.cos(th_i) * np.ones_like(ph)], -1)
    pols = np.array([
        theta_scan_eps_sets([th_ext_deg], phi_deg=float(p), th_light_deg=th_light_deg)[1][0]
        for p in phi_deg
    ], float)[:, :1, :]
    return dirs, pols


def build_jax_phases(syms_c, pos_c, e_ev: float, lmax: int, xc: str = "hl"):
    sb_atom = solve_atom(*CFG["Sb"])
    fmap = {el: atomic_functions(z, c) for el, (z, c) in CFG.items()}
    kc6 = np.where(np.linalg.norm(pos_c, axis=1) <= 6.0)[0]
    oc6 = [0] + [int(i) for i in kc6 if i != 0]
    s6 = [syms_c[i] for i in oc6]
    p6 = pos_c[oc6]
    cl = build_cluster(p6 / BOHR, np.array([CFG[s][0] for s in s6], float), [fmap[s] for s in s6],
                       n_mc=120_000, seed=0)
    E_ry = e_ev / RY
    ef, vcon = interstitial_energy(cl, E_ry, xalpha=0.0, xc=xc)
    if xc == "hl":
        sig = SigmaTable(E_ry, ef, n=220)
        kb = float(np.sqrt(max(E_ry - vcon, 1e-6)))
        def mk(i):
            R = float(cl.r_mt[i])
            rq = np.geomspace(1e-6, R * 1.001, 350)
            sp = CubicSpline(np.log(rq), rq * cl.potential(i, rq, E_ry, sig, xalpha=0.0, xc="hl"))
            lo, hi = np.log(rq[0]), np.log(rq[-1])
            return lambda r: float(sp(float(np.clip(np.log(r), lo, hi))))
    else:
        kb = float(np.sqrt(E_ry))
        # Shift by Ag-bulk sphere boundary (mirroring EDAC MUFPOT Vmt0)
        v_end = float(cl.potential(1, np.array([float(cl.r_mt[1])]), E_ry, sigma=None, xalpha=0.0, xc="vbh")[0])
        def mk(i):
            R = float(cl.r_mt[i])
            rq = np.geomspace(1e-6, R * 1.001, 350)
            v = cl.potential(i, rq, E_ry, sigma=None, xalpha=0.0, xc="vbh") - v_end
            sp = CubicSpline(np.log(rq), rq * v)
            lo, hi = np.log(rq[0]), np.log(rq[-1])
            return lambda r: float(sp(float(np.clip(np.log(r), lo, hi))))
    rv_sb, rv_ag = mk(0), mk(1)
    d_sb = phase_shifts(rv_sb, float(cl.r_mt[0]), E_ry, kb, lmax, 51.0)
    d_ag = phase_shifts(rv_ag, float(cl.r_mt[1]), E_ry, kb, lmax, 47.0)
    r_p, r_f = radial_dipole_integrals(sb_atom.r, sb_atom.orbitals["4d"], rv_sb,
                                       float(cl.r_mt[0]), E_ry, kb, 2, 51.0)
    return tl_from_delta(d_sb), tl_from_delta(d_ag), (float(r_p), float(r_f)), kb / BOHR, d_sb, d_ag


def run_edac_ce(syms, pos, z_top: float, phi_half: np.ndarray, beta_deg: float, v0_ev: float, temp_K: float = 0.0):
    out_dir = CACHE / "edac"
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"b{beta_deg:+.0f}_v{v0_ev:.0f}_T{temp_K:.0f}".replace("+", "p").replace("-", "m")
    out_p = out_dir / f"edac_ce_{tag}.out"
    ms_p = out_dir / f"edac_ce_{tag}.ms"
    wall = None
    if not out_p.exists():
        lines = ["verbose off", "cluster surface on", f"cluster surface l(A) {z_top + 0.2:.6f}"]
        for s, p in zip(syms, pos):
            lines.append(f"add cluster atom {s} l(A) {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}")
        lines += [
            "cluster Rmax l(A) 13.5", f"cluster natoms {len(syms)}",
            "emitters 1 l(A)", "  0.0 0.0 0.0 0", "initial state 4d",
            "polarization LPx", "movable cluster", f"beta {beta_deg:.1f}",
            f"emission energy E(eV) {KE_EV:.2f} {KE_EV:.2f} 1",
            f"emission angle theta {TH_EXT:.2f} {TH_EXT:.2f} 1",
            f"emission angle phi {phi_half[0]:.2f} {phi_half[-1]:.2f} {len(phi_half)}",
            f"V0 E(eV) {v0_ev:.2f}", "imfp inline", "1", "l(A)", f"{IMFP:.3f}",
            "lmax 7", "iteration recursion", "orders 1 25", "muffin-tin",
        ]
        if temp_K > 0:
            lines += [f"temperature {temp_K:.1f} 225.0"]
        lines += ["emission angle window 0", f"scan pd {out_p.name}", "end"]
        ms_p.write_text("\n".join(lines) + "\n")
        t0 = time.perf_counter()
        subprocess.run([str(EDAC_BIN), "-t", ms_p.name], cwd=out_dir, check=True, stdout=subprocess.DEVNULL, timeout=300)
        wall = time.perf_counter() - t0
    vals = [
        float(ln.split()[1])
        for ln in out_p.read_text().splitlines()
        if len(ln.split()) == 2 and ln.split()[0] != "phi"
    ]
    assert len(vals) == len(phi_half), f"EDAC {tag}: got {len(vals)} != {len(phi_half)}"
    return np.array(vals, float), wall


def main():
    t0_all = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    ce = np.genfromtxt(CE_EXP, delimiter=",", names=True)
    phi_full, i80_exp = ce["phi_deg"], ce["I_80eV"]
    phi_half = np.linspace(0.0, 120.0, 41)

    # Compare the two digitized Exp CSVs
    jx = np.loadtxt(JX_EXP)
    m_h = (phi_full >= 0) & (phi_full <= 120)
    jx_on_ce = np.interp(phi_full[m_h] % 120.0, jx[:60, 0], norm01(jx[:60, 1]), period=120.0)
    csv_r0 = float(np.corrcoef(norm01(i80_exp[m_h]), jx_on_ce)[0, 1])
    print(f"[CSV check] Conv_EYE vs JAXspec digitized Exp (dphi=0 deg): r={csv_r0:+.5f}", flush=True)

    # 1. Fresh MsSpec (already cached from run_ms_ce.py)
    ms_none = np.load(CACHE / "msspec" / "ms_none.npz")
    ms_avg = np.load(CACHE / "msspec" / "ms_averaged_tl.npz")
    ms_none_f = fold_c3v(ms_none["cs"])
    ms_avg_f = fold_c3v(ms_avg["cs"])
    m_ms_none = metrics01(i80_exp, ms_none_f)
    m_ms_avg = metrics01(i80_exp, ms_avg_f)
    print(f"[MsSpec rigid       ] nlmax={int(ms_none['nlmax'])} mfp={float(ms_none['mfp'])} k=({float(ms_none['k_re'])},{float(ms_none['k_im'])}) | R_quad_01={m_ms_none['R_quad_01']:.4f}  r={m_ms_none['r']:+.4f}", flush=True)
    print(f"[MsSpec averaged_tl ] T=300K/225K | R_quad_01={m_ms_avg['R_quad_01']:.4f}  r={m_ms_avg['r']:+.4f}", flush=True)

    # 2. Standalone JAXspec (Conv_EYE Fig. 6a parameters: E_t = 47 eV matching MsSpec, theta_int = 32.57°,
    #    theta_light = +45.0°, linear_qOz/LPx, IMFP = 4.739 A, rigid U=None, rad_convention='exact')
    syms_c, pos_c, z_top_c = load_site_emitter0("c")
    gamma = 1.0 / (2.0 * IMFP)
    dirs_h, pols_h = make_dirs_pols(phi_half, TH_INT, TH_EXT, THLUM_DEG)

    # First run lmax=6 (n=15,386) on gpu_lu OR fallback to lmax=5 (n=11,304) if OOM; also test lmax=7 gmres_gpu probe
    jax_site_c = {}
    jax_c_curves = {}
    for xc in ("hl", "vbh"):
        for lmax_use in (6, 5):
            tsb, tag, rad_t, k_mt, d_sb, d_ag = build_jax_phases(syms_c, pos_c, KE_EV, lmax_use, xc=xc)
            s = PEDSetup(pos=pos_c, lmax=np.full(len(pos_c), lmax_use, int),
                         t=[tsb] + [tag] * (len(pos_c) - 1), k=k_mt + 1j * gamma, li=2,
                         rad=rad_t, dirs=dirs_h, pols=pols_h, gamma=gamma, z_top=z_top_c + 0.2,
                         U=None, initl=2, rad_convention="exact")
            try:
                t0 = time.perf_counter()
                I41 = UnifiedPED(s, solver="gpu_lu", damping="complex", n_refine=3).forward()
                wall = time.perf_counter() - t0
                I81 = fold_c3v(I41)
                m_e = metrics01(i80_exp, I81)
                m_ms = metrics01(ms_none_f, I81)
                key = f"{xc}_lmax{lmax_use}"
                jax_c_curves[key] = I81
                jax_site_c[key] = dict(
                    xc=xc, lmax=lmax_use, n=int(len(pos_c) * (lmax_use + 1) ** 2),
                    solver="gpu_lu", k_mt=float(k_mt), wall_s=wall,
                    Ag_d3_mod180=float(np.degrees(d_ag[3]) % 180.0), Sb_d3_deg=float(np.degrees(d_sb[3])),
                    vs_exp=m_e, vs_msspec=m_ms,
                )
                print(
                    f"[JAXspec {xc:3s} lmax={lmax_use} c] n={jax_site_c[key]['n']:5d} Ag_d3={jax_site_c[key]['Ag_d3_mod180']:5.1f}° "
                    f"Sb_d3={jax_site_c[key]['Sb_d3_deg']:+5.1f}° | vs Exp: R={m_e['R_quad_01']:.4f} r={m_e['r']:+.4f} "
                    f"| vs MS: r={m_ms['r']:+.4f} | {wall:.1f}s",
                    flush=True,
                )
                break  # succeeded at highest lmax that fits 4 GB VRAM!
            except Exception as exc:
                print(f"[JAXspec {xc:3s} lmax={lmax_use} c] gpu_lu failed ({type(exc).__name__}: {str(exc)[:120]}), trying lmax=5...", flush=True)

    # Also test Layer-1 exact JAXspec(t_MS, R_MS) parity on lmax=7 using gmres_gpu (1 direction probe? No, full 41 dirs capped!)
    # Check MsSpec tl truncation to lmax=5/6? Test lmax=6 with gpu_lu using t_MS truncated to lmax=6 as fast parity check!
    ms_out = CACHE / "msspec" / "calc_none" / "output"
    clu_ms = read_clu(ms_out / "cluster.clu")
    tl_ms = read_tl(ms_out / "tmatrix.tl")
    rad_ms = read_rad(ms_out / "tmatrix.rad")
    order_ms = np.argsort(clu_ms["proto"], kind="stable")
    pos_ms = clu_ms["pos"][order_ms].astype(np.float64)
    proto_ms = clu_ms["proto"][order_ms]
    lmax_chk = 6
    s_l1 = PEDSetup(pos=pos_ms, lmax=np.full(len(pos_ms), lmax_chk, int),
                    t=[tl_ms["t"][p][: lmax_chk + 1] for p in proto_ms],
                    k=tl_ms["k"], li=2, rad=rad_ms, dirs=dirs_h, pols=pols_h,
                    gamma=gamma, z_top=float(pos_ms[:, 2].max()), U=None, initl=2, rad_convention="phagen")
    try:
        t0 = time.perf_counter()
        I41_l1 = UnifiedPED(s_l1, solver="gpu_lu", damping="msspec", n_refine=3).forward()
        m_l1 = metrics01(ms_none_f, fold_c3v(I41_l1))
        m_l1["wall_s"] = time.perf_counter() - t0
        m_l1["lmax"] = lmax_chk
        print(f"[JAXspec(t_MS, R_MS) lmax={lmax_chk}] vs MsSpec(lmax=7): R={m_l1['R_quad_01']:.4f} r={m_l1['r']:+.6f} | {m_l1['wall_s']:.1f}s", flush=True)
    except Exception as exc:
        m_l1 = dict(error=str(exc)[:180])

    # 3. Standalone JAXspec forward-only site ranking (a, b, c) at lmax=5 (fits all 3 sites cleanly in 4 GB VRAM!)
    lmax_rank = 5
    tsb_hl5, tag_hl5, rad_hl5, k_hl5, _, _ = build_jax_phases(syms_c, pos_c, KE_EV, lmax_rank, xc="hl")
    tsb_vb5, tag_vb5, rad_vb5, k_vb5, _, _ = build_jax_phases(syms_c, pos_c, KE_EV, lmax_rank, xc="vbh")
    site_ranking = {}
    site_curves_hl = {}
    for sk in ("a", "b", "c"):
        syms_s, pos_s, z_top_s = load_site_emitter0(sk)
        site_ranking[sk] = dict(nat=len(syms_s), n=int(len(syms_s) * (lmax_rank + 1) ** 2))
        for xc, tsb, tag, rad_t, kv in [
            ("hl", tsb_hl5, tag_hl5, rad_hl5, k_hl5),
            ("vbh", tsb_vb5, tag_vb5, rad_vb5, k_vb5),
        ]:
            s = PEDSetup(pos=pos_s, lmax=np.full(len(pos_s), lmax_rank, int),
                         t=[tsb] + [tag] * (len(pos_s) - 1), k=kv + 1j * gamma, li=2,
                         rad=rad_t, dirs=dirs_h, pols=pols_h, gamma=gamma, z_top=z_top_s + 0.2,
                         U=None, initl=2, rad_convention="exact")
            t0 = time.perf_counter()
            I41 = UnifiedPED(s, solver="gpu_lu", damping="complex", n_refine=3).forward()
            I81 = fold_c3v(I41)
            m_e = metrics01(i80_exp, I81)
            m_e["wall_s"] = time.perf_counter() - t0
            site_ranking[sk][xc] = m_e
            if xc == "hl":
                site_curves_hl[sk] = I81
        print(
            f"[Rank Site ({sk}) nat={len(syms_s):3d} lmax={lmax_rank}] "
            f"HL: R={site_ranking[sk]['hl']['R_quad_01']:.4f} r={site_ranking[sk]['hl']['r']:+.4f} | "
            f"vBH: R={site_ranking[sk]['vbh']['R_quad_01']:.4f} r={site_ranking[sk]['vbh']['r']:+.4f}",
            flush=True,
        )

    # 4. Fresh EDAC on Site (c) (Conv_EYE Fig. 6a: LPx, KE=47, V0=20, lmax=7, orders 1 25, IMFP=4.739)
    # Test beta=-45.0 (matches MsSpec THLUM=+45.0 -> e_th=40+45=85 deg!) AND beta=+45.0!
    edac_res = {}
    edac_curves = {}
    for beta_d, v0_d, tk, lbl in [
        (-45.0, 20.0, 0.0, "edac_bm45_v20_T0"),
        (-45.0, 20.0, 300.0, "edac_bm45_v20_T300"),
        (+45.0, 20.0, 0.0, "edac_bp45_v20_T0"),
        (-45.0, 0.0, 0.0, "edac_bm45_v0_T0"),
    ]:
        I41, w = run_edac_ce(syms_c, pos_c, z_top_c, phi_half, beta_d, v0_d, tk)
        I81 = fold_c3v(I41)
        m_e = metrics01(i80_exp, I81)
        m_ms = metrics01(ms_none_f, I81)
        edac_curves[lbl] = I81
        edac_res[lbl] = dict(beta=beta_d, v0=v0_d, temp_K=tk, lmax=7, orders="1 25", wall_s=w, vs_exp=m_e, vs_msspec=m_ms)
        print(f"[{lbl:18s}] vs Exp: R={m_e['R_quad_01']:.4f} r={m_e['r']:+.4f} | vs MS: r={m_ms['r']:+.4f} | wall={w}", flush=True)

    payload = dict(
        description="Exact Conv_EYE Fig. 6a Sb/Ag(111) 3-code forward-only check (KE=47 eV, V0=20 eV, theta_int=32.57 deg, theta_light=+45 deg, linear_qOz/LPx, IMFP=4.739 A, honest [0,1] norm)",
        exp_csv_comparison=dict(conv_eye_vs_jaxspec_dphi0_r=csv_r0, offset_deg=0.0),
        msspec_conv_eye=dict(
            nlmax=int(ms_none["nlmax"]), xc=str(ms_none["xc"]), mfp_A=float(ms_none["mfp"]),
            k_re=float(ms_none["k_re"]), k_im=float(ms_none["k_im"]),
            rigid=m_ms_none, averaged_tl_300K_225K=m_ms_avg,
            wall_s_rigid=float(ms_none["wall_s"]), wall_s_avg=float(ms_avg["wall_s"]),
        ),
        jaxspec_tMS_lmax6_parity=m_l1,
        jaxspec_site_c=jax_site_c,
        jaxspec_site_ranking_lmax5=site_ranking,
        edac_site_c=edac_res,
        total_wall_s=time.perf_counter() - t0_all,
    )
    (OUT / "e_real1_sbag_conv_eye_recipe.json").write_text(json.dumps(payload, indent=2) + "\n")

    # =========================================================================
    # 2-PANEL FIGURE (Honest [0, 1] min-max norm, phi in [-120, 120] deg)
    # =========================================================================
    apply_publication_style(font_size=9.6)
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(14.4, 5.5), sharey=True)

    axL.plot(phi_full, norm01(i80_exp), "o", color="#222222", ms=2.8, alpha=0.85, label="Exp (Cruguel 1997, Fig. 6a)", zorder=5)
    axL.plot(phi_full, norm01(ms_none_f), "-", color="#CC79A7", lw=2.0,
             label=f"Fresh MsSpec rigid (l=7, R={m_ms_none['R_quad_01']:.3f}, r={m_ms_none['r']:+.3f})")
    for k_j, col, ls, nm in [
        (next(k for k in jax_site_c if k.startswith("hl_")), "#0F4D92", "--", "JAXspec HL"),
        (next(k for k in jax_site_c if k.startswith("vbh_")), "#E69F00", "-.", "JAXspec vBH"),
    ]:
        rj = jax_site_c[k_j]
        axL.plot(phi_full, norm01(jax_c_curves[k_j]), ls, color=col, lw=1.9,
                 label=f"{nm} (l={rj['lmax']}, E_t=47, R={rj['vs_exp']['R_quad_01']:.3f}, r={rj['vs_exp']['r']:+.3f})")
    ed_bm = edac_res["edac_bm45_v20_T0"]
    axL.plot(phi_full, norm01(edac_curves["edac_bm45_v20_T0"]), ":", color="#009E73", lw=2.1,
             label=f"Fresh EDAC (β=-45°, V0=20, R={ed_bm['vs_exp']['R_quad_01']:.3f}, r={ed_bm['vs_exp']['r']:+.3f})")
    axL.set_title("(a) Site (c) 3-Code Overlay (Conv_EYE Fig. 6a Recipe)", fontsize=10.3, fontweight="bold")
    axL.set_xlabel("Azimuth φ (deg)"); axL.set_ylabel("Normalized intensity [0, 1]")
    axL.set_xlim(-120, 120); axL.set_xticks(np.arange(-120, 121, 30)); axL.set_ylim(-0.05, 1.15)
    axL.grid(True, alpha=0.25)
    axL.legend(fontsize=7.3, frameon=True, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=1)

    axR.plot(phi_full, norm01(i80_exp), "o", color="#222222", ms=2.8, alpha=0.85, label="Exp (Cruguel 1997, Fig. 6a)", zorder=5)
    for sk, col, ls, nm in [
        ("c", "#0F4D92", "-", "Site (c): surface sub."),
        ("b", "#D55E00", "--", "Site (b): 2nd-layer sub."),
        ("a", "#56B4E9", ":", "Site (a): fcc adatom"),
    ]:
        rs = site_ranking[sk]["hl"]
        axR.plot(phi_full, norm01(site_curves_hl[sk]), ls, color=col, lw=1.9,
                 label=f"{nm} (nat={site_ranking[sk]['nat']}, R={rs['R_quad_01']:.3f}, r={rs['r']:+.3f})")
    axR.set_title(f"(b) Forward-Only Site Ranking (JAXspec HL, lmax={lmax_rank}, ZERO fit)", fontsize=10.3, fontweight="bold")
    axR.set_xlabel("Azimuth φ (deg)")
    axR.set_xlim(-120, 120); axR.set_xticks(np.arange(-120, 121, 30))
    axR.grid(True, alpha=0.25)
    axR.legend(fontsize=7.3, frameon=True, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=1)

    fig.suptitle(
        "Sb/Ag(111) — Exact Conv_EYE Fig. 6a Recipe (KE=47 eV, V0=20 eV, θ_int=32.57°, θ_light=+45°, LPx, IMFP=4.739 Å, Honest [0,1] Norm)",
        fontsize=10.6, fontweight="bold", y=1.01,
    )
    plt.subplots_adjust(left=0.05, right=0.985, top=0.84, bottom=0.26, wspace=0.08)
    out_png = OUT / "e_real1_sbag_conv_eye_recipe.png"
    fig.savefig(out_png, dpi=180, bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)
    print(f"Saved {out_png} in {time.perf_counter() - t0_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
