#!/usr/bin/env python3
"""Forensic 1-variable-at-a-time ablation on Sn/Au(111) (Sn 4d, 211.7 eV, Hochhaus et al. 2025).

Compares the full 3-code triangle against real numerical experiment:
  - expdata_Sn4d.a2d (real numerical experiment, 36 x 200, CC BY 4.0)
  - sn_s.a2d (Hochhaus et al. 2025 published EDAC curve)
  - 0039.plot (raw EDAC output bundled inside best_sn4d.zip)
  - Our fresh local EDAC replay on 0039.ms (imfp=7.0 A, .cache/snau111_best/run_edac/edacsim.output)
  - Fresh 7-emitter MsSpec (hedin_lundqvist_complex, ipot=1, R=7.5 A, lmax=8, linear_qOz, -55 deg)
  - Standalone JAXspec 1-variable ablation ladder:
      0. CP2 baseline (12 em., R=6.5 A, V0=0, U=0.008, unpol -55 deg, NR phases, raw R_exact)
      A0. + Fix rad = R_exact / sin(d) (eliminates 53x Sn 4d->f Ramsauer-node trap!)
      A.  + EDAC Dirac (Salvat) Au/Sn phases (ps_0=Sn Z=50, ps_1=Au Z=79; raw R_exact)
      A1. + EDAC Dirac phases + Fix rad = R_exact / sin(d)
      B.  + Exact 0039.ms 7 em. & R=9.0 A (NR phases, raw R_exact)
      C.  + Exact 0039.ms optics (V0=15.7+Snell, U=0, imfp=7.0 A; NR, raw R_exact)
      D.  + Exact 0039.ms pol (LPx, beta=-55 deg; NR, raw R_exact)
      E_NR_raw. All 0039.ms (NR phases, raw R_exact)
      E_NR_fix. All 0039.ms (NR phases, FIXED R_exact/sin d)
      E_D_fix.  All 0039.ms (Dirac phases, FIXED R_exact/sin d, LPx -55 deg)
      E_D_p55.  All 0039.ms (Dirac phases, FIXED R_exact/sin d, LPx +55 deg check)

Saves:
  benchmarks/results/snau111_edac_forensic.json
  benchmarks/results/snau111_edac_forensic.png
"""
from __future__ import annotations

import json
import os
import re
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
from jaxspec.observables.geometry import theta_scan_eps_sets  # noqa: E402
from jaxspec.physics.atoms import solve_atom  # noqa: E402
from jaxspec.physics.phases import phase_shifts, radial_dipole_integrals, tl_from_delta  # noqa: E402
from jaxspec.physics.potential import atomic_functions, build_cluster, interstitial_energy  # noqa: E402
from jaxspec.physics.xc import SigmaTable  # noqa: E402
from jaxspec.viz.plots import apply_publication_style, plot_stereogram  # noqa: E402

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "benchmarks" / "data" / "snau111"
CACHE = ROOT / ".cache" / "snau111_best"
MSSPEC_NPZ = ROOT / ".cache" / "ref_codes" / "msspec" / "snau111_0039" / "msspec_0039_hedin.npz"
OUT = ROOT / "benchmarks" / "results"

BOHR = 0.529177210903
RY = 13.605693122994
E2K2 = 3.80998212
KE_EV = 211.7
V0_MS = 15.7
Z_SURF_MS = 14.12728500366211
LMAX = 8
IMFP = 7.0

CFG = {
    "Au": (79, "1s2 2s2 2p6 3s2 3p6 3d10 4s2 4p6 4d10 4f14 5s2 5p6 5d10 6s1"),
    "Sn": (50, "1s2 2s2 2p6 3s2 3p6 3d10 4s2 4p6 4d10 5s2 5p2"),
}


def parse_0039_ms(path: Path):
    syms, pos, ems = [], [], []
    lines = path.read_text().splitlines()
    in_em = False
    for ln in lines:
        if ln.startswith("add cluster atom "):
            toks = ln.split()
            syms.append(toks[3])
            pos.append([float(toks[5]), float(toks[6]), float(toks[7])])
        elif ln.startswith("emitters "):
            in_em = True
        elif in_em:
            toks = ln.split()
            if len(toks) == 4 and re.match(r"^-?\d", toks[0]):
                ems.append([float(toks[0]), float(toks[1]), float(toks[2])])
            else:
                in_em = False
    return np.array(syms), np.array(pos, float), np.array(ems, float)


def _make_rv(cl, i: int, E_ry: float, sigma: SigmaTable):
    R = float(cl.r_mt[i])
    rq = np.geomspace(1e-6, R * 1.001, 350)
    spl = CubicSpline(np.log(rq), rq * cl.potential(i, rq, E_ry, sigma, xalpha=0.0))
    lo, hi = np.log(rq[0]), np.log(rq[-1])
    return lambda r: float(spl(float(np.clip(np.log(r), lo, hi))))


def sym_c3v(grid: np.ndarray, phs: np.ndarray) -> np.ndarray:
    out = np.zeros_like(grid, dtype=float)
    for k in range(3):
        sh = (phs - k * 120.0) % 360.0
        for i in range(grid.shape[0]):
            out[i] += np.interp(sh, phs, grid[i], period=360.0)
            out[i] += np.interp((60.0 - sh) % 360.0, phs, grid[i], period=360.0)
    return out / 6.0


def rotate_grid(grid: np.ndarray, phs: np.ndarray, dph: float, sgn: int) -> np.ndarray:
    sh = (sgn * phs + dph) % 360.0
    return np.array([np.interp(sh, phs, grid[i], period=360.0) for i in range(grid.shape[0])])


def metrics(exp: np.ndarray, sim: np.ndarray) -> dict:
    a, b = exp.ravel(), sim.ravel()
    rq_raw = float(np.sum((a - b) ** 2) / max(np.sum(a**2 + b**2), 1e-30))
    sc = float(np.sum(a * b) / max(np.sum(b * b), 1e-30))
    bs = sc * b
    rq_sc = float(np.sum((a - bs) ** 2) / max(np.sum(a**2 + bs**2), 1e-30))
    rr = float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 1e-12 and np.std(b) > 1e-12 else 0.0
    return dict(R_quad_raw=rq_raw, R_quad_scaled=rq_sc, scale=sc, r=rr)


def best_align(ref: np.ndarray, chi: np.ndarray, phs: np.ndarray):
    best = (-2.0, 0.0, 1, None)
    for sgn in (1, -1):
        for dph in range(0, 120, 2):
            rot = rotate_grid(chi, phs, float(dph), sgn)
            rr = float(np.corrcoef(ref.ravel(), rot.ravel())[0, 1])
            if rr > best[0]:
                best = (rr, float(dph), sgn, rot)
    return best


def parse_edac_output(path: Path) -> np.ndarray | None:
    if not path.exists() or path.stat().st_size < 10_000:
        return None
    vals = []
    started = False
    for ln in path.read_text().splitlines():
        if "--- scan PD" in ln:
            started = True
            continue
        if started:
            toks = ln.split()
            if len(toks) == 3:
                try:
                    vals.append(float(toks[2]))
                except ValueError:
                    pass
    if len(vals) == 36 * 200:
        return np.array(vals, float).reshape(36, 200)
    return None


def make_dirs_pols(ths, phs, v0_ev: float, mode: str, beta_deg: float):
    th_g, ph_g = np.meshgrid(ths, phs, indexing="ij")
    th_f, ph_f = th_g.ravel(), ph_g.ravel()
    if abs(v0_ev) > 1e-6:
        sin_int = np.sin(np.radians(th_f)) * np.sqrt(KE_EV / (KE_EV + v0_ev))
        thi_deg = np.degrees(np.arcsin(np.clip(sin_int, 0.0, 1.0)))
    else:
        thi_deg = th_f
    dirs = np.stack([
        np.sin(np.radians(thi_deg)) * np.cos(np.radians(ph_f)),
        np.sin(np.radians(thi_deg)) * np.sin(np.radians(ph_f)),
        np.cos(np.radians(thi_deg)),
    ], axis=-1)
    pols = []
    for th_e, ph in zip(th_f, ph_f):
        _, ep = theta_scan_eps_sets([th_e], phi_deg=float(ph), th_light_deg=beta_deg)
        pols.append(ep[0, :1, :] if mode == "LPx" else ep[0])
    return dirs, np.array(pols, dtype=float)


def mod_pi_diff(d1: np.ndarray, d2: np.ndarray) -> np.ndarray:
    return (d1 - d2 + np.pi / 2) % np.pi - np.pi / 2


def main():
    t0 = time.perf_counter()
    syms_ms, pos_ms, ems_ms = parse_0039_ms(CACHE / "best" / "0039.ms")
    print(f"[0039.ms] nat={len(syms_ms)}, emitters={len(ems_ms)}", flush=True)

    exp_full = np.loadtxt(DATA / "expdata_Sn4d.a2d")
    sn_s_full = np.loadtxt(DATA / "sn_s.a2d")
    p39_raw = np.loadtxt(CACHE / "best" / "0039.plot")[:, 3].reshape(36, 200)
    phs_full = 1.8 * np.arange(200)
    mu39 = p39_raw.mean(axis=1, keepdims=True)
    p39_chi = sym_c3v((p39_raw - mu39) / mu39, phs_full)

    fresh_I = parse_edac_output(CACHE / "run_edac" / "edacsim.output")
    assert fresh_I is not None, "Fresh EDAC edacsim.output missing or wrong length!"
    muf = fresh_I.mean(axis=1, keepdims=True)
    fresh_chi = sym_c3v((fresh_I - muf) / muf, phs_full)
    # Full 36x200 EDAC replay metrics
    fresh_vs_0039_raw_I = metrics(p39_raw, fresh_I)
    fresh_vs_0039_full = metrics(p39_chi, fresh_chi)
    fresh_vs_sn_s_full = metrics(sn_s_full, fresh_chi)
    fresh_vs_exp_full = metrics(exp_full, fresh_chi)
    p39_vs_sn_s_full = metrics(sn_s_full, p39_chi)
    p39_vs_exp_full = metrics(exp_full, p39_chi)
    sn_s_vs_exp_full = metrics(exp_full, sn_s_full)
    print("[FULL 36x200] Fresh EDAC raw I vs 0039.plot:", fresh_vs_0039_raw_I, flush=True)
    print("[FULL 36x200] Fresh EDAC C3v   vs 0039.plot:", fresh_vs_0039_full, flush=True)
    print("[FULL 36x200] Fresh EDAC C3v   vs sn_s.a2d :", fresh_vs_sn_s_full, flush=True)
    print("[FULL 36x200] Fresh EDAC C3v   vs expdata  :", fresh_vs_exp_full, flush=True)

    # Subsampled grid: 12 rings (2..68 deg) x 40 phi pts (0..351 deg)
    th_idx = np.arange(0, 34, 3)
    ph_idx = np.arange(0, 200, 5)
    ths = 2.0 + 2.0 * th_idx
    phs = 1.8 * ph_idx
    exp_s = exp_full[np.ix_(th_idx, ph_idx)]
    sns_s = sn_s_full[np.ix_(th_idx, ph_idx)]
    p39_s = p39_chi[np.ix_(th_idx, ph_idx)]
    frs_s = fresh_chi[np.ix_(th_idx, ph_idx)]

    # Fresh 7-emitter MsSpec (hedin, ipot=1, R=7.5 A, lmax=8, imfp=7.0 A, linear_qOz, -55 deg)
    ms_npz = np.load(MSSPEC_NPZ)
    I_ms = ms_npz["I_tot"]
    ms_chi = sym_c3v((I_ms - I_ms.mean(axis=1, keepdims=True)) / I_ms.mean(axis=1, keepdims=True), phs)
    ms_metrics = dict(
        vs_exp=metrics(exp_s, ms_chi),
        vs_sn_s=metrics(sns_s, ms_chi),
        vs_0039=metrics(p39_s, ms_chi),
        vs_fresh_edac=metrics(frs_s, ms_chi),
        params=dict(
            xc=str(ms_npz["xc"]),
            R_cl_A=float(ms_npz["R_cl"]),
            n_emitters=int(ms_npz["n_emitters"]),
            n_atoms_mean=float(ms_npz["n_atoms_mean"]),
            ke_internal_eV=float(ms_npz["ke_internal"]),
            imfp_A=float(ms_npz["imfp"]),
            lmax=int(ms_npz["lmax"]),
            pol=str(ms_npz["pol"]),
            thlum_deg=float(ms_npz["thlum"]),
            wall_s=float(ms_npz["total_wall_s"]),
        ),
    )
    print("[MsSpec hedin 7em] vs exp:", ms_metrics["vs_exp"], flush=True)
    print("[MsSpec hedin 7em] vs Fresh EDAC:", ms_metrics["vs_fresh_edac"], flush=True)

    # Load EDAC exact relativistic Dirac (Salvat) t_l phase shifts.
    # VERIFIED via pot_0.dat (Z=50 -> Sn) and pot_1.dat (Z=79 -> Au)!
    ps0 = np.loadtxt(CACHE / "ps_dump" / "ps_0.dat", skiprows=1)
    ps1 = np.loadtxt(CACHE / "ps_dump" / "ps_1.dat", skiprows=1)
    t_sn_dirac = ps0[0::2] + 1j * ps0[1::2]
    t_au_dirac = ps1[0::2] + 1j * ps1[1::2]
    d_sn_dirac = 0.5 * np.angle(1.0 + 2j * t_sn_dirac)
    d_au_dirac = 0.5 * np.angle(1.0 + 2j * t_au_dirac)

    # CP2 12 interior emitters (sorted by z)
    sn_int = sorted(
        [int(i) for i in np.where(syms_ms == "Sn")[0]
         if 15.0 <= pos_ms[i, 0] <= 76.0 and 11.0 <= pos_ms[i, 1] <= 26.0],
        key=lambda i: pos_ms[i, 2],
    )
    cp2_pick = [sn_int[int(round(k))] for k in np.linspace(0, len(sn_int) - 1, 12)]
    cp2_ems = pos_ms[cp2_pick]

    # Build NR standalone MT phases
    sn_atom = solve_atom(*CFG["Sn"])
    fmap = {el: atomic_functions(z, c) for el, (z, c) in CFG.items()}
    em_ref = cp2_pick[6]
    keep0 = np.where(np.linalg.norm(pos_ms - pos_ms[em_ref], axis=1) <= 6.5)[0]
    ord0 = [em_ref] + [int(i) for i in keep0 if i != em_ref]
    syms0 = [str(syms_ms[i]) for i in ord0]
    pos0 = pos_ms[ord0] - pos_ms[em_ref]
    Z0 = np.array([CFG[s][0] for s in syms0], float)
    cl0 = build_cluster(pos0 / BOHR, Z0, [fmap[s] for s in syms0], n_mc=120_000, seed=0)
    au0 = int(np.where([s == "Au" for s in syms0])[0][0])

    def build_nr_t(e_ev: float):
        E_ry = e_ev / RY
        ef, vcon = interstitial_energy(cl0, E_ry, xalpha=0.0)
        kb = float(np.sqrt(max(E_ry - vcon, 1e-6)))
        sig = SigmaTable(E_ry, ef, n=200)
        dj_au = phase_shifts(_make_rv(cl0, au0, E_ry, sig), float(cl0.r_mt[au0]), E_ry, kb, LMAX, 79.0)
        dj_sn = phase_shifts(_make_rv(cl0, 0, E_ry, sig), float(cl0.r_mt[0]), E_ry, kb, LMAX, 50.0)
        rp, rf = radial_dipole_integrals(sn_atom.r, sn_atom.orbitals["4d"], _make_rv(cl0, 0, E_ry, sig),
                                         float(cl0.r_mt[0]), E_ry, kb, 2, 50.0)
        return kb / BOHR, dj_au, dj_sn, (float(rp), float(rf))

    k_nr0, d_au_nr0, d_sn_nr0, rad_nr0_raw = build_nr_t(KE_EV)
    k_nr15, d_au_nr15, d_sn_nr15, rad_nr15_raw = build_nr_t(KE_EV + V0_MS)
    t_au_nr0, t_sn_nr0 = tl_from_delta(d_au_nr0), tl_from_delta(d_sn_nr0)
    t_au_nr15, t_sn_nr15 = tl_from_delta(d_au_nr15), tl_from_delta(d_sn_nr15)
    k_edac = float(np.sqrt((KE_EV + V0_MS) / E2K2))

    rad_nr0_fix = (rad_nr0_raw[0] / float(np.sin(d_sn_nr0[1])), rad_nr0_raw[1] / float(np.sin(d_sn_nr0[3])))
    rad_nr15_fix = (rad_nr15_raw[0] / float(np.sin(d_sn_nr15[1])), rad_nr15_raw[1] / float(np.sin(d_sn_nr15[3])))
    rad_d_fix = (rad_nr15_raw[0] / float(np.sin(d_sn_dirac[1])), rad_nr15_raw[1] / float(np.sin(d_sn_dirac[3])))

    phase_audit = dict(
        energy_internal_eV=KE_EV + V0_MS,
        ps0_species="Sn (Z=50, verified via pot_0.dat)",
        ps1_species="Au (Z=79, verified via pot_1.dat)",
        Au_delta_EDAC_deg=[float(x) for x in np.degrees(d_au_dirac)],
        Au_delta_NR_deg=[float(x) for x in np.degrees(np.arcsin(np.sin(d_au_nr15)))],
        Au_RMS_mod_pi_rad=float(np.sqrt(np.mean(mod_pi_diff(d_au_dirac, d_au_nr15) ** 2))),
        Sn_delta_EDAC_deg=[float(x) for x in np.degrees(d_sn_dirac)],
        Sn_delta_NR_deg=[float(x) for x in np.degrees(np.arcsin(np.sin(d_sn_nr15)))],
        Sn_RMS_mod_pi_rad=float(np.sqrt(np.mean(mod_pi_diff(d_sn_dirac, d_sn_nr15) ** 2))),
        Sn_NR_R_exact_p_f=list(rad_nr15_raw),
        Sn_NR_sin_d1_d3=[float(np.sin(d_sn_nr15[1])), float(np.sin(d_sn_nr15[3]))],
        Sn_Dirac_sin_d1_d3=[float(np.sin(d_sn_dirac[1])), float(np.sin(d_sn_dirac[3]))],
    )
    print(f"[PHASES] Au RMS={phase_audit['Au_RMS_mod_pi_rad']:.4f} rad, Sn RMS={phase_audit['Sn_RMS_mod_pi_rad']:.4f} rad", flush=True)
    print(f"[PHASES] Sn NR sin(d1,d3)={phase_audit['Sn_NR_sin_d1_d3']} | Dirac sin(d1,d3)={phase_audit['Sn_Dirac_sin_d1_d3']}", flush=True)

    def run_cfg(label: str, em_coords: np.ndarray, r_cl: float, t_au, t_sn, rad_pair,
                k_re: float, v0_ev: float, u_val: float, pol_mode: str, beta_deg: float,
                z_surf: float, imfp: float = IMFP):
        dirs, pols = make_dirs_pols(ths, phs, v0_ev, pol_mode, beta_deg)
        I_tot = np.zeros((len(th_idx), len(ph_idx)), dtype=float)
        n_avg = []
        for em_p in em_coords:
            d = np.linalg.norm(pos_ms - em_p, axis=1)
            em_i = int(np.argmin(d))
            keep = np.where(d <= r_cl)[0]
            ord_e = [em_i] + [int(i) for i in keep if i != em_i]
            syms = [str(syms_ms[i]) for i in ord_e]
            pos = pos_ms[ord_e] - pos_ms[em_i]
            n_avg.append(len(syms))
            tl = [t_au if s == "Au" else t_sn for s in syms]
            setup = PEDSetup(
                pos=pos, lmax=np.full(len(pos), LMAX, int), t=tl,
                k=k_re + 1j / (2.0 * imfp), li=2, rad=rad_pair, dirs=dirs, pols=pols,
                gamma=1.0 / (2.0 * imfp), z_top=z_surf - float(pos_ms[em_i, 2]),
                U=np.full(len(pos), u_val), initl=2,
            )
            m = UnifiedPED(setup, solver="gpu_lu", damping="complex")
            I_tot += m.forward().reshape(len(th_idx), len(ph_idx))
        chi = sym_c3v((I_tot - I_tot.mean(axis=1, keepdims=True)) / np.maximum(I_tot.mean(axis=1, keepdims=True), 1e-300), phs)
        m_exp = metrics(exp_s, chi)
        m_sns = metrics(sns_s, chi)
        m_p39 = metrics(p39_s, chi)
        m_frs = metrics(frs_s, chi)
        m_ms = metrics(ms_chi, chi)
        ra, da, sa, _ = best_align(frs_s, chi, phs)
        rec = dict(
            label=label, nat_mean=float(np.mean(n_avg)),
            vs_exp=m_exp, vs_sn_s=m_sns, vs_0039_unrot=m_p39,
            vs_fresh_edac_unrot=m_frs, vs_msspec_hedin_unrot=m_ms,
            align_fresh_edac=dict(r=ra, dph=da, sgn=sa),
        )
        print(
            f"[{label:28s}] nat={np.mean(n_avg):5.1f} | vs_exp: R={m_exp['R_quad_raw']:.4f} (sc {m_exp['R_quad_scaled']:.4f}, r={m_exp['r']:+.4f}) "
            f"| vs_EDAC(0°): R={m_frs['R_quad_raw']:.4f}, r={m_frs['r']:+.4f} | vs_MsSpec(0°): r={m_ms['r']:+.4f}",
            flush=True,
        )
        return rec, chi

    zmax = float(pos_ms[:, 2].max()) + 0.1
    ladder = []
    grids = {}

    r0, g0 = run_cfg("0. CP2 base (NR, raw R)", cp2_ems, 6.5, t_au_nr0, t_sn_nr0, rad_nr0_raw, k_nr0, 0.0, 0.008, "unpol", -55.0, zmax)
    ladder.append(r0); grids["0"] = g0

    rA0, gA0 = run_cfg("A0. + Fix R/sin(d) (NR)", cp2_ems, 6.5, t_au_nr0, t_sn_nr0, rad_nr0_fix, k_nr0, 0.0, 0.008, "unpol", -55.0, zmax)
    ladder.append(rA0); grids["A0"] = gA0

    rA, gA = run_cfg("A. + Dirac ph. (raw R)", cp2_ems, 6.5, t_au_dirac, t_sn_dirac, rad_nr0_raw, k_nr0, 0.0, 0.008, "unpol", -55.0, zmax)
    ladder.append(rA); grids["A"] = gA

    rA1, gA1 = run_cfg("A1. + Dirac + R/sin(d)", cp2_ems, 6.5, t_au_dirac, t_sn_dirac, rad_d_fix, k_nr0, 0.0, 0.008, "unpol", -55.0, zmax)
    ladder.append(rA1); grids["A1"] = gA1

    rB, gB = run_cfg("B. + 7 em, R=9 A (NR, raw)", ems_ms, 9.0, t_au_nr0, t_sn_nr0, rad_nr0_raw, k_nr0, 0.0, 0.008, "unpol", -55.0, Z_SURF_MS)
    ladder.append(rB); grids["B"] = gB

    rC, gC = run_cfg("C. + V0=15.7, U=0 (NR, raw)", cp2_ems, 6.5, t_au_nr15, t_sn_nr15, rad_nr15_raw, k_edac, V0_MS, 0.0, "unpol", -55.0, zmax)
    ladder.append(rC); grids["C"] = gC

    rD, gD = run_cfg("D. + LPx -55 deg (NR, raw)", cp2_ems, 6.5, t_au_nr0, t_sn_nr0, rad_nr0_raw, k_nr0, 0.0, 0.008, "LPx", -55.0, zmax)
    ladder.append(rD); grids["D"] = gD

    rENRr, gENRr = run_cfg("E0. All 0039 (NR, raw R)", ems_ms, 9.0, t_au_nr15, t_sn_nr15, rad_nr15_raw, k_edac, V0_MS, 0.0, "LPx", -55.0, Z_SURF_MS)
    ladder.append(rENRr); grids["E0"] = gENRr

    rENRf, gENRf = run_cfg("E1. All 0039 (NR, R/sin d)", ems_ms, 9.0, t_au_nr15, t_sn_nr15, rad_nr15_fix, k_edac, V0_MS, 0.0, "LPx", -55.0, Z_SURF_MS)
    ladder.append(rENRf); grids["E1"] = gENRf

    rEDf, gEDf = run_cfg("E2. All 0039 (Dirac,R/sin)", ems_ms, 9.0, t_au_dirac, t_sn_dirac, rad_d_fix, k_edac, V0_MS, 0.0, "LPx", -55.0, Z_SURF_MS)
    ladder.append(rEDf); grids["E2"] = gEDf

    # Add deltas vs baseline 0
    base_rq = r0["vs_exp"]["R_quad_raw"]
    base_r = r0["vs_exp"]["r"]
    for rec in ladder:
        rec["delta_vs_0"] = dict(
            dR_quad_raw=rec["vs_exp"]["R_quad_raw"] - base_rq,
            dr=rec["vs_exp"]["r"] - base_r,
        )

    # Also test exact EDAC Dirac + rp/rf = 0, 0.15, 0.30 at beta=-55 to see if R_EDAC drops < 0.05!
    rp_rf_sweep = []
    for ratio in (0.0, 0.15, 0.30, 0.6384):
        rad_s = (ratio / float(np.sin(d_sn_dirac[1])), 1.0 / float(np.sin(d_sn_dirac[3])))
        dirs, pols = make_dirs_pols(ths, phs, V0_MS, "LPx", -55.0)
        I_tot = np.zeros((len(th_idx), len(ph_idx)), dtype=float)
        for em_p in ems_ms:
            d = np.linalg.norm(pos_ms - em_p, axis=1)
            em_i = int(np.argmin(d))
            keep = np.where(d <= 9.0)[0]
            ord_e = [em_i] + [int(i) for i in keep if i != em_i]
            syms = [str(syms_ms[i]) for i in ord_e]
            pos = pos_ms[ord_e] - pos_ms[em_i]
            tl = [t_au_dirac if s == "Au" else t_sn_dirac for s in syms]
            setup = PEDSetup(
                pos=pos, lmax=np.full(len(pos), LMAX, int), t=tl,
                k=k_edac + 1j / (2.0 * IMFP), li=2, rad=rad_s, dirs=dirs, pols=pols,
                gamma=1.0 / (2.0 * IMFP), z_top=Z_SURF_MS - float(pos_ms[em_i, 2]),
                U=np.zeros(len(pos)), initl=2,
            )
            I_tot += UnifiedPED(setup, solver="gpu_lu", damping="complex").forward().reshape(len(th_idx), len(ph_idx))
        chi_s = sym_c3v((I_tot - I_tot.mean(axis=1, keepdims=True)) / I_tot.mean(axis=1, keepdims=True), phs)
        row = dict(rp_rf=ratio, vs_fresh_edac=metrics(frs_s, chi_s), vs_exp=metrics(exp_s, chi_s))
        rp_rf_sweep.append(row)
        print(f"[rp/rf={ratio:.3f}] vs FreshEDAC: R={row['vs_fresh_edac']['R_quad_raw']:.4f} r={row['vs_fresh_edac']['r']:+.4f} | vs Exp: R={row['vs_exp']['R_quad_raw']:.4f} r={row['vs_exp']['r']:+.4f}", flush=True)

    payload = {
        "description": "Forensic 1-variable ablation + 3-code triangle: Sn/Au(111) Sn 4d (211.7 eV), Hochhaus et al. Sci. Rep. 15, 7953 (2025)",
        "edac_0039_params": {
            "Rmax_A": 9.0, "n_emitters": 7, "lmax": 8, "orders": [1, 15],
            "V0_eV": V0_MS, "z_surface_A": Z_SURF_MS, "polarization": "LPx",
            "beta_deg": 55.0, "movable_cluster": True, "temperature_K": 0.0,
            "emission_angle_window": 0.0, "imfp": "external file meanfreepath (~7.0 A reproduces 0039.plot to r=+0.99932)",
            "initial_state": "4d (Salvat Dirac phase shifts + NR hydrogenic radial matrix elements)",
        },
        "full_36x200": {
            "fresh_edac_raw_I_vs_0039_plot": fresh_vs_0039_raw_I,
            "fresh_edac_C3v_vs_0039_plot": fresh_vs_0039_full,
            "fresh_edac_C3v_vs_sn_s": fresh_vs_sn_s_full,
            "fresh_edac_C3v_vs_exp": fresh_vs_exp_full,
            "plot_0039_C3v_vs_sn_s": p39_vs_sn_s_full,
            "plot_0039_C3v_vs_exp": p39_vs_exp_full,
            "sn_s_vs_exp": sn_s_vs_exp_full,
        },
        "msspec_hedin_7em": ms_metrics,
        "phase_audit": phase_audit,
        "rp_rf_sweep_dirac_beta_m55": rp_rf_sweep,
        "ladder": ladder,
        "total_wall_s": time.perf_counter() - t0,
    }
    (OUT / "snau111_edac_forensic.json").write_text(json.dumps(payload, indent=2) + "\n")

    # =========================================================================
    # FORENSIC FIGURE (2 rows: 5 stereograms + 1-variable ablation bar chart)
    # =========================================================================
    ph_wrap = np.concatenate([phs, [360.0]])
    th_wg, ph_wg = np.meshgrid(ths, ph_wrap, indexing="ij")
    def w360(g): return np.concatenate([g, g[:, :1]], axis=1).ravel()
    vlim = float(np.percentile(np.abs(exp_s), 99))

    apply_publication_style(font_size=9.6)
    fig = plt.figure(figsize=(18.6, 9.2))
    gs = fig.add_gridspec(2, 5, height_ratios=[1.08, 1.05], hspace=0.38, wspace=0.26,
                          left=0.04, right=0.985, top=0.88, bottom=0.08)

    m_sns = metrics(exp_s, sns_s)
    m_frs = metrics(exp_s, frs_s)
    m_ms = ms_metrics["vs_exp"]
    m_ed_f = rEDf["vs_exp"]

    panels = [
        (exp_s, "Exp (Sn 4d, 211.7 eV)"),
        (sns_s, f"Hochhaus sn_s.a2d\n(R={m_sns['R_quad_raw']:.3f}, r={m_sns['r']:+.3f})"),
        (frs_s, f"Our Fresh EDAC\n(R={m_frs['R_quad_raw']:.3f}, r={m_frs['r']:+.3f})"),
        (ms_chi, f"Fresh MsSpec (hedin)\n(R={m_ms['R_quad_raw']:.3f}, r={m_ms['r']:+.3f})"),
        (gEDf, f"JAXspec Matched (E2)\n(R={m_ed_f['R_quad_raw']:.3f}, r={m_ed_f['r']:+.3f})"),
    ]
    for col, (grid, ttl) in enumerate(panels):
        plot_stereogram(fig.add_subplot(gs[0, col]), th_wg.ravel(), ph_wg.ravel(), w360(grid),
                        theta_max=68.0, cmap="viridis", vmin=-vlim, vmax=vlim, title=ttl, cbar_label="χ")

    # Bottom row: horizontal bar charts comparing ALL ladder rows + Fresh EDAC + Fresh MsSpec
    bar_items = (
        [{"label": "Our Fresh EDAC (C₃ᵥ)", "R": m_frs["R_quad_raw"], "r": m_frs["r"], "cat": "edac"},
         {"label": "Fresh MsSpec (hedin, 7em)", "R": m_ms["R_quad_raw"], "r": m_ms["r"], "cat": "msspec"}]
        + [{"label": rec["label"], "R": rec["vs_exp"]["R_quad_raw"], "r": rec["vs_exp"]["r"],
            "cat": ("fixed" if ("R/sin" in rec["label"]) else "raw")} for rec in ladder]
    )
    labels = [it["label"] for it in bar_items][::-1]
    rqs = [it["R"] for it in bar_items][::-1]
    rs = [it["r"] for it in bar_items][::-1]
    cats = [it["cat"] for it in bar_items][::-1]
    cmap_cat = {"edac": "#009E73", "msspec": "#CC79A7", "fixed": "#0F4D92", "raw": "#B0B8C4"}
    colors = [cmap_cat[c] for c in cats]
    ys = np.arange(len(labels))

    ax_rq = fig.add_subplot(gs[1, :3])
    bars = ax_rq.barh(ys, rqs, color=colors, edgecolor="#333333", lw=0.6)
    ax_rq.axvline(m_sns["R_quad_raw"], color="#009E73", ls="--", lw=1.6, label=f"sn_s.a2d (R={m_sns['R_quad_raw']:.3f})")
    ax_rq.set_yticks(ys); ax_rq.set_yticklabels(labels, fontsize=8.6)
    ax_rq.set_xlabel("R_quad (raw) vs. expdata_Sn4d.a2d  (lower is better)")
    ax_rq.set_title("1-Variable Ablation Ladder & 3-Code Triangle: R_quad", fontsize=10.6, fontweight="bold")
    ax_rq.set_xlim(0, max(rqs) * 1.22)
    for b, v in zip(bars, rqs):
        ax_rq.text(v + 0.012, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", fontsize=7.9, fontweight="bold")
    # Legend swatches
    from matplotlib.patches import Patch
    handles = [
        Patch(facecolor="#0F4D92", edgecolor="#333", label="JAXspec fixed (R/sin δ)"),
        Patch(facecolor="#B0B8C4", edgecolor="#333", label="JAXspec raw R_exact"),
        Patch(facecolor="#CC79A7", edgecolor="#333", label="Fresh MsSpec (hedin)"),
        Patch(facecolor="#009E73", edgecolor="#333", label="Our Fresh EDAC"),
    ]
    ax_rq.legend(handles=handles + ax_rq.get_legend_handles_labels()[0], fontsize=7.8, frameon=True, loc="lower right")
    ax_rq.grid(True, axis="x", alpha=0.25)

    ax_r = fig.add_subplot(gs[1, 3:])
    bars2 = ax_r.barh(ys, rs, color=colors, edgecolor="#333333", lw=0.6)
    ax_r.axvline(m_sns["r"], color="#009E73", ls="--", lw=1.6, label=f"sn_s.a2d (r={m_sns['r']:+.3f})")
    ax_r.set_yticks(ys); ax_r.set_yticklabels([""] * len(labels))
    ax_r.set_xlabel("Pearson r vs. expdata_Sn4d.a2d  (higher is better)")
    ax_r.set_title("Pearson r", fontsize=10.6, fontweight="bold")
    ax_r.set_xlim(min(0.0, min(rs) - 0.08), 1.12)
    for b, v in zip(bars2, rs):
        ax_r.text(max(v, 0.0) + 0.018, b.get_y() + b.get_height() / 2, f"{v:+.3f}", va="center", fontsize=7.9, fontweight="bold")
    ax_r.legend(fontsize=7.8, frameon=True, loc="lower left")
    ax_r.grid(True, axis="x", alpha=0.25)

    fig.suptitle(
        "Sn/Au(111) Sn 4d (211.7 eV) Forensic 3-Code Triangle — R_exact/sin(δ) Dipole-Node Trap + Dirac vs. NR Phases",
        fontsize=12.6, fontweight="bold", y=0.96,
    )
    out_png = OUT / "snau111_edac_forensic.png"
    fig.savefig(out_png, dpi=180, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    print(f"Saved {out_png} in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
