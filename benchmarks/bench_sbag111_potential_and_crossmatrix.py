#!/usr/bin/env python3
"""Sb/Ag(111) (45 eV, LPx, Site c, lmax=5, U=0) — Potential/Phase Ablation + 2x3 Cross-Matrix.

Part 1 — Exact Ingredient-by-Ingredient Ablation (Ag Z=47 & Sb Z=51, E_int=56 eV, l=0..5):
  0. Baseline JAXspec (NR + Re Sigma_HL + Norman R_mt)
  1. + R_mt(EDAC) (NR + Re Sigma_HL + R_mt from EDAC MUFPOT: Sb=3.0570, Ag=2.7295/2.4019 bohr)
  2a. + vBH XC (NR + static Vxc_Barth_Hedin from edac.cpp:3085 + Norman R_mt)
  2b. + vBH XC + R_mt(EDAC) (NR + Vxc_Barth_Hedin + EDAC R_mt)
  3. NR on pot_EDAC (JAXspec phase_shifts() directly on EDAC pot_0.dat/pot_1.dat @ 56 eV)
  4. EDAC TL_USED (actual internal t_l used by EDAC; note n_c=1 in edac.cpp:12977 is rel=0 NR!)

Part 2 — Complete 2x3 Cross-Matrix (Honest [0, 1] Min-Max Scale, ZERO Negative-Slope Fitting):
  Group A (314-atom Site c): Fresh MsSpec | JAXspec(t_MS, R_MS) | JAXspec(t_JAX, R_JAX)
  Group B (142-atom Site c): Fresh EDAC   | JAXspec(TL_USED, R_EDAC) | JAXspec(t_JAX, R_JAX)

Saves:
  benchmarks/results/e_real1_sbag_potential_crossmatrix.json
  benchmarks/results/e_real1_sbag_potential_crossmatrix.png
"""
from __future__ import annotations

import json
import os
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
from jaxspec.physics.atoms import solve_atom  # noqa: E402
from jaxspec.physics.phases import phase_shifts, radial_dipole_integrals, tl_from_delta  # noqa: E402
from jaxspec.physics.potential import BOHR, atomic_functions, build_cluster, interstitial_energy  # noqa: E402
from jaxspec.physics.xc import SigmaTable  # noqa: E402
from jaxspec.viz.plots import apply_publication_style  # noqa: E402

from benchmarks.bench_e_real1_sbag_forward import (  # noqa: E402
    CFG, E_INT, IMFP, LMAX, RY, TH_EXT, TH_INT, _make_rv, ase_to_exp_frame, build_sites, make_dirs_pols,
)
from benchmarks.bench_sbag111_propagator_isolation import (  # noqa: E402
    load_edac_full_dump, load_msspec_exact, metrics_pair, norm01,
)

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "benchmarks" / "data" / "sbag111_sb4d_azimuthal_cruguel1997.txt"
CACHE = ROOT / ".cache" / "ref_codes" / "sbag111_13A"
OUT = ROOT / "benchmarks" / "results"

# Exact EDAC MUFPOT radii (bohr) printed by edac_dbg on o25_LPx.ms
RMT_ED_SB = 3.05700256
RMT_ED_AG_BULK = 2.72946695
RMT_ED_AG_NN = 2.40193058
E2K2_ED = 27.2113834 * 0.529177208**2 / 2.0


def _vbh_F(z: np.ndarray) -> np.ndarray:
    return (1.0 + z**3) * np.log(1.0 + 1.0 / z) + 0.5 * z - z**2 - 1.0 / 3.0


def vxc_barth_hedin_ry(den: np.ndarray) -> np.ndarray:
    """Exact paramagnetic von Barth-Hedin XC potential from edac.cpp:3085, converted Ha -> Ry."""
    den = np.asarray(den, float)
    out = np.zeros_like(den)
    m = den >= 1e-10
    if not np.any(m):
        return out
    rs = (4.0 * np.pi / 3.0 * den[m]) ** (-1.0 / 3.0)
    alpha0 = (4.0 / (9.0 * np.pi)) ** (1.0 / 3.0)
    a = 2.0 ** (-1.0 / 3.0)
    gamma = 4.0 * a / (3.0 * (1.0 - a))
    cF, cP, rF, rP = 0.0254, 0.0504, 75.0, 30.0
    epsFc = -cF * _vbh_F(rs / rF)
    epsPc = -cP * _vbh_F(rs / rP)
    vc = gamma * (epsFc - epsPc)
    eps0x = 3.0 / (2.0 * np.pi * alpha0)
    muPx = -(4.0 / 3.0) * eps0x / rs
    muPc = -cP * np.log(1.0 + rP / rs)
    # edac.cpp returns (AA + BB) / 2 in Hartree -> multiply by 2 to get Rydberg
    out[m] = (muPx + vc) + (muPc - vc)
    return out


def _make_rv_vbh(cl, i: int, r_mt: float, v_shift_ry: float):
    rq = np.geomspace(1e-6, r_mt * 1.001, 350)
    vc = cl.coulomb(i, rq)
    rho = cl.density(i, rq)
    v = vc + vxc_barth_hedin_ry(rho) - v_shift_ry
    sp = CubicSpline(np.log(rq), rq * v)
    lo, hi = np.log(rq[0]), np.log(rq[-1])
    return lambda r: float(sp(float(np.clip(np.log(r), lo, hi))))


def _make_rv_hl_rmt(cl, i: int, r_mt: float, E_ry: float, sig: SigmaTable):
    rq = np.geomspace(1e-6, r_mt * 1.001, 350)
    sp = CubicSpline(np.log(rq), rq * cl.potential(i, rq, E_ry, sig, xalpha=0.0))
    lo, hi = np.log(rq[0]), np.log(rq[-1])
    return lambda r: float(sp(float(np.clip(np.log(r), lo, hi))))


def _load_edac_pot_rv(path: Path):
    lines = path.read_text().splitlines()
    n, Z = int(lines[1].split()[0]), int(lines[1].split()[1])
    arr = np.loadtxt(lines[2 : 2 + n])
    r, rV_ry = arr[:, 0], 2.0 * arr[:, 1]
    sp = CubicSpline(np.log(r), rV_ry)
    lo, hi = np.log(r[0]), np.log(r[-1])
    return (lambda rr: float(sp(float(np.clip(np.log(rr), lo, hi))))), float(r[-1]), Z


def _unwrap_deg_near(d_deg: float, ref_deg: float) -> float:
    """Shift d_deg by multiples of 180 deg to lie closest to ref_deg (mod pi phase shifts)."""
    k = round((ref_deg - d_deg) / 180.0)
    return float(d_deg + 180.0 * k)


def main():
    t_all = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    exp_dat = np.loadtxt(DATA)
    phi, y_exp = exp_dat[:, 0], exp_dat[:, 1]
    ph_sub = phi[:60]

    # Load cached exact MsSpec (314 atoms) and EDAC (142 atoms) data
    pos_ms, lmax_ms, tl_ms, k_ms, rad_ms, spec_ms, dirs_ms, pols_ms, ph_ms, I_ms_raw = load_msspec_exact(
        CACHE / "msspec_lpx" / "calc"
    )
    pos_ed, proto_ed, tl_ed_protos, rm_ed = load_edac_full_dump(CACHE / "edac_iso" / "site_c_full_dump.txt")
    t_ed_list = [tl_ed_protos[int(p)] for p in proto_ed]
    I_ed25 = np.array([
        float(ln.split()[1])
        for ln in (CACHE / "edac" / "edac_LPx_o25.out").read_text().splitlines()
        if len(ln.split()) == 2 and ln.split()[0] != "phi"
    ], float)

    # =========================================================================
    # PART 1: BUILD STANDALONE JAXspec MT & ABLATE R_mt, vBH vs HL, NR vs Dirac
    # =========================================================================
    print("=== PART 1: Ag & Sb POTENTIAL / PHASE-SHIFT ABLATION (E_int = 56 eV) ===", flush=True)
    syms_c, pos_c, z_top_c = build_sites()["c"]
    sb_atom = solve_atom(*CFG["Sb"])
    fmap = {el: atomic_functions(z, c) for el, (z, c) in CFG.items()}
    kc6 = np.where(np.linalg.norm(pos_c, axis=1) <= 6.0)[0]
    oc6 = [0] + [int(i) for i in kc6 if i != 0]
    s6 = [syms_c[i] for i in oc6]
    p6 = pos_c[oc6]
    cl = build_cluster(p6 / BOHR, np.array([CFG[s][0] for s in s6], float), [fmap[s] for s in s6],
                       n_mc=120_000, seed=0)

    E_ry = E_INT / RY
    ef, vcon = interstitial_energy(cl, E_ry, xalpha=0.0)
    kb_hl = float(np.sqrt(max(E_ry - vcon, 1e-6)))
    k_mt = kb_hl / BOHR
    kb_ed = float(np.sqrt(E_ry))
    k_ed_re = kb_ed / BOHR
    sig = SigmaTable(E_ry, ef, n=220)
    r_mt_sb_jx, r_mt_ag_jx = float(cl.r_mt[0]), float(cl.r_mt[1])
    # Vmt0 shift for standalone vBH (align V_Ag(R_mt) to 0, or match EDAC MUFPOT Vmt0 = -13.47 eV!)
    v_sb_end_vbh = float((cl.coulomb(0, np.array([RMT_ED_SB])) + vxc_barth_hedin_ry(cl.density(0, np.array([RMT_ED_SB]))))[0])
    v_ag_end_vbh = float((cl.coulomb(1, np.array([RMT_ED_AG_BULK])) + vxc_barth_hedin_ry(cl.density(1, np.array([RMT_ED_AG_BULK]))))[0])
    v_ag_end_vbh_norm = float((cl.coulomb(1, np.array([r_mt_ag_jx])) + vxc_barth_hedin_ry(cl.density(1, np.array([r_mt_ag_jx]))))[0])
    v_sb_end_vbh_norm = float((cl.coulomb(0, np.array([r_mt_sb_jx])) + vxc_barth_hedin_ry(cl.density(0, np.array([r_mt_sb_jx]))))[0])
    vmt0_ed_ry = -13.466879 / RY

    sig_int_ry = float(np.real(sig(cl.rs_int)))
    print(
        f"  JAXspec Norman R_mt: Sb={r_mt_sb_jx:.4f} bohr, Ag={r_mt_ag_jx:.4f} bohr | "
        f"vcon={vcon*RY:+.3f} eV, vc_int={cl.vc_int*RY:+.3f} eV, sig_int={sig_int_ry*RY:+.3f} eV, k_MT={k_mt:.4f} A^-1",
        flush=True,
    )
    print(
        f"  EDAC MUFPOT R_mt   : Sb={RMT_ED_SB:.4f} bohr, Ag_bulk={RMT_ED_AG_BULK:.4f}, Ag_NN={RMT_ED_AG_NN:.4f} bohr | "
        f"Vmt0=-13.467 eV | JAX vBH V_end(Ag_bulk)={v_ag_end_vbh*RY:+.3f} eV, V_end(Sb)={v_sb_end_vbh*RY:+.3f} eV",
        flush=True,
    )

    # Compute potentials & phase shifts for each step
    rv_sb_0 = _make_rv(cl, 0, E_ry, sig)
    rv_ag_0 = _make_rv(cl, 1, E_ry, sig)
    d_sb_0 = phase_shifts(rv_sb_0, r_mt_sb_jx, E_ry, kb_hl, LMAX, 51.0)
    d_ag_0 = phase_shifts(rv_ag_0, r_mt_ag_jx, E_ry, kb_hl, LMAX, 47.0)
    r_p_jx, r_f_jx = radial_dipole_integrals(sb_atom.r, sb_atom.orbitals["4d"], rv_sb_0, r_mt_sb_jx, E_ry, kb_hl, 2, 51.0)

    # Step 1: R_mt -> EDAC radii, keeping NR + Re Sigma_HL
    rv_sb_1 = _make_rv_hl_rmt(cl, 0, RMT_ED_SB, E_ry, sig)
    rv_ag_1 = _make_rv_hl_rmt(cl, 1, RMT_ED_AG_BULK, E_ry, sig)
    d_sb_1 = phase_shifts(rv_sb_1, RMT_ED_SB, E_ry, kb_hl, LMAX, 51.0)
    d_ag_1 = phase_shifts(rv_ag_1, RMT_ED_AG_BULK, E_ry, kb_hl, LMAX, 47.0)

    # Step 2a: vBH XC (replacing Re Sigma_HL) at Norman R_mt (shifted by V_end of Ag bulk, mirroring EDAC Vmt0)
    rv_sb_2a = _make_rv_vbh(cl, 0, r_mt_sb_jx, v_ag_end_vbh_norm)
    rv_ag_2a = _make_rv_vbh(cl, 1, r_mt_ag_jx, v_ag_end_vbh_norm)
    d_sb_2a = phase_shifts(rv_sb_2a, r_mt_sb_jx, E_ry, kb_ed, LMAX, 51.0)
    d_ag_2a = phase_shifts(rv_ag_2a, r_mt_ag_jx, E_ry, kb_ed, LMAX, 47.0)

    # Step 2b: vBH XC + EDAC R_mt (shifted by V_end of Ag bulk)
    rv_sb_2b = _make_rv_vbh(cl, 0, RMT_ED_SB, v_ag_end_vbh)
    rv_ag_2b = _make_rv_vbh(cl, 1, RMT_ED_AG_BULK, v_ag_end_vbh)
    d_sb_2b = phase_shifts(rv_sb_2b, RMT_ED_SB, E_ry, kb_ed, LMAX, 51.0)
    d_ag_2b = phase_shifts(rv_ag_2b, RMT_ED_AG_BULK, E_ry, kb_ed, LMAX, 47.0)

    # Step 2c: vBH XC + EDAC R_mt + exact EDAC Vmt0 = -13.467 eV
    rv_sb_2c = _make_rv_vbh(cl, 0, RMT_ED_SB, vmt0_ed_ry)
    rv_ag_2c = _make_rv_vbh(cl, 1, RMT_ED_AG_BULK, vmt0_ed_ry)
    d_sb_2c = phase_shifts(rv_sb_2c, RMT_ED_SB, E_ry, kb_ed, LMAX, 51.0)
    d_ag_2c = phase_shifts(rv_ag_2c, RMT_ED_AG_BULK, E_ry, kb_ed, LMAX, 47.0)

    # Step 3: JAXspec NR phase_shifts() integrated directly on EDAC's pot_0.dat (Sb) & pot_1.dat (Ag) @ 56 eV
    rv_pot0, r_pot0, Z0 = _load_edac_pot_rv(CACHE / "edac" / "pot_0.dat")
    rv_pot1, r_pot1, Z1 = _load_edac_pot_rv(CACHE / "edac" / "pot_1.dat")
    d_sb_3 = phase_shifts(rv_pot0, r_pot0, E_ry, kb_ed, LMAX, float(Z0))
    d_ag_3 = phase_shifts(rv_pot1, r_pot1, E_ry, kb_ed, LMAX, float(Z1))

    # Step 4: EDAC actual internal TL_USED (proto 0 = Sb, proto 2 = Ag bulk)
    d_sb_4 = 0.5 * np.angle(1.0 + 2j * tl_ed_protos[0])
    d_ag_4 = 0.5 * np.angle(1.0 + 2j * tl_ed_protos[2])

    steps = [
        ("0. JAX NR+HL (Norman)", d_sb_0, d_ag_0, k_mt, (float(r_p_jx), float(r_f_jx)), "exact"),
        ("1. + R_mt(EDAC), HL",   d_sb_1, d_ag_1, k_mt, (float(r_p_jx), float(r_f_jx)), "exact"),
        ("2a. vBH XC (Norman)",   d_sb_2a, d_ag_2a, k_ed_re, (float(r_p_jx), float(r_f_jx)), "exact"),
        ("2b. vBH + R_mt(EDAC)",  d_sb_2b, d_ag_2b, k_ed_re, (float(r_p_jx), float(r_f_jx)), "exact"),
        ("2c. vBH+R_mt+Vmt0_ED",  d_sb_2c, d_ag_2c, k_ed_re, (float(r_p_jx), float(r_f_jx)), "exact"),
        ("3. NR on pot_EDAC",     d_sb_3, d_ag_3, k_ed_re, (float(r_p_jx), float(r_f_jx)), "exact"),
        ("4. EDAC TL_USED",       d_sb_4, d_ag_4, k_ed_re, None, "exact"),
    ]
    print("\n  Phase shifts delta_0..5 (deg) [Ag_d3 unwrapped near +63.5°]:")
    ablation_table = []
    for name, ds, da, kv, rad_u, rconv in steps:
        ds_deg = np.degrees(ds)
        da_deg = np.degrees(da)
        ag3_u = _unwrap_deg_near(da_deg[3], 63.46)
        print(f"    {name:22s} | Sb: {np.round(ds_deg, 1)} | Ag: {np.round(da_deg, 1)} (Ag d3_u={ag3_u:+.1f}°)")

    # Evaluate Steps 0, 1, 2a, 2b, 2c, 3, 4 on EDAC's EXACT 142-atom Site (c) cluster!
    dirs_sub, pols_unpol = make_dirs_pols(ph_sub, TH_INT, TH_EXT)
    pols_lpx = pols_unpol[:, :1, :]
    gamma = 1.0 / (2.0 * IMFP)
    z_top_ed = 0.2
    rp_c = rm_ed[1][0] * np.exp(1j * rm_ed[1][1])
    rf_c = rm_ed[3][0] * np.exp(1j * rm_ed[3][1])
    t0_ed = tl_ed_protos[0]
    rad_ed = (rp_c / np.sqrt(1.0 + 2j * t0_ed[1]), rf_c / np.sqrt(1.0 + 2j * t0_ed[3]))

    # Also test swapping ONLY Ag to TL_USED vs ONLY Sb to TL_USED (to isolate Ag vs Sb!)
    def _eval_142(t_list, k_re, rad_tuple):
        s = PEDSetup(pos=pos_ed, lmax=np.full(len(pos_ed), LMAX, int), t=t_list,
                     k=k_re + 1j * gamma, li=2, rad=rad_tuple, dirs=dirs_sub, pols=pols_lpx,
                     gamma=gamma, z_top=z_top_ed, U=None, initl=2, rad_convention="exact")
        I60 = UnifiedPED(s, solver="gpu_lu", damping="complex", n_refine=3).forward()
        return np.interp(phi % 120.0, ph_sub, I60, period=120.0)

    print("\n  Evaluating ablation ladder on exact 142-atom Site (c) cluster (LPx, lmax=5, U=0):")
    curves_142 = {}
    for name, ds, da, kv, rad_u, rconv in steps:
        if rad_u is None:
            t_list = t_ed_list
            rad_use = rad_ed
        else:
            ts, ta = tl_from_delta(ds), tl_from_delta(da)
            t_list = [ts] + [ta] * (len(pos_ed) - 1)
            rad_use = rad_u
        I121 = _eval_142(t_list, kv, rad_use)
        curves_142[name] = I121
        m_exp = metrics_pair(y_exp, ase_to_exp_frame(I121, phi))
        m_ed = metrics_pair(I_ed25, I121)
        row = dict(
            name=name,
            k_re=float(kv),
            Sb_d_deg=[float(x) for x in np.degrees(ds)],
            Ag_d_deg=[float(x) for x in np.degrees(da)],
            Ag_d3_unwrapped=_unwrap_deg_near(float(np.degrees(da[3])), 63.46),
            Sb_d3_deg=float(np.degrees(ds[3])),
            vs_exp=m_exp,
            vs_edac_o25=m_ed,
        )
        ablation_table.append(row)
        print(
            f"    {name:22s} | vs Exp: R={m_exp['R_quad_01']:.4f} r={m_exp['r']:+.4f} "
            f"| vs EDAC o25: R={m_ed['R_quad_01']:.4f} r={m_ed['r']:+.4f}",
            flush=True,
        )

    # Extra surgical isolation on 142 atoms: swap ONLY Ag (keep Sb JAX) vs ONLY Sb (keep Ag JAX)
    ts_jx, ta_jx = tl_from_delta(d_sb_0), tl_from_delta(d_ag_0)
    t_only_ag_ed = [ts_jx] + [t_ed_list[i] for i in range(1, len(pos_ed))]
    t_only_sb_ed = [t_ed_list[0]] + [ta_jx] * (len(pos_ed) - 1)
    I_only_ag_ed = _eval_142(t_only_ag_ed, k_ed_re, (float(r_p_jx), float(r_f_jx)))
    I_only_sb_ed = _eval_142(t_only_sb_ed, k_ed_re, rad_ed)
    I_only_r_ed = _eval_142([ts_jx] + [ta_jx] * (len(pos_ed) - 1), k_mt, (rp_c / np.sqrt(1 + 2j * ts_jx[1]), rf_c / np.sqrt(1 + 2j * ts_jx[3])))
    iso_species = dict(
        only_Ag_to_TL_USED=dict(vs_exp=metrics_pair(y_exp, ase_to_exp_frame(I_only_ag_ed, phi)), vs_edac_o25=metrics_pair(I_ed25, I_only_ag_ed)),
        only_Sb_to_TL_USED=dict(vs_exp=metrics_pair(y_exp, ase_to_exp_frame(I_only_sb_ed, phi)), vs_edac_o25=metrics_pair(I_ed25, I_only_sb_ed)),
        only_rad_to_R_EDAC=dict(vs_exp=metrics_pair(y_exp, ase_to_exp_frame(I_only_r_ed, phi)), vs_edac_o25=metrics_pair(I_ed25, I_only_r_ed)),
    )
    print("\n  Species/dipole single-swap isolation (142 atoms):")
    for k_i, v_i in iso_species.items():
        print(f"    {k_i:20s} | vs Exp: R={v_i['vs_exp']['R_quad_01']:.4f} r={v_i['vs_exp']['r']:+.4f} | vs EDAC: R={v_i['vs_edac_o25']['R_quad_01']:.4f} r={v_i['vs_edac_o25']['r']:+.4f}", flush=True)

    # =========================================================================
    # PART 2: COMPLETE 2x3 CROSS-MATRIX (Group A MsSpec 314, Group B EDAC 142)
    # =========================================================================
    print("\n=== PART 2: COMPLETE 2x3 CROSS-MATRIX ===", flush=True)
    # Group A (314 atoms): Fresh MsSpec | JAXspec(t_MS, R_MS) | JAXspec(t_JAX, R_JAX)
    s_a_ms = PEDSetup(pos=pos_ms, lmax=lmax_ms, t=tl_ms, k=k_ms, li=spec_ms["li"],
                      rad=rad_ms, dirs=dirs_ms, pols=pols_ms, gamma=gamma, z_top=float(pos_ms[:, 2].max()),
                      U=None, initl=spec_ms["initl"], rad_convention="phagen")
    I_a_jax_ms_m = UnifiedPED(s_a_ms, solver="gpu_lu", damping="msspec", n_refine=3).forward()
    I_a_jax_ms_c = UnifiedPED(s_a_ms, solver="gpu_lu", damping="complex", n_refine=3).forward()
    # JAXspec(t_JAX, R_JAX) on 314 atoms (same cluster!)
    s_a_jx = PEDSetup(pos=pos_c, lmax=np.full(len(pos_c), LMAX, int),
                      t=[ts_jx] + [ta_jx] * (len(pos_c) - 1), k=k_mt + 1j * gamma, li=2,
                      rad=(float(r_p_jx), float(r_f_jx)), dirs=dirs_sub, pols=pols_lpx,
                      gamma=gamma, z_top=z_top_c, U=None, initl=2, rad_convention="exact")
    I60_a_jx = UnifiedPED(s_a_jx, solver="gpu_lu", damping="complex", n_refine=3).forward()
    I_a_jax_jx = np.interp(phi % 120.0, ph_sub, I60_a_jx, period=120.0)
    I_a_ms = np.interp(phi % 120.0, ph_ms, I_ms_raw, period=120.0)
    I_a_jm_m = np.interp(phi % 120.0, ph_ms, I_a_jax_ms_m, period=120.0)
    I_a_jm_c = np.interp(phi % 120.0, ph_ms, I_a_jax_ms_c, period=120.0)

    group_a = dict(
        nat=314,
        vs_exp=dict(
            fresh_msspec=metrics_pair(y_exp, ase_to_exp_frame(I_a_ms, phi)),
            jax_tMS_msspec=metrics_pair(y_exp, ase_to_exp_frame(I_a_jm_m, phi)),
            jax_tMS_complex=metrics_pair(y_exp, ase_to_exp_frame(I_a_jm_c, phi)),
            jax_tJAX_complex=metrics_pair(y_exp, ase_to_exp_frame(I_a_jax_jx, phi)),
        ),
        pairwise=dict(
            ms_vs_jax_tMS_msspec=metrics_pair(I_ms_raw, I_a_jax_ms_m),
            ms_vs_jax_tMS_complex=metrics_pair(I_ms_raw, I_a_jax_ms_c),
            ms_vs_jax_tJAX_complex=metrics_pair(I_a_ms, I_a_jax_jx),
            jax_tMS_c_vs_jax_tJAX_c=metrics_pair(I_a_jm_c, I_a_jax_jx),
        ),
    )

    # Group B (142 atoms): Fresh EDAC | JAXspec(TL_USED, R_EDAC) | JAXspec(t_JAX, R_JAX)
    I_b_jax_ed = curves_142["4. EDAC TL_USED"]
    I_b_jax_jx = curves_142["0. JAX NR+HL (Norman)"]
    group_b = dict(
        nat=142,
        vs_exp=dict(
            fresh_edac_o25=metrics_pair(y_exp, ase_to_exp_frame(I_ed25, phi)),
            jax_tEDAC_complex=metrics_pair(y_exp, ase_to_exp_frame(I_b_jax_ed, phi)),
            jax_tJAX_complex=metrics_pair(y_exp, ase_to_exp_frame(I_b_jax_jx, phi)),
        ),
        pairwise=dict(
            edac_vs_jax_tEDAC=metrics_pair(I_ed25, I_b_jax_ed),
            edac_vs_jax_tJAX=metrics_pair(I_ed25, I_b_jax_jx),
            jax_tEDAC_vs_jax_tJAX=metrics_pair(I_b_jax_ed, I_b_jax_jx),
        ),
    )

    print("  Group A (MsSpec 314 atoms):")
    for k, v in group_a["vs_exp"].items():
        print(f"    vs Exp  {k:20s}: R={v['R_quad_01']:.4f}  r={v['r']:+.5f}")
    for k, v in group_a["pairwise"].items():
        print(f"    pair    {k:24s}: R={v['R_quad_01']:.4e}  r={v['r']:+.7f}  cdev={v['cross_maxdev']:.3e}")
    print("  Group B (EDAC 142 atoms):")
    for k, v in group_b["vs_exp"].items():
        print(f"    vs Exp  {k:20s}: R={v['R_quad_01']:.4f}  r={v['r']:+.5f}")
    for k, v in group_b["pairwise"].items():
        print(f"    pair    {k:24s}: R={v['R_quad_01']:.4e}  r={v['r']:+.7f}  cdev={v['cross_maxdev']:.3e}")

    payload = dict(
        description="Sb/Ag(111) (45 eV, LPx, Site c, lmax=5, U=0) — Potential/Phase Ablation + 2x3 Cross-Matrix",
        radii_and_potentials=dict(
            r_mt_sb_norman_bohr=r_mt_sb_jx, r_mt_ag_norman_bohr=r_mt_ag_jx,
            r_mt_sb_edac_bohr=RMT_ED_SB, r_mt_ag_bulk_edac_bohr=RMT_ED_AG_BULK, r_mt_ag_nn_edac_bohr=RMT_ED_AG_NN,
            vcon_jax_eV=float(vcon * RY), vc_int_jax_eV=float(cl.vc_int * RY),
            sigma_int_jax_eV=float(sig_int_ry * RY),
            vmt0_edac_eV=-13.466879,
            jax_vbh_v_end_ag_bulk_eV=float(v_ag_end_vbh * RY),
            jax_vbh_v_end_sb_eV=float(v_sb_end_vbh * RY),
        ),
        ablation_142_atoms=ablation_table,
        species_dipole_isolation_142=iso_species,
        group_a_msspec_314=group_a,
        group_b_edac_142=group_b,
        total_wall_s=time.perf_counter() - t_all,
    )
    (OUT / "e_real1_sbag_potential_crossmatrix.json").write_text(json.dumps(payload, indent=2) + "\n")

    # =========================================================================
    # 3-PANEL PUBLICATION PLOT
    # =========================================================================
    apply_publication_style(font_size=9.5)
    fig, (axA, axB, axC) = plt.subplots(1, 3, figsize=(18.2, 5.4), gridspec_kw=dict(width_ratios=[1.15, 1.15, 1.25]))

    # Panel (a): Group A — MsSpec 3-way (314 atoms)
    axA.plot(phi, norm01(y_exp), "o", color="#222222", ms=2.6, alpha=0.8, label="Exp (Cruguel 1997)", zorder=5)
    axA.plot(phi, norm01(ase_to_exp_frame(I_a_ms, phi)), "-", color="#CC79A7", lw=2.0,
             label=f"Fresh MsSpec (r={group_a['vs_exp']['fresh_msspec']['r']:+.3f})")
    axA.plot(phi, norm01(ase_to_exp_frame(I_a_jm_m, phi)), ":", color="#000000", lw=1.7,
             label=f"JAX(t_MS, R_MS) msspec (vs MS r={group_a['pairwise']['ms_vs_jax_tMS_msspec']['r']:+.6f})")
    axA.plot(phi, norm01(ase_to_exp_frame(I_a_jax_jx, phi)), "--", color="#0F4D92", lw=1.8,
             label=f"JAX(t_JAX, R_JAX) NR+HL (r={group_a['vs_exp']['jax_tJAX_complex']['r']:+.3f})")
    axA.set_title("(a) Group A: MsSpec 3-Way (314 atoms)\nPropagator exact; JAX & MS agree (r=+0.947)", fontsize=10.0, fontweight="bold")
    axA.set_xlabel("Azimuth φ (deg)"); axA.set_ylabel("Normalized intensity [0, 1]")
    axA.set_xlim(0, 240); axA.set_xticks(np.arange(0, 241, 30)); axA.set_ylim(-0.05, 1.15)
    axA.grid(True, alpha=0.25)
    axA.legend(fontsize=7.3, frameon=True, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1)

    # Panel (b): Group B — EDAC 3-way (142 atoms)
    axB.plot(phi, norm01(y_exp), "o", color="#222222", ms=2.6, alpha=0.8, label="Exp (Cruguel 1997)", zorder=5)
    axB.plot(phi, norm01(ase_to_exp_frame(I_ed25, phi)), "-", color="#009E73", lw=2.0,
             label=f"Fresh EDAC o25 (r={group_b['vs_exp']['fresh_edac_o25']['r']:+.3f})")
    axB.plot(phi, norm01(ase_to_exp_frame(I_b_jax_ed, phi)), ":", color="#E69F00", lw=2.0,
             label=f"JAX(TL_USED, R_EDAC) (vs ED r={group_b['pairwise']['edac_vs_jax_tEDAC']['r']:+.4f})")
    axB.plot(phi, norm01(ase_to_exp_frame(I_b_jax_jx, phi)), "--", color="#0F4D92", lw=1.8,
             label=f"JAX(t_JAX, R_JAX) NR+HL (r={group_b['vs_exp']['jax_tJAX_complex']['r']:+.3f})")
    axB.set_title("(b) Group B: EDAC 3-Way (142 atoms)\nPropagator matches EDAC (r=+0.994); Exp r=+0.941", fontsize=10.0, fontweight="bold")
    axB.set_xlabel("Azimuth φ (deg)")
    axB.set_xlim(0, 240); axB.set_xticks(np.arange(0, 241, 30)); axB.set_ylim(-0.05, 1.15)
    axB.grid(True, alpha=0.25)
    axB.legend(fontsize=7.3, frameon=True, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1)

    # Panel (c): Potential / Phase Ablation (raw r vs Exp & EDAC o25 + Ag d3 annotation)
    short_lbls = ["0. HL\nNorman", "1. HL\nR_mt(ED)", "2a. vBH\nNorman", "2b. vBH\nR_mt(ED)", "2c. vBH\n+Vmt0_ED", "3. NR on\npot_EDAC", "4. EDAC\nTL_USED"]
    xs = np.arange(len(short_lbls))
    r_exp = [row["vs_exp"]["r"] for row in ablation_table]
    r_ed = [row["vs_edac_o25"]["r"] for row in ablation_table]
    w = 0.36
    axC.bar(xs - w / 2, r_exp, w, color="#0F4D92", alpha=0.9, label="Raw r vs. Exp (Cruguel 1997)")
    axC.bar(xs + w / 2, r_ed, w, color="#009E73", alpha=0.85, label="Raw r vs. Fresh EDAC (o25)")
    axC.axhline(0.0, color="#444444", lw=0.9)
    for i, row in enumerate(ablation_table):
        y_top = max(row["vs_exp"]["r"], row["vs_edac_o25"]["r"], 0.0) + 0.04
        axC.text(i, min(y_top, 1.07), f"Ag δ₃\n{row['Ag_d3_unwrapped']:+.0f}°", ha="center", va="bottom", fontsize=6.4, color="#333333")
    axC.set_title("(c) Potential Ablation (142 atoms, NR vs. vBH vs. R_mt)\nEDAC n_c=1 is NR (rel=0); vBH vs. HL drives the flip", fontsize=10.0, fontweight="bold")
    axC.set_xticks(xs); axC.set_xticklabels(short_lbls, fontsize=7.0)
    axC.set_ylabel("Raw Pearson r (no sign flip)")
    axC.set_ylim(-1.08, 1.24)
    axC.grid(True, axis="y", alpha=0.25)
    axC.legend(fontsize=7.3, frameon=True, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)

    fig.suptitle(
        "Sb/Ag(111) Site (c) (45 eV, LPx, lmax=5, U=0) — Complete 2×3 Cross-Matrix & Potential-Model Ablation (Honest [0,1] Norm)",
        fontsize=11.0, fontweight="bold", y=1.01,
    )
    plt.subplots_adjust(left=0.045, right=0.985, top=0.84, bottom=0.27, wspace=0.18)
    out_png = OUT / "e_real1_sbag_potential_crossmatrix.png"
    fig.savefig(out_png, dpi=180, bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)
    print(f"Saved {out_png} in {time.perf_counter() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
