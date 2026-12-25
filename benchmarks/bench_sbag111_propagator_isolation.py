#!/usr/bin/env python3
"""2-Panel Propagator Isolation Test on Sb/Ag(111) (45 eV, LPx, 13 A, Site c, lmax=5, U=0).

1. Panel (a): JAXspec(t_MS, R_MS, k_MS) vs Fresh MsSpec alone.
2. Panel (b): JAXspec(TL_USED_EDAC, R_EDAC, k_EDAC) vs Fresh EDAC alone (orders 1..25).

Also logs the exact 2-atom Sb-Ag +x dimer parity check (1s, lmax=1, V0=0, elastic)
and the EDAC `scan scatterer` vs `TL_USED` discovery.

Saves:
  benchmarks/results/e_real1_sbag_propagator_isolation.json
  benchmarks/results/e_real1_sbag_propagator_isolation.png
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
from jaxspec.io.msspec import read_clu, read_rad, read_spec, read_tl  # noqa: E402
from jaxspec.observables.geometry import polarizations, theta_scan_eps_sets  # noqa: E402
from jaxspec.observables.ped import PED  # noqa: E402
from jaxspec.viz.plots import apply_publication_style  # noqa: E402

from benchmarks.bench_e_real1_sbag_forward import (  # noqa: E402
    E_INT, IMFP, LMAX, TH_EXT, TH_INT, ase_to_exp_frame, build_sites, make_dirs_pols,
)

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "benchmarks" / "data" / "sbag111_sb4d_azimuthal_cruguel1997.txt"
CACHE = ROOT / ".cache" / "ref_codes" / "sbag111_13A"
OUT = ROOT / "benchmarks" / "results"
EDAC_DBG = CACHE / "edac_iso" / "edac_dbg"


def norm01(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, float)
    return (a - a.min()) / max(a.max() - a.min(), 1e-30)


def metrics_pair(ref_raw: np.ndarray, got_raw: np.ndarray) -> dict:
    a, b = norm01(ref_raw), norm01(got_raw)
    rq = float(np.sum((a - b) ** 2) / max(np.sum(a**2 + b**2), 1e-30))
    r = float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 1e-12 and np.std(b) > 1e-12 else 0.0
    ratio = np.asarray(ref_raw, float) / np.asarray(got_raw, float)
    cdev = float(np.max(np.abs(ratio / np.mean(ratio) - 1.0)))
    return dict(R_quad_01=rq, r=r, cross_maxdev=cdev, scale_ratio=float(np.mean(got_raw) / np.mean(ref_raw)))


def load_msspec_exact(calc_dir: Path):
    clu = read_clu(calc_dir / "output" / "cluster.clu")
    tl = read_tl(calc_dir / "output" / "tmatrix.tl")
    rad = read_rad(calc_dir / "output" / "tmatrix.rad")
    spec = read_spec(calc_dir / "input" / "spec.dat")
    order = np.argsort(clu["proto"], kind="stable")
    pos = clu["pos"][order].astype(np.float64)
    proto = clu["proto"][order]
    lmax = tl["lmax"][proto]
    t_list = [tl["t"][p] for p in proto]

    ph_o, cs_o = [], []
    for ln in (calc_dir / "output" / "results.dat").read_text().splitlines():
        tok = ln.split()
        if len(tok) == 6:
            try:
                if int(tok[0]) == -1:
                    ph_o.append(float(tok[2]))
                    cs_o.append(float(tok[5]))
            except ValueError:
                pass
    deg = 0.017453
    ph_deg = np.array(ph_o, float)
    ph = ph_deg * deg
    td = 35.18 * deg
    tld = td + spec["thlum"] * deg
    dirs = np.stack([np.sin(td) * np.cos(ph), np.sin(td) * np.sin(ph), np.full_like(ph, np.cos(td))], -1)
    light = np.stack([np.sin(tld) * np.cos(ph), np.sin(tld) * np.sin(ph), np.full_like(ph, np.cos(tld))], -1)
    pols = polarizations(light, spec["ipol"])
    return pos, lmax, t_list, tl["k"], rad, spec, dirs, pols, ph_deg, np.array(cs_o, float)


def load_edac_full_dump(dump_path: Path):
    """Parse ATOM_MAP, TL_USED (12 prototypes), and EXACT_RMAT from cached edac_dbg dump."""
    atom_proto, atom_pos = [], []
    tl_protos, cur = [], []
    rmat = {}
    for ln in dump_path.read_text().splitlines():
        if ln.startswith("ATOM_MAP "):
            tok = ln.split()
            atom_proto.append(int(tok[2]))
            atom_pos.append([float(tok[3]), float(tok[4]), float(tok[5])])
        elif ln.startswith("TL_USED "):
            l = int(ln.split()[1].split("=")[1])
            if l == 0 and cur:
                tl_protos.append(np.array(cur, complex))
                cur = []
            v = ln.split("(")[1].split(")")[0].split(",")
            cur.append(float(v[0]) + 1j * float(v[1]))
        elif ln.startswith("EXACT_RMAT "):
            tok = ln.split()
            l = int(tok[1].split("=")[1])
            rmat[l] = (float(tok[2].split("=")[1]), float(tok[3].split("=")[1]))
    if cur:
        tl_protos.append(np.array(cur, complex))
    return np.array(atom_pos, float), np.array(atom_proto, int), tl_protos, rmat


def check_2atom_dimer():
    """Verify exact 2-atom Sb-Ag +x dimer parity using EDAC internal TL_USED."""
    D = CACHE / "edac_iso"
    p = subprocess.run([str(EDAC_DBG), "-t", "ax_+x.ms"], cwd=D, check=True, capture_output=True, text=True)
    ed = np.array([
        float(ln.split()[1])
        for ln in (D / "ax_+x.out").read_text().splitlines()
        if len(ln.split()) == 2 and ln.split()[0] != "theta"
    ])
    tl_all, cur = [], []
    for ln in p.stderr.splitlines():
        if ln.startswith("TL_USED "):
            l = int(ln.split()[1].split("=")[1])
            if l == 0 and cur:
                tl_all.append(np.array(cur, complex))
                cur = []
            v = ln.split("(")[1].split(")")[0].split(",")
            cur.append(float(v[0]) + 1j * float(v[1]))
    if cur:
        tl_all.append(np.array(cur, complex))
    k0 = np.sqrt(56.0 / 3.80998212)
    th_grid = np.linspace(0, 60, 13)
    dirs, pols = theta_scan_eps_sets(th_grid, phi_deg=0.0, th_light_deg=-55.0)
    pos = np.array([[0.0, 0.0, 0.0], [2.88874, 0.0, 0.0]])
    s = PEDSetup(pos=pos, lmax=np.array([1, 1]), t=[tl_all[0], tl_all[1]], k=k0, li=0,
                 rad=(0.0, 1.0), dirs=dirs, pols=pols[:, :1, :], gamma=0.0, z_top=0.0,
                 initl=2, rad_convention="exact")
    I = PED(s, damping="complex").forward()[0]
    m = metrics_pair(ed, I)
    print(f"[2-atom dimer 1s lmax=1] cdev={m['cross_maxdev']:.3e} | r={m['r']:+.12f} | R_quad_01={m['R_quad_01']:.3e}", flush=True)
    return m


def main():
    t0_all = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    exp_dat = np.loadtxt(DATA)
    phi, y_exp = exp_dat[:, 0], exp_dat[:, 1]
    ph_sub = phi[:60]

    # Quick 2-atom dimer verification
    dimer_m = check_2atom_dimer()

    # =========================================================================
    # TEST 1: JAXspec(t_MS, R_MS, k_MS) vs Fresh MsSpec alone (Site c, 13 A)
    # =========================================================================
    print("\n=== TEST 1: JAXspec(t_MS, R_MS) vs Fresh MsSpec ===", flush=True)
    pos_ms, lmax_ms, tl_ms, k_ms, rad_ms, spec_ms, dirs_ms, pols_ms, ph_ms, I_ms = load_msspec_exact(
        CACHE / "msspec_lpx" / "calc"
    )
    gamma_ms = 1.0 / (2.0 * spec_ms["xlpm0"])
    z_top_ms = float(pos_ms[:, 2].max())
    t1_res, t1_curves = {}, {}
    for damp in ("msspec", "complex"):
        s = PEDSetup(pos=pos_ms, lmax=lmax_ms, t=tl_ms, k=k_ms, li=spec_ms["li"],
                     rad=rad_ms, dirs=dirs_ms, pols=pols_ms, gamma=gamma_ms, z_top=z_top_ms,
                     U=None, initl=spec_ms["initl"], rad_convention="phagen")
        ts = time.perf_counter()
        I_jx = UnifiedPED(s, solver="gpu_lu", damping=damp, n_refine=3).forward()
        wall = time.perf_counter() - ts
        m = metrics_pair(I_ms, I_jx)
        m["wall_s"] = wall
        t1_res[damp] = m
        t1_curves[damp] = I_jx
        print(f"  [Test 1 {damp:7s}] R_quad_01={m['R_quad_01']:.3e} | r={m['r']:+.8f} | cross_maxdev={m['cross_maxdev']:.3e} | {wall:.1f}s", flush=True)

    # =========================================================================
    # TEST 2: JAXspec(TL_USED_EDAC, R_EDAC, k_EDAC) vs Fresh EDAC alone (o25)
    # =========================================================================
    print("\n=== TEST 2: JAXspec(TL_USED_EDAC, R_EDAC) vs Fresh EDAC (o25) ===", flush=True)
    pos_ed, proto_ed, tl_ed_protos, rm_ed = load_edac_full_dump(CACHE / "edac_iso" / "site_c_full_dump.txt")
    # Also verify emitter is atom 0 at origin and compare positions against build_sites()["c"]
    assert len(pos_ed) == 142 and np.linalg.norm(pos_ed[0]) < 1e-6, f"Unexpected EDAC cluster: {len(pos_ed)}, {pos_ed[0]}"
    assert max(proto_ed) == len(tl_ed_protos) - 1, f"proto max {max(proto_ed)} != {len(tl_ed_protos)-1}"
    t_ed_list = [tl_ed_protos[int(p)] for p in proto_ed]
    t0_sb = t_ed_list[0]

    # Exact complex dipole elements from EDAC rmat_el_MT (rescaled by 1/sqrt(1+2i*t0) for rad_convention='exact')
    rp_c = rm_ed[1][0] * np.exp(1j * rm_ed[1][1])
    rf_c = rm_ed[3][0] * np.exp(1j * rm_ed[3][1])
    rad_ed = (rp_c / np.sqrt(1.0 + 2j * t0_sb[1]), rf_c / np.sqrt(1.0 + 2j * t0_sb[3]))

    # Load Fresh EDAC o25 and o15 outputs (ASE frame, phi = 0..240 deg)
    def _rd_ed(fn):
        return np.array([
            float(ln.split()[1])
            for ln in (CACHE / "edac" / fn).read_text().splitlines()
            if len(ln.split()) == 2 and ln.split()[0] != "phi"
        ], float)
    I_ed25 = _rd_ed("edac_LPx_o25.out")
    I_ed15 = _rd_ed("edac_LPx.out")

    dirs_sub, pols_unpol = make_dirs_pols(ph_sub, TH_INT, TH_EXT)
    pols_lpx = pols_unpol[:, :1, :]
    # EDAC uses au_eV = 27.2113834, a0_au = 0.529177208 -> E2K2 = au_eV * a0_au^2 / 2 = 3.80998208
    k_ed = np.sqrt(E_INT / (27.2113834 * 0.529177208**2 / 2.0)) + 1j / (2.0 * IMFP)
    z_top_ed = 0.2

    t2_res, t2_curves = {}, {}
    for damp in ("complex",):
        s_ed = PEDSetup(pos=pos_ed, lmax=np.full(len(pos_ed), LMAX, int), t=t_ed_list,
                        k=k_ed, li=2, rad=rad_ed, dirs=dirs_sub, pols=pols_lpx,
                        gamma=1.0 / (2.0 * IMFP), z_top=z_top_ed, U=None, initl=2,
                        rad_convention="exact")
        ts = time.perf_counter()
        I60 = UnifiedPED(s_ed, solver="gpu_lu", damping=damp, n_refine=3).forward()
        wall = time.perf_counter() - ts
        I121 = np.interp(phi % 120.0, ph_sub, I60, period=120.0)
        m25 = metrics_pair(I_ed25, I121)
        m15 = metrics_pair(I_ed15, I121)
        m_exp = metrics_pair(y_exp, ase_to_exp_frame(I121, phi))
        t2_res[damp] = dict(vs_edac_o25=m25, vs_edac_o15=m15, vs_exp=m_exp, wall_s=wall)
        t2_curves[damp] = I121
        print(
            f"  [Test 2 {damp:7s}] vs EDAC o25: R_quad_01={m25['R_quad_01']:.3e} | r={m25['r']:+.8f} | cdev={m25['cross_maxdev']:.3e} "
            f"| vs o15: r={m15['r']:+.6f} | vs Exp: R={m_exp['R_quad_01']:.4f} r={m_exp['r']:+.4f} | {wall:.1f}s",
            flush=True,
        )

    # Also log EDAC ps_0/ps_1 vs TL_USED mismatch
    def _ld_ps(nm):
        v = [float(x) for x in (CACHE / "edac" / nm).read_text().splitlines()[1].split()]
        return np.array([v[2 * i] + 1j * v[2 * i + 1] for i in range(len(v) // 2)])
    ps0_d = np.degrees(0.5 * np.angle(1.0 + 2j * _ld_ps("ps_0.dat")))
    ps1_d = np.degrees(0.5 * np.angle(1.0 + 2j * _ld_ps("ps_1.dat")))
    tl0_d = np.degrees(0.5 * np.angle(1.0 + 2j * tl_ed_protos[0]))
    tl1_d = np.degrees(0.5 * np.angle(1.0 + 2j * tl_ed_protos[1]))

    payload = dict(
        description="Sb/Ag(111) (45 eV, LPx, 13 A, Site c, lmax=5, U=0) — 2-Panel Propagator Isolation Test",
        dimer_1s_lmax1_check=dimer_m,
        test1_jax_vs_msspec=t1_res,
        test2_jax_vs_edac=t2_res,
        edac_extracted_rmat=dict(
            l1_rr=rm_ed[1][0], l1_ps_rad=rm_ed[1][1], l1_ps_deg=float(np.degrees(rm_ed[1][1])),
            l3_rr=rm_ed[3][0], l3_ps_rad=rm_ed[3][1], l3_ps_deg=float(np.degrees(rm_ed[3][1])),
        ),
        edac_n_atoms_kept=len(pos_ed),
        edac_n_atoms_input=314,
        edac_z_min_A=float(pos_ed[:, 2].min()),
        edac_n_prototypes=len(tl_ed_protos),
        edac_scan_scatterer_vs_tl_used_deg=dict(
            Sb_ps0_dat=ps0_d.tolist(), Sb_tl_used=tl0_d.tolist(),
            Ag_ps1_dat=ps1_d.tolist(), Ag_tl_used_proto1=tl1_d.tolist(),
        ),
        total_wall_s=time.perf_counter() - t0_all,
    )
    (OUT / "e_real1_sbag_propagator_isolation.json").write_text(json.dumps(payload, indent=2) + "\n")

    # =========================================================================
    # 2-PANEL PLOT (Honest [0, 1] min-max normalization)
    # =========================================================================
    apply_publication_style(font_size=10.0)
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(13.6, 5.2), sharey=True)

    # Panel (a): MsSpec
    ms_ef = ase_to_exp_frame(np.interp(phi % 120.0, ph_ms, I_ms, period=120.0), phi)
    jx_ms_ef = ase_to_exp_frame(np.interp(phi % 120.0, ph_ms, t1_curves["msspec"], period=120.0), phi)
    jx_cx_ef = ase_to_exp_frame(np.interp(phi % 120.0, ph_ms, t1_curves["complex"], period=120.0), phi)
    m1m, m1c = t1_res["msspec"], t1_res["complex"]
    axL.plot(phi, norm01(ms_ef), "o", color="#222222", ms=3.0, alpha=0.85, label="Fresh MsSpec (hedin, U=0)", zorder=5)
    axL.plot(phi, norm01(jx_ms_ef), "-", color="#0F4D92", lw=2.0,
             label=f"JAXspec(t_MS, R_MS) msspec (R={m1m['R_quad_01']:.2e}, r={m1m['r']:+.7f}, cdev={m1m['cross_maxdev']:.2e})")
    axL.plot(phi, norm01(jx_cx_ef), "--", color="#56B4E9", lw=1.7,
             label=f"JAXspec(t_MS, R_MS) complex (R={m1c['R_quad_01']:.2e}, r={m1c['r']:+.5f}, cdev={m1c['cross_maxdev']:.2e})")
    axL.set_title("(a) JAXspec(t_MS, R_MS) vs. Fresh MsSpec", fontsize=10.6, fontweight="bold")
    axL.set_xlabel("Azimuth φ (deg)")
    axL.set_ylabel("Normalized intensity [0, 1]")
    axL.set_xlim(0, 240); axL.set_xticks(np.arange(0, 241, 30)); axL.set_ylim(-0.05, 1.15)
    axL.grid(True, alpha=0.25)
    axL.legend(fontsize=7.6, frameon=True, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=1)

    # Panel (b): EDAC
    ed_ef = ase_to_exp_frame(I_ed25, phi)
    jx_ed_ef = ase_to_exp_frame(t2_curves["complex"], phi)
    m2 = t2_res["complex"]["vs_edac_o25"]
    axR.plot(phi, norm01(ed_ef), "o", color="#222222", ms=3.0, alpha=0.85, label="Fresh EDAC (o25, LPx, U=0)", zorder=5)
    axR.plot(phi, norm01(jx_ed_ef), "-", color="#009E73", lw=2.0,
             label=f"JAXspec(TL_USED, R_EDAC) complex (R={m2['R_quad_01']:.2e}, r={m2['r']:+.7f}, cdev={m2['cross_maxdev']:.2e})")
    axR.set_title(
        f"(b) JAXspec(TL_USED, R_EDAC) vs. Fresh EDAC\n"
        f"({len(pos_ed)}/314 atoms, {len(tl_ed_protos)} prototypes; R_p={rm_ed[1][0]:+.3f} e^{{i{np.degrees(rm_ed[1][1]):+.1f}°}}, "
        f"R_f={rm_ed[3][0]:+.3f} e^{{i{np.degrees(rm_ed[3][1]):+.1f}°}})",
        fontsize=10.2, fontweight="bold",
    )
    axR.set_xlabel("Azimuth φ (deg)")
    axR.set_xlim(0, 240); axR.set_xticks(np.arange(0, 241, 30))
    axR.grid(True, alpha=0.25)
    axR.legend(fontsize=7.6, frameon=True, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=1)

    fig.suptitle(
        "Sb/Ag(111) Site (c) (45 eV, LPx, 13 Å, lmax=5, U=0) — Exact Propagator Isolation Test\n"
        f"2-atom Sb–Ag +x dimer (1s, lmax=1): JAXspec vs. EDAC cdev={dimer_m['cross_maxdev']:.2e}, r={dimer_m['r']:+.10f}",
        fontsize=11.0, fontweight="bold", y=1.02,
    )
    plt.subplots_adjust(left=0.06, right=0.98, top=0.82, bottom=0.25, wspace=0.08)
    out_png = OUT / "e_real1_sbag_propagator_isolation.png"
    fig.savefig(out_png, dpi=180, bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)
    print(f"Saved {out_png} in {time.perf_counter() - t0_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
