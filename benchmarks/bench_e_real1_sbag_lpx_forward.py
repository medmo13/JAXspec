#!/usr/bin/env python3
"""Forward-only LPx synchrotron polarization check on Sb/Ag(111) (Sb 4d, 45 eV, Cruguel 1997).

Strictly ZERO optimization (Rule 8). Evaluates:
  1. Standalone NR+HL JAXspec (LPx, thlum=-55°, rad_convention='exact', k_MT=3.9387 A^-1,
     13.0 A hemispherical Ag(111), lmax=5, V0=11.0 eV, theta_int=35.18°, lambda=5.5 A):
     Sites (a), (b), (c) for BOTH U = 0.0 and U = 0.008 A^2.
  2. Matched C3 (EDAC Dirac+vBH phases, k_MT=3.9387 A^-1, LPx, U=0.0) for Sites (a), (b), (c).
  3. 3-Code Triangle on Site (c) under LPx:
     - Fresh MsSpec (hedin, linear_qOz, nat=314, U=0)
     - Fresh EDAC (LPx, cached edac_LPx.out, orders 1..15, U=0)
     - JAXspec NR+HL (LPx, U=0)
     - JAXspec C3 Dirac+vBH (LPx, U=0)

Saves:
  benchmarks/results/e_real1_sbag_lpx_forward.json
  benchmarks/results/e_real1_sbag_lpx_forward.png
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

from jaxspec import PEDSetup, UnifiedPED  # noqa: E402
from jaxspec.physics.atoms import solve_atom  # noqa: E402
from jaxspec.physics.phases import phase_shifts, radial_dipole_integrals, tl_from_delta  # noqa: E402
from jaxspec.physics.potential import BOHR, atomic_functions, build_cluster, interstitial_energy  # noqa: E402
from jaxspec.physics.xc import SigmaTable  # noqa: E402
from jaxspec.viz.plots import apply_publication_style  # noqa: E402

from benchmarks.bench_e_real1_sbag_forward import (  # noqa: E402
    CFG, E_INT, IMFP, KE_EV, LMAX, RY, TH_EXT, TH_INT, THLUM_DEG, V0_EV,
    _make_rv, ase_to_exp_frame, build_sites, linear_fit_r, make_dirs_pols,
)

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "benchmarks" / "data" / "sbag111_sb4d_azimuthal_cruguel1997.txt"
CACHE = ROOT / ".cache" / "ref_codes" / "sbag111_13A"
OUT = ROOT / "benchmarks" / "results"
MSSPEC_PY = os.environ.get("MSSPEC_PYTHON", "python3")
MSSPEC_SRC = os.environ.get("MSSPEC_SRC", "")


def load_edac_lpx(path: Path, expected: int) -> np.ndarray:
    vals, st = [], False
    for ln in path.read_text().splitlines():
        if "--- scan PD" in ln:
            st = True
            continue
        if st:
            t = ln.split()
            if len(t) == 2:
                try:
                    vals.append(float(t[1]))
                except ValueError:
                    pass
    assert len(vals) == expected, f"Expected {expected}, got {len(vals)}"
    return np.array(vals, float)


def run_fresh_msspec_lpx(syms, pos: np.ndarray, phi: np.ndarray, out_dir: Path):
    npz_p = out_dir / "msspec_lpx_out.npz"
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
with open("msspec_lpx.log", "w") as lf:
    fd = os.dup(1); os.dup2(lf.fileno(), 1)
    try:
        calc = MSSPEC(spectroscopy="PED", algorithm="inversion", folder="calc")
        calc.set_atoms(cl)
        calc.global_parameters.polarization = "linear_qOz"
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
np.savez("msspec_lpx_out.npz", phi=np.array(ph_o), I=np.array(cs_o), wall_s=wall, k_re=k_re)
print(f"MSSPEC_LPX_OK nat={len(syms)} npts={len(cs_o)} k_re={k_re} wall={wall:.2f}s", flush=True)
"""
        (out_dir / "run_ms_lpx.py").write_text(script)
        proc = subprocess.run([MSSPEC_PY, "run_ms_lpx.py"], cwd=out_dir,
                              env=dict(os.environ, PYTHONPATH=MSSPEC_SRC),
                              capture_output=True, text=True, timeout=300)
        if proc.returncode != 0:
            raise RuntimeError(f"MsSpec LPx failed:\n{proc.stdout[-500:]}\n{proc.stderr[-500:]}")
        print("[MsSpec LPx]", proc.stdout.strip().splitlines()[-1], flush=True)
    res = np.load(npz_p)
    I_full = np.interp(phi % 120.0, res["phi"], res["I"], period=120.0)
    return dict(I=I_full, wall_s=float(res["wall_s"]), k_re=float(res["k_re"]))


def main():
    t_start = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    exp_dat = np.loadtxt(DATA)
    phi, y_exp = exp_dat[:, 0], exp_dat[:, 1]
    ph_sub = phi[:60]

    sites = build_sites()
    syms_c, pos_c, z_top_c = sites["c"]

    # Standalone NR+HL phase shifts & R_exact
    sb_atom = solve_atom(*CFG["Sb"])
    fmap = {el: atomic_functions(z, c) for el, (z, c) in CFG.items()}
    kc6 = np.where(np.linalg.norm(pos_c, axis=1) <= 6.0)[0]
    oc6 = [0] + [int(i) for i in kc6 if i != 0]
    s6 = [syms_c[i] for i in oc6]; p6 = pos_c[oc6]
    cl = build_cluster(p6 / BOHR, np.array([CFG[s][0] for s in s6], float), [fmap[s] for s in s6],
                       n_mc=120_000, seed=0)
    E_ry = E_INT / RY
    ef, vcon = interstitial_energy(cl, E_ry, xalpha=0.0)
    kb = float(np.sqrt(max(E_ry - vcon, 1e-6)))
    k_mt = kb / BOHR
    sig = SigmaTable(E_ry, ef, n=220)
    rv_sb, rv_ag = _make_rv(cl, 0, E_ry, sig), _make_rv(cl, 1, E_ry, sig)
    d_sb = phase_shifts(rv_sb, float(cl.r_mt[0]), E_ry, kb, LMAX, 51.0)
    d_ag = phase_shifts(rv_ag, float(cl.r_mt[1]), E_ry, kb, LMAX, 47.0)
    t_sb_nr, t_ag_nr = tl_from_delta(d_sb), tl_from_delta(d_ag)
    r_p, r_f = radial_dipole_integrals(sb_atom.r, sb_atom.orbitals["4d"], rv_sb,
                                       float(cl.r_mt[0]), E_ry, kb, 2, 51.0)

    # Verified EDAC Dirac+vBH phases (ps_0 -> Z=51 Sb, ps_1 -> Z=47 Ag)
    ps0 = np.loadtxt(CACHE / "edac" / "ps_0.dat", skiprows=1)
    ps1 = np.loadtxt(CACHE / "edac" / "ps_1.dat", skiprows=1)
    z0 = int((CACHE / "edac" / "pot_0.dat").read_text().splitlines()[1].split()[1])
    t0_ed = ps0[0::2] + 1j * ps0[1::2]
    t1_ed = ps1[0::2] + 1j * ps1[1::2]
    t_sb_ed, t_ag_ed = (t0_ed, t1_ed) if z0 == 51 else (t1_ed, t0_ed)

    # LPx polarization (in-plane p-pol only!)
    dirs_sub, pols_unpol = make_dirs_pols(ph_sub, TH_INT, TH_EXT)
    pols_lpx = pols_unpol[:, :1, :]

    # Cached Fresh EDAC LPx (orders 1..15)
    I_ed_ase = load_edac_lpx(CACHE / "edac" / "edac_LPx.out", len(phi))
    ed_ef = ase_to_exp_frame(I_ed_ase, phi)

    # Run Fresh MsSpec (hedin, linear_qOz) on exact 13 A Site (c)
    ms_out = run_fresh_msspec_lpx(syms_c, pos_c, phi, CACHE / "msspec_lpx")
    I_ms_ase = ms_out["I"]
    ms_ef = ase_to_exp_frame(I_ms_ase, phi)

    # Evaluate Sites (a), (b), (c) — ONE gpu_lu compile per site, reusing for (NR U=0, NR U=0.008, C3 U=0)!
    res_table = {}
    curves_ase = {}
    for k in ("a", "b", "c"):
        syms, pos, z_top = sites[k]
        is_ag = np.array([s == "Ag" for s in syms])
        tp_nr = np.array([t_ag_nr if a else t_sb_nr for a in is_ag], dtype=complex)
        tp_ed = np.array([t_ag_ed if a else t_sb_ed for a in is_ag], dtype=complex)
        setup = PEDSetup(
            pos=pos, lmax=np.full(len(syms), LMAX, int),
            t=[t_ag_nr if a else t_sb_nr for a in is_ag],
            k=k_mt + 1j / (2.0 * IMFP), li=2, rad=(float(r_p), float(r_f)),
            dirs=dirs_sub, pols=pols_lpx, gamma=1.0 / (2.0 * IMFP), z_top=z_top,
            U=np.zeros(len(syms), dtype=float), initl=2, rad_convention="exact",
        )
        m = UnifiedPED(setup, solver="gpu_lu", damping="complex")
        p0 = m.params()
        u_008 = np.full(len(syms), 0.008, dtype=float); u_008[0] = 0.0
        res_table[k] = {"nat": len(syms), "n": int(m.n)}
        for cfg_name, tp, u_arr in [
            ("nr_u0", tp_nr, np.zeros(len(syms), dtype=float)),
            ("nr_u008", tp_nr, u_008),
            ("c3_dirac_u0", tp_ed, np.zeros(len(syms), dtype=float)),
        ]:
            t0 = time.perf_counter()
            p = dict(p0, t_re=jnp.asarray(tp.real), t_im=jnp.asarray(tp.imag), U=jnp.asarray(u_arr))
            I60 = m.forward(p)
            wall = time.perf_counter() - t0
            I_ase = np.interp(phi % 120.0, ph_sub, I60, period=120.0)
            I_ef = ase_to_exp_frame(I_ase, phi)
            Re, re, _ = linear_fit_r(I_ef, y_exp)
            res_table[k][cfg_name] = dict(R=Re, r=re, wall_s=wall)
            curves_ase[(k, cfg_name)] = I_ase
            print(f"[LPx Site ({k}) {cfg_name:12s}] nat={len(syms):3d} n={m.n:5d} wall={wall:5.1f}s | vs Exp: R={Re:.4f}, r={re:+.4f}", flush=True)

    # Full 3-Code Triangle on Site (c) under LPx (U = 0)
    jx_nr_ase = curves_ase[("c", "nr_u0")]
    jx_c3_ase = curves_ase[("c", "c3_dirac_u0")]
    jx_nr_ef = ase_to_exp_frame(jx_nr_ase, phi)
    jx_c3_ef = ase_to_exp_frame(jx_c3_ase, phi)

    def pair(a, b):
        R, r, _ = linear_fit_r(a, b)
        return dict(R=R, r=r)

    tri = dict(
        jax_nr_vs_exp=pair(jx_nr_ef, y_exp),
        jax_c3_vs_exp=pair(jx_c3_ef, y_exp),
        msspec_lpx_vs_exp=pair(ms_ef, y_exp),
        edac_lpx_vs_exp=pair(ed_ef, y_exp),
        jax_nr_vs_msspec=pair(jx_nr_ase, I_ms_ase),
        jax_nr_vs_edac=pair(jx_nr_ase, I_ed_ase),
        jax_c3_vs_edac=pair(jx_c3_ase, I_ed_ase),
        msspec_vs_edac=pair(I_ms_ase, I_ed_ase),
        k_re_msspec=ms_out["k_re"],
    )
    print("\n=== SITE (c) LPx 3-CODE TRIANGLE (U = 0, 13 A, lmax = 5) ===")
    for k, v in tri.items():
        if isinstance(v, dict):
            print(f"  {k:20s}: R={v['R']:.4f}, r={v['r']:+.4f}")

    # Verdict on Site (c) winning under standalone NR+HL LPx
    nr0 = {sk: res_table[sk]["nr_u0"]["R"] for sk in ("a", "b", "c")}
    nr8 = {sk: res_table[sk]["nr_u008"]["R"] for sk in ("a", "b", "c")}
    c30 = {sk: res_table[sk]["c3_dirac_u0"]["R"] for sk in ("a", "b", "c")}
    verdict = dict(
        winner_nr_u0=min(nr0, key=nr0.get),
        winner_nr_u008=min(nr8, key=nr8.get),
        winner_c3_u0=min(c30, key=c30.get),
    )
    print(f"[VERDICT] Winners (min R): NR+HL U=0 -> ({verdict['winner_nr_u0']}), NR+HL U=0.008 -> ({verdict['winner_nr_u008']}), C3 Dirac+vBH U=0 -> ({verdict['winner_c3_u0']})", flush=True)

    payload = dict(
        description="Sb/Ag(111) (Cruguel 1997, 45 eV) forward-only LPx synchrotron polarization check (ZERO optimization)",
        params=dict(
            KE_eV=KE_EV, V0_eV=V0_EV, E_int_eV=E_INT, theta_ext_deg=TH_EXT, theta_int_deg=TH_INT,
            imfp_A=IMFP, lmax=LMAX, thlum_deg=THLUM_DEG, pol="LPx (linear_qOz)",
            k_MT_Ainv=k_mt, k_re_msspec_Ainv=ms_out["k_re"], rad_convention="exact",
            R_exact_p=float(r_p), R_exact_f=float(r_f),
        ),
        sites=res_table,
        triangle_site_c_lpx=tri,
        verdict=verdict,
        total_wall_s=time.perf_counter() - t_start,
    )
    (OUT / "e_real1_sbag_lpx_forward.json").write_text(json.dumps(payload, indent=2) + "\n")

    # =========================================================================
    # FIGURE: 2 clean panels (Left: Sites a/b/c NR+HL LPx | Right: Site c LPx 3-code)
    # =========================================================================
    apply_publication_style(font_size=10.0)
    fig = plt.figure(figsize=(14.4, 5.7))
    gs = fig.add_gridspec(1, 2, wspace=0.18, left=0.05, right=0.985, top=0.83, bottom=0.17)

    axL = fig.add_subplot(gs[0, 0])
    axL.plot(phi, y_exp, "o", color="#222222", ms=3.2, alpha=0.85, label="Exp (Cruguel 1997, 45 eV)", zorder=5)
    s_cols = {"a": "#D55E00", "b": "#0072B2", "c": "#009E73"}
    s_lbls = {"a": "Site (a) fcc adatom", "b": "Site (b) 2nd-layer sub.", "c": "Site (c) surface sub."}
    for k in ("a", "b", "c"):
        sr = res_table[k]["nr_u008"]
        pred = linear_fit_r(ase_to_exp_frame(curves_ase[(k, "nr_u008")], phi), y_exp)[2]
        axL.plot(phi, pred, "-", color=s_cols[k], lw=2.1, alpha=0.92,
                 label=f"{s_lbls[k]} (R={sr['R']:.3f}, r={sr['r']:+.3f})")
    axL.set_title("(a) Standalone NR+HL LPx Sites (13 Å, U=0.008 Å²)", fontsize=10.4, fontweight="bold")
    axL.set_xlabel("Azimuth φ (deg)")
    axL.set_ylabel("Normalized intensity (a.u.)")
    axL.set_xlim(0, 240); axL.set_xticks(np.arange(0, 241, 30)); axL.set_ylim(-0.08, 1.25)
    axL.grid(True, alpha=0.25)
    axL.legend(fontsize=8.0, frameon=True, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2)

    axR = fig.add_subplot(gs[0, 1])
    axR.plot(phi, y_exp, "o", color="#222222", ms=3.2, alpha=0.85, label="Exp (Cruguel 1997, 45 eV)", zorder=5)
    for lbl, arr, col, ls, lw in [
        (f"JAXspec NR+HL (LPx) (R={tri['jax_nr_vs_exp']['R']:.3f}, r={tri['jax_nr_vs_exp']['r']:+.3f})", jx_nr_ef, "#0F4D92", "-", 2.1),
        (f"JAXspec C3 Dirac+vBH (LPx) (R={tri['jax_c3_vs_exp']['R']:.3f}, r={tri['jax_c3_vs_exp']['r']:+.3f})", jx_c3_ef, "#E69F00", "-", 2.0),
        (f"Fresh MsSpec hedin (LPx) (R={tri['msspec_lpx_vs_exp']['R']:.3f}, r={tri['msspec_lpx_vs_exp']['r']:+.3f})", ms_ef, "#CC79A7", "--", 2.0),
        (f"Fresh EDAC (LPx) (R={tri['edac_lpx_vs_exp']['R']:.3f}, r={tri['edac_lpx_vs_exp']['r']:+.3f})", ed_ef, "#009E73", ":", 2.2),
    ]:
        axR.plot(phi, linear_fit_r(arr, y_exp)[2], ls, color=col, lw=lw, label=lbl)
    axR.set_title("(b) Site (c) LPx 3-Code Overlay (13 Å, lmax=5, U=0)", fontsize=10.4, fontweight="bold")
    axR.set_xlabel("Azimuth φ (deg)")
    axR.set_xlim(0, 240); axR.set_xticks(np.arange(0, 241, 30)); axR.set_ylim(-0.08, 1.25)
    axR.tick_params(labelleft=False)
    axR.grid(True, alpha=0.25)
    axR.legend(fontsize=7.7, frameon=True, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2)

    fig.suptitle(
        f"Sb/Ag(111) Forward-Only LPx Check (45 eV, V₀=11 eV, θ_int=35.18°, λ=5.5 Å, Zero Fitting)\n"
        f"JAX(NR)–MsSpec(LPx): R={tri['jax_nr_vs_msspec']['R']:.3f}, r={tri['jax_nr_vs_msspec']['r']:+.3f} | "
        f"Winners: NR+HL U=0→({verdict['winner_nr_u0']}), U=0.008→({verdict['winner_nr_u008']}), C3 Dirac→({verdict['winner_c3_u0']})",
        fontsize=11.0, fontweight="bold", y=0.96,
    )
    out_png = OUT / "e_real1_sbag_lpx_forward.png"
    fig.savefig(out_png, dpi=180, bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)
    print(f"Saved {out_png} in {time.perf_counter() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
