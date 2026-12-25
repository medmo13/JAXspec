#!/usr/bin/env python3
"""Full 3-Site x 3-Code Sb/Ag(111) Audit + Layer-1 Exact JAX-MsSpec Bug Hunt.

Part 1 — Layer-1 Exact Bug Hunt on Site (c) (13.0 A, 45 eV, LPx, lmax=5, U=0):
  Feeds Fresh MsSpec's EXACT cluster.clu, tmatrix.tl, tmatrix.rad, k, imfp,
  dirs (35.18°), pols (thlum=-55° relative to 35.18°), and z_top into JAXspec
  under BOTH damping="msspec" and damping="complex". Flags any max_rel_err > 1e-4!
  Also isolates the exact causes of the R~0.102 standalone NR+HL vs MsSpec hedin gap.

Part 2 — Full 3-Site x 3-Code Fresh Runs (Sites a, b, c, 13.0 A, lmax=5, LPx):
  - Standalone JAXspec (NR+HL, rad_convention="exact"): U=0 and U=0.008 A^2
  - Fresh MsSpec (hedin_lundqvist_complex, linear_qOz): U=0
  - Fresh native EDAC (LPx, orders 1..15): T=0 K (U=0)
  Uses HONEST [0, 1] min-max normalization (I - min) / (max - min) on every curve
  (ZERO negative affine-fit artifacts!).

Saves:
  benchmarks/results/e_real1_sbag_3code_3site.json
  benchmarks/results/e_real1_sbag_3code_3site.png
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
from jaxspec.io.msspec import read_clu, read_rad, read_spec, read_tl  # noqa: E402
from jaxspec.observables.geometry import polarizations, theta_scan_eps_sets  # noqa: E402
from jaxspec.physics.atoms import solve_atom  # noqa: E402
from jaxspec.physics.phases import phase_shifts, radial_dipole_integrals, tl_from_delta  # noqa: E402
from jaxspec.physics.potential import BOHR, atomic_functions, build_cluster, interstitial_energy  # noqa: E402
from jaxspec.physics.xc import SigmaTable  # noqa: E402
from jaxspec.viz.plots import apply_publication_style  # noqa: E402

from benchmarks.bench_e_real1_sbag_forward import (  # noqa: E402
    CFG, E_INT, IMFP, KE_EV, LMAX, R_HEMI, RY, TH_EXT, TH_INT, THLUM_DEG, V0_EV,
    _make_rv, ase_to_exp_frame, build_sites, make_dirs_pols,
)

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "benchmarks" / "data" / "sbag111_sb4d_azimuthal_cruguel1997.txt"
CACHE = ROOT / ".cache" / "ref_codes" / "sbag111_13A"
OUT = ROOT / "benchmarks" / "results"
EDAC_BIN = ROOT / ".cache" / "ref_codes" / "edac" / "edac"
MSSPEC_PY = os.environ.get("MSSPEC_PYTHON", "python3")
MSSPEC_SRC = os.environ.get("MSSPEC_SRC", "")


def norm01(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, float)
    return (a - a.min()) / max(a.max() - a.min(), 1e-30)


def metrics01(ref_raw: np.ndarray, sim_raw: np.ndarray) -> dict:
    """Honest [0,1] min-max normalized metrics (zero negative affine-fit artifacts)."""
    a = norm01(ref_raw)
    b = norm01(sim_raw)
    rq = float(np.sum((a - b) ** 2) / max(np.sum(a**2 + b**2), 1e-30))
    rv = float(np.sum((a - b) ** 2) / max(np.sum((a - a.mean()) ** 2), 1e-30))
    rr = float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 1e-12 and np.std(b) > 1e-12 else 0.0
    return dict(R_quad_01=rq, R_var_01=rv, r=rr)


def load_msspec_exact(out_dir: Path):
    """Load exact MsSpec inputs using jaxspec.io.msspec (with proper np.conj on t_l, k, rad)."""
    clu = read_clu(out_dir / "output" / "cluster.clu")
    tl = read_tl(out_dir / "output" / "tmatrix.tl")
    rad = read_rad(out_dir / "output" / "tmatrix.rad")
    spec = read_spec(out_dir / "input" / "spec.dat")
    order = np.argsort(clu["proto"], kind="stable")
    pos = clu["pos"][order].astype(np.float64)
    proto = clu["proto"][order]
    lmax = tl["lmax"][proto]
    t_list = [tl["t"][p] for p in proto]

    ph_o, cs_o = [], []
    for ln in (out_dir / "output" / "results.dat").read_text().splitlines():
        tok = ln.split()
        if len(tok) == 6:
            try:
                if int(tok[0]) == -1:
                    ph_o.append(float(tok[2]))
                    cs_o.append(float(tok[5]))
            except ValueError:
                pass
    deg = 0.017453
    ph_deg = np.array(ph_o, dtype=float)
    ph = ph_deg * deg
    td = 35.18 * deg
    tld = td + spec["thlum"] * deg
    dirs = np.stack([np.sin(td) * np.cos(ph), np.sin(td) * np.sin(ph), np.full_like(ph, np.cos(td))], -1)
    light = np.stack([np.sin(tld) * np.cos(ph), np.sin(tld) * np.sin(ph), np.full_like(ph, np.cos(tld))], -1)
    pols = polarizations(light, spec["ipol"])
    return pos, lmax, t_list, tl["k"], rad, spec, dirs, pols, ph_deg, np.array(cs_o, dtype=float)


def shape_maxdev(ref_raw: np.ndarray, got_raw: np.ndarray) -> float:
    """Scale-invariant max relative deviation (same metric as test_01_jaxped_forward_vs_msspec)."""
    ratio = np.asarray(ref_raw, float) / np.asarray(got_raw, float)
    return float(np.max(np.abs(ratio / np.mean(ratio) - 1.0)))


def run_msspec_site_lpx(site_key: str, syms, pos: np.ndarray, phi: np.ndarray):
    out_dir = CACHE / f"msspec_lpx_{site_key}"
    if site_key == "c" and (CACHE / "msspec_lpx" / "msspec_lpx_out.npz").exists():
        out_dir = CACHE / "msspec_lpx"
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
print(f"MSSPEC_LPX_OK site_nat={len(syms)} wall={wall:.2f}s k_re={k_re}", flush=True)
"""
        (out_dir / "run_ms_lpx.py").write_text(script)
        print(f"[MsSpec LPx Site ({site_key})] starting nat={len(syms)} ...", flush=True)
        proc = subprocess.run([MSSPEC_PY, "run_ms_lpx.py"], cwd=out_dir,
                              env=dict(os.environ, PYTHONPATH=MSSPEC_SRC),
                              capture_output=True, text=True, timeout=600)
        if proc.returncode != 0:
            raise RuntimeError(f"MsSpec Site ({site_key}) FAILED (rc={proc.returncode}):\n{proc.stdout[-500:]}\n{proc.stderr[-500:]}")
        print(f"[MsSpec LPx Site ({site_key})] {proc.stdout.strip().splitlines()[-1]}", flush=True)
    res = np.load(npz_p)
    I_full = np.interp(phi % 120.0, res["phi"], res["I"], period=120.0)
    return dict(I=I_full, wall_s=float(res["wall_s"]), k_re=float(res["k_re"]), out_dir=out_dir)


def run_edac_site_lpx(site_key: str, syms, pos: np.ndarray, z_top: float, phi: np.ndarray):
    out_dir = CACHE / "edac"
    out_p = out_dir / (f"edac_LPx.out" if site_key == "c" else f"edac_{site_key}_LPx.out")
    wall = None
    if not out_p.exists():
        out_dir.mkdir(parents=True, exist_ok=True)
        lines = ["verbose off", "cluster surface on", f"cluster surface l(A) {z_top:.6f}"]
        for s, p in zip(syms, pos):
            lines.append(f"add cluster atom {s} l(A) {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}")
        lines += [
            f"cluster Rmax l(A) {R_HEMI + 0.5:.1f}", f"cluster natoms {len(syms)}",
            "emitters 1 l(A)", "  0.0 0.0 0.0 0", "initial state 4d",
            "polarization LPx", "movable cluster", f"beta {abs(THLUM_DEG):.1f}",
            f"emission energy E(eV) {KE_EV:.2f} {KE_EV:.2f} 1",
            f"emission angle theta {TH_EXT:.2f} {TH_EXT:.2f} 1",
            f"emission angle phi {phi[0]:.2f} {phi[-1]:.2f} {len(phi)}",
            f"V0 E(eV) {V0_EV:.2f}", "imfp inline", "1", "l(A)", f"{IMFP:.2f}",
            f"lmax {LMAX}", "iteration recursion", "orders 1 15", "muffin-tin",
            "emission angle window 0", f"scan pd {out_p.name}", "end",
        ]
        ms_name = f"sbag_{site_key}_LPx.ms"
        (out_dir / ms_name).write_text("\n".join(lines) + "\n")
        t0 = time.perf_counter()
        subprocess.run([str(EDAC_BIN), "-t", ms_name], cwd=out_dir, check=True, stdout=subprocess.DEVNULL, timeout=300)
        wall = time.perf_counter() - t0
        print(f"[EDAC LPx Site ({site_key})] nat={len(syms)} wall={wall:.2f}s", flush=True)
    vals, st = [], False
    for ln in out_p.read_text().splitlines():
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
    assert len(vals) == len(phi), f"EDAC Site ({site_key}): expected {len(phi)}, got {len(vals)}"
    return dict(I=np.array(vals, float), wall_s=wall)


def main():
    t_start = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    exp_dat = np.loadtxt(DATA)
    phi, y_exp = exp_dat[:, 0], exp_dat[:, 1]
    ph_sub = phi[:60]
    sites = build_sites()
    syms_c, pos_c, z_top_c = sites["c"]

    # =========================================================================
    # PART 1: LAYER-1 EXACT JAX-MsSpec BUG HUNT (Site c, 13.0 A, LPx, U = 0)
    # =========================================================================
    print("=== PART 1: LAYER-1 EXACT JAX-MsSpec BUG HUNT ===", flush=True)
    ms_c_calc = CACHE / "msspec_lpx" / "calc"
    pos_ms, lmax_ms, tl_ms, k_ms, rad_ms, spec_ms, dirs_ms, pols_ms_lpx, ph_ms, I_ms_raw = load_msspec_exact(ms_c_calc)
    gamma_ms = 1.0 / (2.0 * spec_ms["xlpm0"])
    z_top_ms = float(pos_ms[:, 2].max())
    k_re_ms = float(k_ms.real)

    bug_hunt = {}
    m_cx_l1 = None
    for damp in ("msspec", "complex"):
        s_l1 = PEDSetup(
            pos=pos_ms, lmax=lmax_ms, t=tl_ms,
            k=k_ms, li=spec_ms["li"], rad=rad_ms,
            dirs=dirs_ms, pols=pols_ms_lpx, gamma=gamma_ms, z_top=z_top_ms,
            U=None, initl=spec_ms["initl"], rad_convention="phagen",
        )
        m_l1 = UnifiedPED(s_l1, solver="gpu_lu", damping=damp, n_refine=3)
        t0 = time.perf_counter()
        I_jx_l1 = m_l1.forward()
        wall = time.perf_counter() - t0
        if damp == "complex":
            m_cx_l1 = m_l1
        cdev = shape_maxdev(I_ms_raw, I_jx_l1)
        m01 = metrics01(I_ms_raw, I_jx_l1)
        scale_ratio = float(np.mean(I_jx_l1) / np.mean(I_ms_raw))
        bug_hunt[damp] = dict(cross_maxdev=cdev, scale_ratio=scale_ratio, wall_s=wall, **m01)
        print(
            f"  [Layer-1 {damp:7s}] cross_maxdev={cdev:.3e} | scale={scale_ratio:.6e} "
            f"| R_quad_01={m01['R_quad_01']:.3e} | r={m01['r']:+.8f} | {wall:.1f}s",
            flush=True,
        )

    # Standalone-gap breakdown on Site (c): isolate (t_ms vs NR+HL), (k_re vs k_MT), (pol 35.18° vs 40°)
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

    p_cmp = m_cx_l1.params()
    # Swap ONLY t_l from MsSpec (complex HL) to JAXspec (real NR+HL):
    tl_jx_c = np.array([t_ag_nr if s == "Ag" else t_sb_nr for s in syms_c], dtype=complex)
    I_swap_t = m_cx_l1.forward(dict(p_cmp, t_re=jnp.asarray(tl_jx_c.real), t_im=jnp.asarray(tl_jx_c.imag)))
    # Swap ONLY Re(t_l) / keep real part of delta_l (remove Im(delta_l) absorption inside MT):
    d_ms_real = [0.5 * np.angle(1.0 + 2j * np.asarray(tp)) for tp in tl_ms]
    tl_ms_real_d = np.array([tl_from_delta(dd) for dd in d_ms_real], dtype=complex)
    I_swap_re_d = m_cx_l1.forward(dict(p_cmp, t_re=jnp.asarray(tl_ms_real_d.real), t_im=jnp.asarray(tl_ms_real_d.imag)))
    # Swap ONLY k_re from k_re_ms (3.9239) to k_MT (3.9387):
    I_swap_k = m_cx_l1.forward(dict(p_cmp, q=jnp.asarray(k_mt)))
    # Swap ONLY pols from 35.18° to 40.0°:
    _, pols_40 = make_dirs_pols(ph_ms, TH_INT, TH_EXT)
    I_swap_pol = m_cx_l1.forward(dict(p_cmp, pols=jnp.asarray(pols_40[:, :1, :])))
    # Swap ONLY rad from tmatrix.rad (phagen) to R_exact (via exact rad_convention):
    s_rad = PEDSetup(
        pos=pos_ms, lmax=lmax_ms, t=tl_ms,
        k=k_ms, li=spec_ms["li"], rad=(float(r_p), float(r_f)),
        dirs=dirs_ms, pols=pols_ms_lpx, gamma=gamma_ms, z_top=z_top_ms,
        U=None, initl=spec_ms["initl"], rad_convention="exact",
    )
    I_swap_rad = UnifiedPED(s_rad, solver="gpu_lu", damping="complex", n_refine=3).forward()

    gap_iso = dict(
        swap_only_t_to_NR_HL=metrics01(I_ms_raw, I_swap_t),
        swap_only_drop_Im_delta=metrics01(I_ms_raw, I_swap_re_d),
        swap_only_k_to_kMT=metrics01(I_ms_raw, I_swap_k),
        swap_only_pol_to_40deg=metrics01(I_ms_raw, I_swap_pol),
        swap_only_rad_to_Rexact=metrics01(I_ms_raw, I_swap_rad),
    )
    for k_iso, v_iso in gap_iso.items():
        print(f"  [Gap iso] {k_iso:26s}: R_quad_01={v_iso['R_quad_01']:.4f}, r={v_iso['r']:+.4f}", flush=True)

    # Check if Layer-1 msspec parity passed 1e-4!
    if bug_hunt["msspec"]["cross_maxdev"] > 1e-4:
        print(f"!!! ESCALATION: Layer-1 damping='msspec' cross_maxdev = {bug_hunt['msspec']['cross_maxdev']:.3e} > 1e-4 !!!", flush=True)

    # =========================================================================
    # PART 2: FULL 3-SITE x 3-CODE FRESH RUNS (Sites a, b, c, 13.0 A, LPx)
    # =========================================================================
    print("\n=== PART 2: FULL 3-SITE x 3-CODE FRESH RUNS (13 A, lmax=5, LPx) ===", flush=True)
    dirs_sub, pols_unpol = make_dirs_pols(ph_sub, TH_INT, TH_EXT)
    pols_lpx = pols_unpol[:, :1, :]

    results_sites = {}
    curves_ef = {}
    for sk in ("a", "b", "c"):
        syms, pos, z_top = sites[sk]
        is_ag = np.array([s == "Ag" for s in syms])
        tp_nr = np.array([t_ag_nr if a else t_sb_nr for a in is_ag], dtype=complex)
        u_008 = np.full(len(syms), 0.008, dtype=float); u_008[0] = 0.0

        # JAXspec standalone (U=0 and U=0.008)
        s_jx = PEDSetup(
            pos=pos, lmax=np.full(len(syms), LMAX, int),
            t=[t_ag_nr if a else t_sb_nr for a in is_ag],
            k=k_mt + 1j / (2.0 * IMFP), li=2, rad=(float(r_p), float(r_f)),
            dirs=dirs_sub, pols=pols_lpx, gamma=1.0 / (2.0 * IMFP), z_top=z_top,
            U=np.zeros(len(syms), dtype=float), initl=2, rad_convention="exact",
        )
        m_jx = UnifiedPED(s_jx, solver="gpu_lu", damping="complex")
        p0 = m_jx.params()
        t0 = time.perf_counter()
        I60_u0 = m_jx.forward(p0)
        w_u0 = time.perf_counter() - t0
        t0 = time.perf_counter()
        I60_u8 = m_jx.forward(dict(p0, U=jnp.asarray(u_008)))
        w_u8 = time.perf_counter() - t0
        jx_u0_ase = np.interp(phi % 120.0, ph_sub, I60_u0, period=120.0)
        jx_u8_ase = np.interp(phi % 120.0, ph_sub, I60_u8, period=120.0)

        # Fresh MsSpec (hedin, LPx, U=0)
        ms_res = run_msspec_site_lpx(sk, syms, pos, phi)
        ms_ase = ms_res["I"]

        # Fresh EDAC (LPx, orders 1..15, U=0)
        ed_res = run_edac_site_lpx(sk, syms, pos, z_top, phi)
        ed_ase = ed_res["I"]

        # Map all uniformly onto Cruguel 1997 frame (phi_ASE = 90 - phi_exp mod 120)
        jx0_ef = ase_to_exp_frame(jx_u0_ase, phi)
        jx8_ef = ase_to_exp_frame(jx_u8_ase, phi)
        ms_ef = ase_to_exp_frame(ms_ase, phi)
        ed_ef = ase_to_exp_frame(ed_ase, phi)
        curves_ef[sk] = dict(jx_u0=jx0_ef, jx_u8=jx8_ef, ms=ms_ef, ed=ed_ef)

        rec = dict(
            nat=len(syms), n=int(m_jx.n),
            timings_s=dict(jax_u0=w_u0, jax_u008=w_u8, msspec=ms_res["wall_s"], edac=ed_res["wall_s"]),
            k_re_msspec=ms_res["k_re"],
            vs_exp=dict(
                jax_u0=metrics01(y_exp, jx0_ef),
                jax_u008=metrics01(y_exp, jx8_ef),
                msspec_u0=metrics01(y_exp, ms_ef),
                edac_u0=metrics01(y_exp, ed_ef),
            ),
            pairwise=dict(
                jax_u0_vs_msspec=metrics01(ms_ase, jx_u0_ase),
                jax_u0_vs_edac=metrics01(ed_ase, jx_u0_ase),
                msspec_vs_edac=metrics01(ed_ase, ms_ase),
            ),
        )
        results_sites[sk] = rec
        print(
            f"[SITE ({sk}) nat={len(syms):3d}] vs Exp [0,1] R_quad/r: "
            f"JAX(U=0)={rec['vs_exp']['jax_u0']['R_quad_01']:.3f}/{rec['vs_exp']['jax_u0']['r']:+.3f} | "
            f"JAX(U=.008)={rec['vs_exp']['jax_u008']['R_quad_01']:.3f}/{rec['vs_exp']['jax_u008']['r']:+.3f} | "
            f"MsSpec={rec['vs_exp']['msspec_u0']['R_quad_01']:.3f}/{rec['vs_exp']['msspec_u0']['r']:+.3f} | "
            f"EDAC={rec['vs_exp']['edac_u0']['R_quad_01']:.3f}/{rec['vs_exp']['edac_u0']['r']:+.3f} | "
            f"pair JAX–MS r={rec['pairwise']['jax_u0_vs_msspec']['r']:+.3f}",
            flush=True,
        )

    payload = dict(
        description="Sb/Ag(111) (Cruguel 1997, 45 eV, LPx, 13 A, lmax=5) — Layer-1 Exact JAX-MsSpec Bug Hunt + Full 3-Site x 3-Code Comparison (honest [0,1] norm)",
        metrics_formula="y_01 = (I - min)/(max - min); R_quad_01 = sum((a-b)^2)/sum(a^2+b^2); R_var_01 = sum((a-b)^2)/sum((a-mean(a))^2)",
        layer1_bug_hunt_site_c=bug_hunt,
        standalone_gap_isolation_site_c=gap_iso,
        sites=results_sites,
        total_wall_s=time.perf_counter() - t_start,
    )
    (OUT / "e_real1_sbag_3code_3site.json").write_text(json.dumps(payload, indent=2) + "\n")

    # =========================================================================
    # PART 3: 3-PANEL PLOT (Honest [0, 1] normalization, zero negative clipping!)
    # =========================================================================
    apply_publication_style(font_size=9.8)
    fig, axes = plt.subplots(1, 3, figsize=(17.4, 5.4), sharey=True)
    titles = {
        "a": "(a) Site (a): fcc adatom",
        "b": "(b) Site (b): 2nd-layer sub.",
        "c": "(c) Site (c): surface sub. (exp. site)",
    }
    for ax, sk in zip(axes, ("a", "b", "c")):
        rs = results_sites[sk]["vs_exp"]
        c = curves_ef[sk]
        ax.plot(phi, norm01(y_exp), "o", color="#222222", ms=2.8, alpha=0.85, label="Exp (Cruguel 1997)", zorder=5)
        ax.plot(phi, norm01(c["jx_u8"]), "-", color="#0F4D92", lw=2.0,
                label=f"JAXspec NR+HL U=0.008 (R={rs['jax_u008']['R_quad_01']:.3f}, r={rs['jax_u008']['r']:+.3f})")
        ax.plot(phi, norm01(c["jx_u0"]), "--", color="#56B4E9", lw=1.6, alpha=0.9,
                label=f"JAXspec NR+HL U=0 (R={rs['jax_u0']['R_quad_01']:.3f}, r={rs['jax_u0']['r']:+.3f})")
        ax.plot(phi, norm01(c["ms"]), "--", color="#CC79A7", lw=1.8,
                label=f"Fresh MsSpec hedin U=0 (R={rs['msspec_u0']['R_quad_01']:.3f}, r={rs['msspec_u0']['r']:+.3f})")
        ax.plot(phi, norm01(c["ed"]), ":", color="#009E73", lw=2.1,
                label=f"Fresh EDAC LPx U=0 (R={rs['edac_u0']['R_quad_01']:.3f}, r={rs['edac_u0']['r']:+.3f})")
        ax.set_title(titles[sk] + f"\n(nat={results_sites[sk]['nat']}, JAX–MS r={results_sites[sk]['pairwise']['jax_u0_vs_msspec']['r']:+.3f})",
                     fontsize=10.0, fontweight="bold")
        ax.set_xlabel("Azimuth φ (deg)")
        ax.set_xlim(0, 240); ax.set_xticks(np.arange(0, 241, 30))
        ax.set_ylim(-0.05, 1.15)
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=7.3, frameon=True, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=1)
    axes[0].set_ylabel("Normalized intensity [0, 1]")

    l1_ms = bug_hunt["msspec"]["cross_maxdev"]
    l1_ms_r = bug_hunt["msspec"]["r"]
    l1_cx = bug_hunt["complex"]["cross_maxdev"]
    l1_cx_r = bug_hunt["complex"]["r"]
    fig.suptitle(
        f"Sb/Ag(111) (45 eV, LPx, 13 Å, lmax=5) — Full 3-Site × 3-Code Audit (Honest [0,1] Norm, Zero Fitting)\n"
        f"Layer-1 Exact JAX–MsSpec Site (c): damping='msspec' cross_maxdev={l1_ms:.2e} (r={l1_ms_r:+.7f}) | "
        f"damping='complex' cross_maxdev={l1_cx:.2e} (r={l1_cx_r:+.5f})",
        fontsize=10.6, fontweight="bold", y=1.02,
    )
    plt.subplots_adjust(left=0.045, right=0.985, top=0.82, bottom=0.29, wspace=0.08)
    out_png = OUT / "e_real1_sbag_3code_3site.png"
    fig.savefig(out_png, dpi=180, bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)
    print(f"Saved {out_png} in {time.perf_counter() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
