#!/usr/bin/env python3
"""Sprint 2C — Fresh 3-Code + FEFF6L Muffin-Tin Grounding (Zero Stale Outputs, Zero MSCD).

Every reference calculation is generated freshly inside gitignored .cache/ref_codes/:
  - MsSpec/Phagen (fresh): loaded from .cache/ref_codes/msspec/<case>/ (run_fresh_msspec.py)
  - EDAC (fresh, native internal muffin-tin von Barth-Hedin phases, NO Phagen tmatrix.tl!)
  - FEFF6L (fresh): complex delta_l(E) for Cu (500 & 200 eV), Ni (200 eV), Fe (200 eV), MgO (200 eV)
  - JAXspec (ONE clean curve): V_C + Re Sigma_HL, xalpha=0.0, exact complex h_l(k_tilde r), seed=0

Saves:
  benchmarks/results/bench_grounding_fresh.json
  benchmarks/results/bench_grounding_fresh.csv
  benchmarks/results/fresh_metals_3codes.png
  benchmarks/results/fresh_compounds_3codes.png
  benchmarks/results/fresh_phases_feff_summary.png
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
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.interpolate import CubicSpline  # noqa: E402

from jaxspec import PEDSetup, UnifiedPED
from jaxspec.io import read_clu, read_rad, read_tl, save_result_json
from jaxspec.observables.geometry import theta_scan_eps_sets
from jaxspec.observables.phd import poly_projector
from jaxspec.physics.atoms import solve_atom
from jaxspec.physics.phases import (
    phase_shifts,
    radial_dipole_integrals,
    tl_from_delta,
)
from jaxspec.physics.potential import (
    BOHR,
    AtomicFunctions,
    build_cluster,
    interstitial_energy,
)
from jaxspec.physics.xc import SigmaTable
from jaxspec.viz.plots import apply_publication_style

jax.config.update("jax_enable_x64", True)

RYDBERG_EV = 13.605693122994
ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "benchmarks" / "results"
MS_BASE = ROOT / ".cache" / "ref_codes" / "msspec"
EDAC_BASE = ROOT / ".cache" / "ref_codes" / "edac"
EDAC_BIN = EDAC_BASE / "edac"
FEFF_BIN = ROOT / ".cache" / "ref_codes" / "feff6l" / "feff6l"
FEFF_FRESH = ROOT / ".cache" / "ref_codes" / "feff"

ATOM_CFG = {
    "Cu": (29, "[Ar] 3d10 4s1"),
    "Al": (13, "[Ne] 3s2 3p1"),
    "Ag": (47, "[Kr] 4d10 5s1"),
    "Ni": (28, "[Ar] 3d8 4s2"),
    "Fe": (26, "[Ar] 3d6 4s2"),
    "Mg": (12, "[Ne] 3s2"),
    "O": (8, "1s2 2s2 2p4"),
    "Si": (14, "[Ne] 3s2 3p2"),
    "C": (6, "1s2 2s2 2p2"),
    "Ga": (31, "[Ar] 3d10 4s2 4p1"),
    "As": (33, "[Ar] 3d10 4s2 4p3"),
    "Sb": (51, "[Kr] 4d10 5s2 5p3"),
}

_ATOM_CACHE: dict[str, tuple[object, AtomicFunctions]] = {}


def get_atom(sym: str):
    if sym not in _ATOM_CACHE:
        Z, cfg = ATOM_CFG[sym]
        res = solve_atom(Z, cfg, n_int=2500, r_max=60.0)
        r, h = res.r, res.h
        rho = res.n_x / (4.0 * np.pi * r**3)
        q = h * (np.cumsum(res.n_x) - 0.5 * res.n_x)
        outer = h * (np.cumsum((res.n_x / r)[::-1])[::-1] - 0.5 * res.n_x / r)
        vc = 2.0 * (-Z / r + q / r + outer)
        _ATOM_CACHE[sym] = (res, AtomicFunctions(Z, r, rho, vc))
    return _ATOM_CACHE[sym]


def norm_chi(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    m = float(np.mean(x))
    return x / m - 1.0 if abs(m) > 1e-300 else x


def shape_r(a: np.ndarray, b: np.ndarray) -> float:
    an, bn = norm_chi(a), norm_chi(b)
    den = float(np.sum(an**2 + bn**2))
    return float(np.sum((an - bn) ** 2) / den) if den > 0 else 0.0


def shape_r_chi(ca: np.ndarray, cb: np.ndarray) -> float:
    den = float(np.sum(ca**2 + cb**2))
    return float(np.sum((ca - cb) ** 2) / den) if den > 0 else 0.0


def pearson_r(a: np.ndarray, b: np.ndarray) -> float:
    ca = np.asarray(a, float) - np.mean(a)
    cb = np.asarray(b, float) - np.mean(b)
    den = float(np.linalg.norm(ca) * np.linalg.norm(cb))
    return float(np.dot(ca, cb) / den) if den > 0 else 0.0


def unwrap_mod_pi(arr: np.ndarray, axis: int = 0) -> np.ndarray:
    return 0.5 * np.unwrap(2.0 * np.asarray(arr, dtype=float), axis=axis)


def align_mod_pi(delta: np.ndarray, ref: np.ndarray) -> np.ndarray:
    d = np.asarray(delta, dtype=float)
    r = np.asarray(ref, dtype=float)
    return d + np.pi * np.round((r - d) / np.pi)


def interp_complex(x, xp, fp):
    fp = np.asarray(fp)
    if fp.ndim == 1:
        return np.interp(x, xp, fp.real) + 1j * np.interp(x, xp, fp.imag)
    return np.array(
        [np.interp(x, xp, fp[:, j].real) + 1j * np.interp(x, xp, fp[:, j].imag) for j in range(fp.shape[1])]
    )


def _make_rv_spline(cl, i: int, E_ry: float, sigma: SigmaTable, xalpha: float = 0.0, n_r: int = 500):
    R_mt = float(cl.r_mt[i])
    rq = np.geomspace(1e-6, R_mt * 1.001, n_r)
    rv_vals = rq * cl.potential(i, rq, E_ry, sigma, xalpha=xalpha)
    spl = CubicSpline(np.log(rq), rv_vals)
    lo, hi = np.log(rq[0]), np.log(rq[-1])
    return lambda r: float(spl(float(np.clip(np.log(r), lo, hi))))


def build_standalone_mt(pos_ang: np.ndarray, syms: list[str], ke_ev: float, lmax: int, n_mc: int = 150_000, sigma_n: int = 240):
    Z = np.array([ATOM_CFG[s][0] for s in syms], dtype=float)
    funcs = [get_atom(s)[1] for s in syms]
    cl = build_cluster(pos_ang / BOHR, Z, funcs, n_mc=n_mc, seed=0)
    E_ry = ke_ev / RYDBERG_EV
    ef, vcon = interstitial_energy(cl, E_ry, xalpha=0.0)
    k_bohr = float(np.sqrt(max(E_ry - vcon, 1e-6)))
    k_ang = k_bohr / BOHR
    sigma = SigmaTable(E_ry, ef, n=sigma_n)
    deltas, t_list, rv_splines = [], [], []
    for i in range(len(syms)):
        rv_i = _make_rv_spline(cl, i, E_ry, sigma, xalpha=0.0)
        rv_splines.append(rv_i)
        dl = phase_shifts(rv_i, float(cl.r_mt[i]), E_ry, k_bohr, lmax, float(Z[i]))
        deltas.append(dl)
        t_list.append(tl_from_delta(dl))
    return cl, E_ry, ef, vcon, k_bohr, k_ang, deltas, t_list, rv_splines


def run_edac_polar_or_phi(
    name: str,
    syms: list[str],
    pos_ang: np.ndarray,
    level: str,
    ke_ev: float,
    lmax: int,
    mfp: float,
    th_spec: tuple[float, float, int],
    ph_spec: tuple[float, float, int],
    v0_ev: float = 0.0,
    beta_deg: float = -55.0,
    orders: tuple[int, int] = (1, 8),
    use_exact: bool = False,
):
    """Run fresh EDAC using EDAC's OWN native atomic muffin-tin potentials (von Barth-Hedin)."""
    run_dir = EDAC_BASE / f"fresh_{name}"
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    z_top = float(np.max(pos_ang[:, 2]))
    em = pos_ang[0]
    atom_lines = [f"add cluster atom {s} l(A) {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}" for s, p in zip(syms, pos_ang)]
    rmax = float(np.max(np.linalg.norm(pos_ang - em, axis=1))) + 2.0
    iter_line = "iteration exact" if use_exact else f"iteration recursion\norders {orders[0]} {orders[1]}"

    def _run_pol(pol_tag: str):
        inp = [
            "verbose off",
            "cluster surface off",
            f"cluster reference-point l(A) {em[0]:.6f} {em[1]:.6f} {em[2]:.6f}",
            f"cluster Rmax l(A) {rmax:.3f}",
            *atom_lines,
            f"cluster Rmax l(A) {rmax:.3f}",
            f"cluster natoms {len(syms)}",
            "emitters 1 l(A)",
            f"  {em[0]:.6f} {em[1]:.6f} {em[2]:.6f} 0",
            f"initial state {level}",
            f"polarization {pol_tag}",
            "movable cluster",
            f"beta {beta_deg:.2f}",
            f"emission energy E(eV) {ke_ev:.4f} {ke_ev:.4f} 1",
            f"emission angle theta {th_spec[0]:.2f} {th_spec[1]:.2f} {th_spec[2]}",
            f"emission angle phi {ph_spec[0]:.2f} {ph_spec[1]:.2f} {ph_spec[2]}",
            f"V0 E(eV) {v0_ev:.3f}",
            f"cluster surface l(A) {z_top:.6f}",
            f"imfp inline 1 l(A) {mfp:.4f}",
            f"lmax {lmax}",
            iter_line,
            "muffin-tin",
            "temperature 0 400",
            "emission angle window 0",
            f"scan pd out_{pol_tag}.dat",
            "end",
        ]
        ms_file = run_dir / f"in_{pol_tag}.ms"
        ms_file.write_text("\n".join(inp) + "\n")
        res = subprocess.run([str(EDAC_BIN), "-t", ms_file.name], cwd=run_dir, capture_output=True, text=True, timeout=180)
        out_file = run_dir / f"out_{pol_tag}.dat"
        if not out_file.exists():
            raise RuntimeError(f"EDAC failed for {name}/{pol_tag}: rc={res.returncode}\n{res.stdout}\n{res.stderr}")
        th, ph, inten = [], [], []
        started = False
        is_phi_scan = (th_spec[2] == 1 and ph_spec[2] > 1)
        for line in out_file.read_text().splitlines():
            if "--- scan PD" in line:
                started = True
                continue
            if started:
                toks = line.split()
                if len(toks) == 3:
                    try:
                        th.append(float(toks[0]))
                        ph.append(float(toks[1]))
                        inten.append(float(toks[2]))
                    except ValueError:
                        pass
                elif len(toks) == 2:
                    try:
                        v = float(toks[0])
                        inten.append(float(toks[1]))
                        if is_phi_scan:
                            th.append(th_spec[0])
                            ph.append(v)
                        else:
                            th.append(v)
                            ph.append(ph_spec[0])
                    except ValueError:
                        pass
        return np.array(th), np.array(ph), np.array(inten)

    t0 = time.perf_counter()
    th, ph, ix = _run_pol("LPx")
    _, _, iy = _run_pol("LPy")
    wall = time.perf_counter() - t0
    return th, ph, 0.5 * (ix + iy), wall


def run_edac_energy_scan(
    name: str,
    syms: list[str],
    pos_ang: np.ndarray,
    level: str,
    ke_grid: np.ndarray,
    lmax: int,
    mfp: float,
    beta_deg: float = -55.0,
):
    """Run fresh EDAC energy scan with EDAC's native muffin-tin potentials."""
    run_dir = EDAC_BASE / f"fresh_{name}"
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    z_top = float(np.max(pos_ang[:, 2]))
    em = pos_ang[0]
    atom_lines = [f"add cluster atom {s} l(A) {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}" for s, p in zip(syms, pos_ang)]
    rmax = float(np.max(np.linalg.norm(pos_ang - em, axis=1))) + 2.0

    def _run_pol(pol_tag: str):
        inp = [
            "verbose off",
            "cluster surface off",
            f"cluster reference-point l(A) {em[0]:.6f} {em[1]:.6f} {em[2]:.6f}",
            f"cluster Rmax l(A) {rmax:.3f}",
            *atom_lines,
            f"cluster Rmax l(A) {rmax:.3f}",
            f"cluster natoms {len(syms)}",
            "emitters 1 l(A)",
            f"  {em[0]:.6f} {em[1]:.6f} {em[2]:.6f} 0",
            f"initial state {level}",
            f"polarization {pol_tag}",
            "movable cluster",
            f"beta {beta_deg:.2f}",
            f"emission energy E(eV) {ke_grid[0]:.4f} {ke_grid[-1]:.4f} {len(ke_grid)}",
            "emission angle theta 0 0 1",
            "emission angle phi 0 0 1",
            "V0 E(eV) 0.0",
            f"cluster surface l(A) {z_top:.6f}",
            f"imfp inline 1 l(A) {mfp:.4f}",
            f"lmax {lmax}",
            "iteration recursion",
            "orders 1 8",
            "muffin-tin",
            "temperature 0 400",
            "emission angle window 0",
            f"scan pd out_{pol_tag}.dat",
            "end",
        ]
        ms_file = run_dir / f"in_{pol_tag}.ms"
        ms_file.write_text("\n".join(inp) + "\n")
        subprocess.run([str(EDAC_BIN), "-t", ms_file.name], cwd=run_dir, capture_output=True, text=True, timeout=240)
        out_file = run_dir / f"out_{pol_tag}.dat"
        ke_out, inten = [], []
        started = False
        for line in out_file.read_text().splitlines():
            if "--- scan PD" in line:
                started = True
                continue
            if started:
                toks = line.split()
                if len(toks) == 2:
                    try:
                        ke_out.append(float(toks[0]))
                        inten.append(float(toks[1]))
                    except ValueError:
                        pass
        return np.array(ke_out), np.array(inten)

    t0 = time.perf_counter()
    ke_out, ix = _run_pol("LPx")
    _, iy = _run_pol("LPy")
    return ke_out, 0.5 * (ix + iy), time.perf_counter() - t0


def run_fresh_feff6l(tag: str, syms: list[str], pos_ang: np.ndarray, hole: int = 1, target_pot: int = 1):
    """Run fresh FEFF6L inside .cache/ref_codes/feff/<tag>/ and parse phase<target_pot:02d>.dat."""
    rdir = FEFF_FRESH / tag
    if rdir.exists():
        shutil.rmtree(rdir)
    rdir.mkdir(parents=True, exist_ok=True)
    # Assign unique potentials: 0 = emitter, 1.. = unique element species
    unique_elems = []
    for s in syms[1:]:
        if s not in unique_elems:
            unique_elems.append(s)
    pot_lines = [f"  0  {ATOM_CFG[syms[0]][0]:2d}  {syms[0]}"]
    elem_to_ipot = {}
    for k, s in enumerate(unique_elems, start=1):
        pot_lines.append(f"  {k}  {ATOM_CFG[s][0]:2d}  {s}")
        elem_to_ipot[s] = k
    atom_lines = [f"  {pos_ang[0,0]:8.4f} {pos_ang[0,1]:8.4f} {pos_ang[0,2]:8.4f}  0"]
    for s, p in zip(syms[1:], pos_ang[1:]):
        atom_lines.append(f"  {p[0]:8.4f} {p[1]:8.4f} {p[2]:8.4f}  {elem_to_ipot[s]}")
    inp = [
        f"TITLE Fresh FEFF6L {tag}",
        "CONTROL 1 0 0 0",
        "PRINT   5 0 0 0",
        f"HOLE    {hole} 1.0",
        "POTENTIALS",
        *pot_lines,
        "ATOMS",
        *atom_lines,
        "END",
    ]
    (rdir / "feff.inp").write_text("\n".join(inp) + "\n")
    res = subprocess.run([str(FEFF_BIN)], cwd=rdir, capture_output=True, text=True, timeout=120)
    ph_file = rdir / f"phase{target_pot:02d}.dat"
    if not ph_file.exists():
        raise RuntimeError(f"FEFF6L failed for {tag}: rc={res.returncode}\n{res.stdout}\n{res.stderr}")
    lines = ph_file.read_text().splitlines()
    idx = next(i for i, l in enumerate(lines) if "unique pot" in l)
    _, lmax, _ = [int(x) for x in lines[idx].split()[:3]]
    i = idx + 1
    ks, deltas_all = [], []
    while i < len(lines):
        if "ie" in lines[i] and "energy" in lines[i]:
            i += 1
            if i >= len(lines):
                break
            toks = lines[i].split()
            p_bohr = complex(float(toks[4]), float(toks[5]))
            i += 1
            vals = []
            while len(vals) < 2 * (lmax + 1) and i < len(lines):
                vals.extend(float(x) for x in lines[i].split())
                i += 1
            deltas = np.array([complex(vals[2 * l], vals[2 * l + 1]) for l in range(lmax + 1)])
            ks.append(p_bohr.real / BOHR)
            deltas_all.append(deltas)
        else:
            i += 1
    ds = np.array(deltas_all)
    ds = unwrap_mod_pi(ds.real, axis=0) + 1j * ds.imag
    return np.array(ks), ds


def load_fresh_msspec_case(name: str):
    d = MS_BASE / name
    npz = np.load(d / "msspec_fresh.npz")
    prov = json.loads((d / "provenance.json").read_text())
    clu = read_clu(d / "calc" / "output" / "cluster.clu")
    tl_d = read_tl(d / "calc" / "output" / "tmatrix.tl")
    rad_path = d / "calc" / "output" / "tmatrix.rad"
    return npz, prov, clu, tl_d, rad_path


def run_polar_suite():
    cases = ["Cu_500eV", "Cu_200eV", "Ni_200eV", "Al_200eV", "Ag_200eV", "Fe_200eV", "MgO_200eV", "SiC_200eV", "GaAs_200eV"]
    rows = []
    curves = {}
    provenance = []
    phase_data = {}

    for name in cases:
        npz, prov_ms, clu, tl_d, rad_path = load_fresh_msspec_case(name)
        th = np.asarray(npz["theta"], dtype=float)
        I_ms = np.asarray(npz["cs"], dtype=float)
        pos = np.asarray(npz["pos"], dtype=float)
        syms = [str(s) for s in npz["syms"]]
        ke_ev = float(npz["ke"])
        lmax = int(npz["lmax"])
        mfp = float(npz["mfp"])
        level = str(npz["level"])

        # --- Layer 1: Matched-input check (fresh Phagen t_l + damping='msspec') ---
        order_clu = np.argsort(clu["proto"], kind="stable")
        pos_c = clu["pos"].astype(float)[order_clu]
        proto_c = clu["proto"][order_clu]
        tl_type = np.stack(tl_d["t"], axis=0)
        tl_atoms = [tl_type[p] for p in proto_c]
        k_phagen = float(tl_d["k"].real)
        kd, ep = theta_scan_eps_sets(th, 0.0, -55.0)
        z_top = float(pos_c[:, 2].max())
        s_l1 = PEDSetup(
            pos=pos_c, lmax=np.full(len(pos_c), lmax, int), t=tl_atoms,
            k=k_phagen + 1j * (0.5 / mfp), li=0, rad=(0.0, 1.0),
            dirs=kd, pols=ep, gamma=0.5 / mfp, z_top=z_top, U=None, initl=2,
        )
        I_l1 = UnifiedPED(s_l1, solver="lu", damping="msspec").forward()
        r_l1 = shape_r(I_l1, I_ms)

        # --- Layer 2A: Fresh JAXspec (ONE clean curve: V_C + Re Sigma_HL, xalpha=0.0, complex h_l) ---
        t0 = time.perf_counter()
        cl, E_ry, ef, vcon, k_bohr, k_ang, deltas, t_list, _ = build_standalone_mt(pos, syms, ke_ev, lmax)
        s_jax = PEDSetup(
            pos=pos, lmax=np.full(len(pos), lmax, int), t=t_list,
            k=k_ang + 1j * (0.5 / mfp), li=0, rad=(0.0, 1.0),
            dirs=kd, pols=ep, gamma=0.5 / mfp, z_top=float(pos[:, 2].max()), U=None, initl=2,
        )
        m_jax = UnifiedPED(s_jax, solver="lu")
        assert m_jax.damping == "complex"
        I_jax = m_jax.forward()
        t_jax = time.perf_counter() - t0

        # --- Layer 2B: Fresh EDAC (OWN native von Barth-Hedin muffin-tin potentials!) ---
        # Note: EDAC default beta=-55 gives same plane as MsSpec thlum=-55 for s-level
        th_ed, _, I_ed, t_ed = run_edac_polar_or_phi(
            name, syms, pos, level, ke_ev, lmax, mfp,
            th_spec=(float(th[0]), float(th[-1]), len(th)),
            ph_spec=(0.0, 0.0, 1),
            v0_ev=0.0, beta_deg=-55.0, orders=(1, 8),
        )
        I_ed_aligned = np.interp(th, th_ed, I_ed)

        r_jm = shape_r(I_jax, I_ms)
        c_jm = pearson_r(I_jax, I_ms)
        r_je = shape_r(I_jax, I_ed_aligned)
        c_je = pearson_r(I_jax, I_ed_aligned)
        r_em = shape_r(I_ed_aligned, I_ms)
        c_em = pearson_r(I_ed_aligned, I_ms)

        row = dict(
            case=name,
            category="metal" if name.split("_")[0] in ("Cu", "Al", "Ag", "Ni", "Fe") else ("oxide" if name.startswith("MgO") else "semiconductor"),
            natoms=len(syms),
            n=len(syms) * (lmax + 1) ** 2,
            lmax=lmax,
            ke_eV=ke_ev,
            k_jax_ang=k_ang,
            k_phagen_ang=k_phagen,
            dk_phagen_minus_jax=k_phagen - k_ang,
            vcon_jax_ry=float(vcon),
            L1_R_vs_msspec=r_l1,
            L2_R_jax_vs_msspec=r_jm,
            L2_r_jax_vs_msspec=c_jm,
            L2_R_jax_vs_edac=r_je,
            L2_r_jax_vs_edac=c_je,
            Peer_R_edac_vs_msspec=r_em,
            Peer_r_edac_vs_msspec=c_em,
            jax_s=t_jax,
            edac_s=t_ed,
        )
        rows.append(row)
        curves[name] = {
            "theta": th, "chi_jax": norm_chi(I_jax), "chi_ms": norm_chi(I_ms), "chi_ed": norm_chi(I_ed_aligned),
            "R_jm": r_jm, "r_jm": c_jm, "R_je": r_je, "r_je": c_je, "R_em": r_em, "r_em": c_em, "R_l1": r_l1,
        }
        provenance.extend([
            prov_ms,
            dict(
                case=name, code="JAXspec (fresh)", binary_path="jaxspec/ (UnifiedPED, solver='lu')",
                xc="V_C + Re Sigma_HL (xalpha=0.0)", V0_eV=0.0, k_Re_ang=k_ang, k_Im_ang=0.5 / mfp,
                imfp_ang=mfp, pol="unpolarized, thlum=-55 deg", n_atoms=len(syms), lmax=lmax,
                level=level, ke_eV=ke_ev, damping="complex (exact h_l)", phase_source="JAXspec standalone LDA+Mattheiss+HL",
            ),
            dict(
                case=name, code="EDAC (fresh)", binary_path=str(EDAC_BIN),
                xc="von Barth-Hedin (native EDAC muffin-tin)", V0_eV=0.0, k_Re_ang=float(np.sqrt(ke_ev / 3.80998)),
                k_Im_ang=0.5 / mfp, imfp_ang=mfp, pol="0.5*(LPx+LPy), movable cluster, beta=-55 deg",
                n_atoms=len(syms), lmax=lmax, level=level, ke_eV=ke_ev,
                phase_source="EDAC internal atomic muffin-tin (NO Phagen tmatrix.tl)",
            ),
        ])

        if name in ("Cu_500eV", "Cu_200eV", "Ni_200eV", "Fe_200eV", "MgO_200eV"):
            ph_delta = np.log(1.0 + 2j * tl_type) / 2j
            sc_idx = next(i for i in range(len(syms)) if i != 0 and (name != "MgO_200eV" or syms[i] == "O"))
            # Match prototype in cluster.clu
            sc_idx_c = next(i for i in range(len(proto_c)) if i != 0 and (name != "MgO_200eV" or str(clu["symbols"][order_clu[i]]) == "O"))
            phase_data[name] = {
                "sym": syms[sc_idx],
                "k_jax": k_ang,
                "k_phagen": k_phagen,
                "jax_delta": deltas[sc_idx][:5],
                "phagen_delta": ph_delta[proto_c[sc_idx_c]][:5].real,
                "syms": syms,
                "pos": pos,
                "ke_ev": ke_ev,
            }

        print(
            f"[{name:10s}] L1={r_l1:.2e} | k={k_ang:.3f}/{k_phagen:.3f} (dk={k_phagen-k_ang:+.3f}) | "
            f"JAX-MS R={r_jm:.4f} (r={c_jm:.4f}) | JAX-ED R={r_je:.4f} (r={c_je:.4f}) | "
            f"ED-MS R={r_em:.4f}",
            flush=True,
        )

    return rows, curves, provenance, phase_data


def run_fresh_feff_and_phases(phase_data: dict):
    """Run fresh FEFF6L on Cu (200 & 500 eV), Ni (200 eV), Fe (200 eV), MgO (200 eV) + Cu k-curve."""
    # Build Cu k-curve for JAXspec (100..550 eV)
    npz_cu, _, _, _, _ = load_fresh_msspec_case("Cu_200eV")
    pos_cu = np.asarray(npz_cu["pos"], float)
    syms_cu = [str(s) for s in npz_cu["syms"]]
    ks_feff_cu, ds_feff_cu = run_fresh_feff6l("Cu", syms_cu, pos_cu, hole=1, target_pot=1)

    ks_jax_cu, ds_jax_cu = [], []
    for ke in [100.0, 150.0, 200.0, 280.0, 380.0, 500.0]:
        _, _, _, _, _, k_ang, deltas, _, _ = build_standalone_mt(pos_cu, syms_cu, ke, 4, sigma_n=220)
        ks_jax_cu.append(k_ang)
        ds_jax_cu.append(deltas[1][:5])
    ks_jax_cu = np.array(ks_jax_cu)
    ds_jax_cu = unwrap_mod_pi(np.array(ds_jax_cu), axis=0)

    feff_map = {"Cu_200eV": (ks_feff_cu, ds_feff_cu[:, :5]), "Cu_500eV": (ks_feff_cu, ds_feff_cu[:, :5])}
    for name in ("Ni_200eV", "Fe_200eV", "MgO_200eV"):
        pd = phase_data[name]
        tpot = 2 if name == "MgO_200eV" else 1  # Mg=0, Mg=1? Check unique list: for MgO emitted Mg, first non-Mg in syms[1:] -> check!
        if name == "MgO_200eV":
            # Find index of O in unique elems after syms[0]
            uniq = []
            for s in pd["syms"][1:]:
                if s not in uniq:
                    uniq.append(s)
            tpot = uniq.index("O") + 1
        ks_f, ds_f = run_fresh_feff6l(name.split("_")[0], pd["syms"], pd["pos"], hole=1, target_pot=tpot)
        feff_map[name] = (ks_f, ds_f[:, :5])

    summary = {}
    for name in ("Cu_500eV", "Cu_200eV", "Ni_200eV", "Fe_200eV", "MgO_200eV"):
        pd = phase_data[name]
        ks_f, ds_f = feff_map[name]
        k0 = pd["k_jax"]
        d_f = interp_complex(k0, ks_f, ds_f).real
        d_j = align_mod_pi(pd["jax_delta"], d_f)
        d_p = align_mod_pi(pd["phagen_delta"], d_f)
        summary[name] = {
            "sym": pd["sym"],
            "k_jax": k0,
            "k_phagen": pd["k_phagen"],
            "jax_vs_feff_rmse_rad": float(np.sqrt(np.mean((d_j - d_f) ** 2))),
            "jax_vs_phagen_rmse_rad": float(np.sqrt(np.mean((d_j - d_p) ** 2))),
            "feff_vs_phagen_rmse_rad": float(np.sqrt(np.mean((d_f - d_p) ** 2))),
            "jax_delta_0_4": [float(x) for x in d_j],
            "feff_delta_0_4": [float(x) for x in d_f],
            "phagen_delta_0_4": [float(x) for x in d_p],
        }
        print(
            f"[Phase {name:9s} ({pd['sym']})] RMSE(rad): "
            f"JAX-FEFF={summary[name]['jax_vs_feff_rmse_rad']:.3f}, "
            f"JAX-Phagen={summary[name]['jax_vs_phagen_rmse_rad']:.3f}, "
            f"FEFF-Phagen={summary[name]['feff_vs_phagen_rmse_rad']:.3f}",
            flush=True,
        )

    return summary, (ks_jax_cu, ds_jax_cu, ks_feff_cu, ds_feff_cu[:, :5])


def run_fresh_phd_mgo():
    """Fresh O 1s energy-scan PhD on MgO(001) (15 atoms, 100..350 eV, 26 energies, poly-3 chi)."""
    name = "O1s_PhD_MgO"
    npz, prov_ms, _, _, _ = load_fresh_msspec_case(name)
    ke = np.asarray(npz["ke"], float)
    I_ms = np.asarray(npz["cs"], float)
    pos = np.asarray(npz["pos"], float)
    syms = [str(s) for s in npz["syms"]]
    lmax = int(npz["lmax"])
    mfp = float(npz["mfp"])

    # Fresh JAXspec standalone energy scan (V_C + Re Sigma_HL, complex h_l, 1s->p)
    # Build static MT cluster geometry once (same positions across all energies), update Sigma_HL(E) per energy
    t0 = time.perf_counter()
    Z_arr = np.array([ATOM_CFG[s][0] for s in syms], dtype=float)
    funcs = [get_atom(s)[1] for s in syms]
    cl_phd = build_cluster(pos / BOHR, Z_arr, funcs, n_mc=60_000, seed=0)
    I_jax = np.zeros(len(ke), dtype=float)
    kd, ep = theta_scan_eps_sets(np.array([0.0]), 0.0, -55.0)
    z_top = float(pos[:, 2].max())
    for i, e in enumerate(ke):
        E_ry = float(e) / RYDBERG_EV
        ef, vcon = interstitial_energy(cl_phd, E_ry, xalpha=0.0)
        k_bohr = float(np.sqrt(max(E_ry - vcon, 1e-6)))
        k_ang = k_bohr / BOHR
        sigma = SigmaTable(E_ry, ef, n=140)
        t_list = [
            tl_from_delta(phase_shifts(_make_rv_spline(cl_phd, j, E_ry, sigma, xalpha=0.0), float(cl_phd.r_mt[j]), E_ry, k_bohr, lmax, float(Z_arr[j])))
            for j in range(len(syms))
        ]
        s = PEDSetup(
            pos=pos, lmax=np.full(len(pos), lmax, int), t=t_list,
            k=k_ang + 1j * (0.5 / mfp), li=0, rad=(0.0, 1.0),
            dirs=kd, pols=ep, gamma=0.5 / mfp, z_top=z_top, U=None, initl=2,
        )
        I_jax[i] = float(UnifiedPED(s, solver="lu").forward()[0])
    t_jax = time.perf_counter() - t0

    # Fresh EDAC energy scan (native von Barth-Hedin phases)
    ke_ed, I_ed, t_ed = run_edac_energy_scan(name, syms, pos, "1s", ke, lmax, mfp)
    I_ed = np.interp(ke, ke_ed, I_ed)

    k_vec = np.sqrt(ke / 3.80998)
    Pm = poly_projector(k_vec, np.ones(len(k_vec), dtype=bool), deg=3)
    chi_ms = I_ms / (Pm @ I_ms) - 1.0
    chi_jax = I_jax / (Pm @ I_jax) - 1.0
    chi_ed = I_ed / (Pm @ I_ed) - 1.0

    r_jm, c_jm = shape_r_chi(chi_jax, chi_ms), pearson_r(chi_jax, chi_ms)
    r_je, c_je = shape_r_chi(chi_jax, chi_ed), pearson_r(chi_jax, chi_ed)
    r_em, c_em = shape_r_chi(chi_ed, chi_ms), pearson_r(chi_ed, chi_ms)

    row = dict(
        case=name, category="phd", natoms=len(syms), n=len(syms) * (lmax + 1) ** 2,
        lmax=lmax, ke_eV=float(ke.mean()), k_jax_ang="", k_phagen_ang="", dk_phagen_minus_jax="",
        vcon_jax_ry="", L1_R_vs_msspec="",
        L2_R_jax_vs_msspec=r_jm, L2_r_jax_vs_msspec=c_jm,
        L2_R_jax_vs_edac=r_je, L2_r_jax_vs_edac=c_je,
        Peer_R_edac_vs_msspec=r_em, Peer_r_edac_vs_msspec=c_em,
        jax_s=t_jax, edac_s=t_ed,
    )
    print(f"[{name:12s}] JAX-MS R={r_jm:.4f} (r={c_jm:.4f}) | JAX-ED R={r_je:.4f} (r={c_je:.4f}) | ED-MS R={r_em:.4f}", flush=True)
    return row, {"k": k_vec, "ke": ke, "chi_ms": chi_ms, "chi_jax": chi_jax, "chi_ed": chi_ed, "R_jm": r_jm, "r_jm": c_jm, "R_je": r_je, "r_je": c_je, "R_em": r_em}


def run_fresh_sbag_45ev():
    """Fresh low-energy dual-channel Sb/Ag(111) 4d at 45 eV across MsSpec, EDAC, and JAXspec."""
    name = "SbAg_45eV"
    npz, prov_ms, clu, tl_d, rad_path = load_fresh_msspec_case(name)
    phi = np.asarray(npz["phi"], float)
    th0 = float(npz["theta"])
    I_ms = np.asarray(npz["cs"], float)
    pos = np.asarray(npz["pos"], float)
    syms = [str(s) for s in npz["syms"]]
    ke_ev = float(npz["ke"])
    lmax = int(npz["lmax"])
    mfp = float(npz["mfp"])

    # Build azimuthal directions at theta = th0
    ph_r = np.radians(phi)
    th_r = np.full_like(ph_r, np.radians(th0))
    kd = np.stack([np.sin(th_r) * np.cos(ph_r), np.sin(th_r) * np.sin(ph_r), np.cos(th_r)], axis=-1)
    tl_r = th_r + np.radians(-55.0)
    ep1 = np.stack([np.cos(tl_r) * np.cos(ph_r), np.cos(tl_r) * np.sin(ph_r), -np.sin(tl_r)], axis=-1)
    ep2 = np.stack([-np.sin(ph_r), np.cos(ph_r), np.zeros_like(ph_r)], axis=-1)
    pols = np.stack([ep1, ep2], axis=1)

    # Layer 1: exact fresh Phagen inputs + damping="msspec"
    order_c = np.argsort(clu["proto"], kind="stable")
    pos_c = clu["pos"].astype(float)[order_c]
    proto_c = clu["proto"][order_c]
    tl_type = np.stack(tl_d["t"], axis=0)
    r_m, r_p = read_rad(rad_path)
    r_m, r_p = complex(r_m), complex(r_p)
    k_phagen = float(tl_d["k"].real)
    s_l1 = PEDSetup(
        pos=pos_c, lmax=np.full(len(pos_c), lmax, int), t=[tl_type[p] for p in proto_c],
        k=k_phagen + 1j * (0.5 / mfp), li=2, rad=(r_m, r_p),
        dirs=kd, pols=pols, gamma=0.5 / mfp, z_top=float(pos_c[:, 2].max()), U=None, initl=2,
    )
    I_l1 = UnifiedPED(s_l1, solver="lu", damping="msspec").forward()
    r_l1 = shape_r(I_l1, I_ms)

    # Layer 2A: Standalone JAXspec (V_C + Re Sigma_HL, complex h_l, standalone R_(4d->p,f))
    t0 = time.perf_counter()
    cl, E_ry, ef, vcon, k_bohr, k_ang, _, t_list, rv_splines = build_standalone_mt(pos, syms, ke_ev, lmax)
    sb_res, _ = get_atom("Sb")
    rad_tuple = radial_dipole_integrals(
        sb_res.r, sb_res.orbitals["4d"], rv_splines[0], float(cl.r_mt[0]), E_ry, k_bohr, 2, 51.0,
        energy_norm=True, include_phase=True,
    )
    s_jax = PEDSetup(
        pos=pos, lmax=np.full(len(pos), lmax, int), t=t_list,
        k=k_ang + 1j * (0.5 / mfp), li=2, rad=rad_tuple,
        dirs=kd, pols=pols, gamma=0.5 / mfp, z_top=float(pos[:, 2].max()), U=None, initl=2,
    )
    m_lu = UnifiedPED(s_jax, solver="lu")
    I_jax = m_lu.forward()
    m_gg = UnifiedPED(s_jax, solver="gmres_gpu", tol=1e-10, restart=60, maxiter=15)
    I_gg, info_gg = m_gg.forward_with_info()
    rel_gg = float(np.max(np.abs(I_gg - I_jax)) / np.max(np.abs(I_jax)))
    t_jax = time.perf_counter() - t0

    # Layer 2B: Fresh EDAC (native von Barth-Hedin phases)
    _, ph_ed, I_ed, t_ed = run_edac_polar_or_phi(
        name, syms, pos, "4d", ke_ev, lmax, mfp,
        th_spec=(th0, th0, 1), ph_spec=(float(phi[0]), float(phi[-1]), len(phi)),
        v0_ev=0.0, beta_deg=-55.0, orders=(1, 8),
    )
    I_ed = np.interp(phi, ph_ed, I_ed)

    r_jm, c_jm = shape_r(I_jax, I_ms), pearson_r(I_jax, I_ms)
    r_je, c_je = shape_r(I_jax, I_ed), pearson_r(I_jax, I_ed)
    r_em, c_em = shape_r(I_ed, I_ms), pearson_r(I_ed, I_ms)
    row = dict(
        case=name, category="low_e_dual", natoms=len(syms), n=m_lu.n, lmax=lmax, ke_eV=ke_ev,
        k_jax_ang=k_ang, k_phagen_ang=k_phagen, dk_phagen_minus_jax=k_phagen - k_ang,
        vcon_jax_ry=float(vcon), L1_R_vs_msspec=r_l1,
        L2_R_jax_vs_msspec=r_jm, L2_r_jax_vs_msspec=c_jm,
        L2_R_jax_vs_edac=r_je, L2_r_jax_vs_edac=c_je,
        Peer_R_edac_vs_msspec=r_em, Peer_r_edac_vs_msspec=c_em,
        jax_s=t_jax, edac_s=t_ed,
        gmres_gpu_rel=rel_gg, gmres_gpu_iters=info_gg["iters"], gmres_gpu_res=info_gg["max_rel_res"],
    )
    print(
        f"[{name:10s}] L1={r_l1:.2e} | JAX-MS R={r_jm:.4f} (r={c_jm:.4f}) | JAX-ED R={r_je:.4f} (r={c_je:.4f}) | "
        f"ED-MS R={r_em:.4f} | gmres_gpu rel={rel_gg:.2e} it={info_gg['iters']}",
        flush=True,
    )
    return row, {
        "phi": phi, "chi_ms": norm_chi(I_ms), "chi_jax": norm_chi(I_jax), "chi_ed": norm_chi(I_ed),
        "R_jm": r_jm, "r_jm": c_jm, "R_je": r_je, "r_je": c_je, "R_em": r_em,
        "gmres_iters": info_gg["iters"], "gmres_res": info_gg["max_rel_res"],
    }


def plot_fresh_metals(curves: dict):
    apply_publication_style()
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.6), constrained_layout=True)
    order = [
        ("Cu_500eV", "Cu(001) — 500 eV (l_max=14)"),
        ("Ni_200eV", "Ni(001) — 200 eV (l_max=12)"),
        ("Al_200eV", "Al(001) — 200 eV (l_max=12)"),
        ("Ag_200eV", "Ag(001) — 200 eV (l_max=12)"),
        ("Fe_200eV", "Fe(001) — 200 eV (l_max=12)"),
    ]
    for ax, (key, title) in zip(axes.flat[:5], order):
        c = curves[key]
        th = c["theta"]
        ax.plot(th, c["chi_ms"], color="#222222", lw=1.7, label="MsSpec (fresh)")
        ax.plot(th, c["chi_ed"], color="#D55E00", lw=1.4, ls="--", label="EDAC (fresh, native MT)")
        ax.plot(th, c["chi_jax"], color="#0072B2", lw=1.6, alpha=0.92, label="JAXspec (V_C+Σ_HL, cx h_l)")
        ax.set_title(title, fontsize=10.8, fontweight="bold", pad=6)
        ax.set_xlabel("Polar angle θ (deg)")
        ax.set_ylabel("Anisotropy χ(θ)")
        ax.set_xlim(0, 80)
        y_min, y_max = ax.get_ylim()
        ax.set_ylim(y_min, y_max + 0.36 * (y_max - y_min))
        badge = (
            f"JAX–MS: R={c['R_jm']:.3f} (r={c['r_jm']:.3f})\n"
            f"JAX–ED: R={c['R_je']:.3f} (r={c['r_je']:.3f})\n"
            f"ED–MS:  R={c['R_em']:.3f} (r={c['r_em']:.3f})"
        )
        ax.text(
            0.03, 0.96, badge, transform=ax.transAxes, va="top", ha="left", fontsize=7.8,
            bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#cccccc", alpha=0.93),
        )
        ax.grid(True, alpha=0.25)

    ax_leg = axes.flat[5]
    ax_leg.axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    ax_leg.legend(handles, labels, loc="upper left", frameon=True, fontsize=9.2, edgecolor="#cccccc")
    note = (
        "100% Fresh Independent Runs\n"
        "• Identical clusters, V₀ = 0, T = 0 K,\n"
        "  IMFP = 10 Å, unpol θ_light = −55°\n"
        "• JAXspec (ONE curve): V_C + Re Σ_HL,\n"
        "  xα = 0.0, exact complex h_l(k̃ r)\n"
        "• MsSpec: fresh Phagen (hedin) +\n"
        "  exact MI inversion\n"
        "• EDAC: fresh C++ build using OWN\n"
        "  von Barth–Hedin MT potentials\n"
        "  (NO Phagen tmatrix.tl fed in)"
    )
    ax_leg.text(
        0.02, 0.56, note, transform=ax_leg.transAxes, va="top", ha="left",
        fontsize=8.6, linespacing=1.45,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#f7f9fb", edgecolor="#cccccc"),
    )
    fig.suptitle(
        "Fresh 3-Code Metal Grounding: JAXspec vs MsSpec vs Native EDAC (Zero Stale Outputs)",
        fontsize=12.5, fontweight="bold",
    )
    out = OUT_DIR / "fresh_metals_3codes.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Saved {out}")


def plot_fresh_compounds(curves: dict, phd_c: dict, sbag_c: dict):
    apply_publication_style()
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.6), constrained_layout=True)

    for ax, (key, title) in zip(axes[0], [
        ("MgO_200eV", "MgO(001) Mg 2s — 200 eV"),
        ("SiC_200eV", "SiC(001) Si 2s — 200 eV"),
        ("GaAs_200eV", "GaAs(001) Ga 3s — 200 eV"),
    ]):
        c = curves[key]
        th = c["theta"]
        ax.plot(th, c["chi_ms"], color="#222222", lw=1.7, label="MsSpec (fresh)")
        ax.plot(th, c["chi_ed"], color="#D55E00", lw=1.4, ls="--", label="EDAC (fresh, native MT)")
        ax.plot(th, c["chi_jax"], color="#0072B2", lw=1.6, alpha=0.92, label="JAXspec (V_C+Σ_HL, cx h_l)")
        ax.set_title(title, fontsize=10.8, fontweight="bold", pad=6)
        ax.set_xlabel("Polar angle θ (deg)")
        ax.set_ylabel("Anisotropy χ(θ)")
        ax.set_xlim(0, 80)
        y_min, y_max = ax.get_ylim()
        ax.set_ylim(y_min, y_max + 0.34 * (y_max - y_min))
        ax.text(
            0.03, 0.96,
            f"JAX–MS: R={c['R_jm']:.3f} (r={c['r_jm']:.3f})\nJAX–ED: R={c['R_je']:.3f} (r={c['r_je']:.3f})\nED–MS:  R={c['R_em']:.3f}",
            transform=ax.transAxes, va="top", ha="left", fontsize=7.8,
            bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#cccccc", alpha=0.93),
        )
        ax.grid(True, alpha=0.25)

    # Bottom left: fresh O 1s PhD on MgO(001)
    ax = axes[1, 0]
    ax.plot(phd_c["k"], phd_c["chi_ms"], color="#222222", lw=1.7, label="MsSpec (fresh)")
    ax.plot(phd_c["k"], phd_c["chi_ed"], color="#D55E00", lw=1.4, ls="--", label="EDAC (fresh)")
    ax.plot(phd_c["k"], phd_c["chi_jax"], color="#0072B2", lw=1.6, alpha=0.92, label="JAXspec (fresh)")
    ax.set_title("O 1s PhD on MgO(001) (100–350 eV)", fontsize=10.6, fontweight="bold", pad=6)
    ax.set_xlabel("Wavevector k (Å⁻¹)")
    ax.set_ylabel("χ(k) (poly-3 bg)")
    y_min, y_max = ax.get_ylim()
    ax.set_ylim(y_min, y_max + 0.34 * (y_max - y_min))
    ax.text(
        0.03, 0.96,
        f"JAX–MS: R={phd_c['R_jm']:.3f} (r={phd_c['r_jm']:.3f})\nJAX–ED: R={phd_c['R_je']:.3f} (r={phd_c['r_je']:.3f})\nED–MS:  R={phd_c['R_em']:.3f}",
        transform=ax.transAxes, va="top", ha="left", fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#cccccc", alpha=0.93),
    )
    ax.grid(True, alpha=0.25)

    # Bottom middle: fresh Sb/Ag(111) 45 eV dual-channel
    ax = axes[1, 1]
    ax.plot(sbag_c["phi"], sbag_c["chi_ms"], color="#222222", lw=1.7, label="MsSpec (fresh)")
    ax.plot(sbag_c["phi"], sbag_c["chi_ed"], color="#D55E00", lw=1.4, ls="--", label="EDAC (fresh)")
    ax.plot(sbag_c["phi"], sbag_c["chi_jax"], color="#0072B2", lw=1.6, alpha=0.92, label="JAXspec (fresh)")
    ax.set_title("Sb/Ag(111) 4d — 45 eV (l_i=2)", fontsize=10.6, fontweight="bold", pad=6)
    ax.set_xlabel("Azimuth φ (deg)")
    ax.set_ylabel("Anisotropy χ(φ)")
    y_min, y_max = ax.get_ylim()
    ax.set_ylim(y_min, y_max + 0.36 * (y_max - y_min))
    ax.text(
        0.03, 0.96,
        f"JAX–MS: R={sbag_c['R_jm']:.3f} (r={sbag_c['r_jm']:.3f})\nJAX–ED: R={sbag_c['R_je']:.3f} (r={sbag_c['r_je']:.3f})\ngmres_gpu: {sbag_c['gmres_iters']} it, res={sbag_c['gmres_res']:.1e}",
        transform=ax.transAxes, va="top", ha="left", fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#cccccc", alpha=0.93),
    )
    ax.grid(True, alpha=0.25)

    # Bottom right: clean legend & scope note
    ax_leg = axes[1, 2]
    ax_leg.axis("off")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    ax_leg.legend(handles, labels, loc="upper left", frameon=True, fontsize=9.2, edgecolor="#cccccc")
    note = (
        "Fresh Compound / PhD / Low-E Notes\n"
        "• MgO, SiC, GaAs: 200 eV polar scans\n"
        "• O 1s PhD: 23-atom MgO(001), 26 E,\n"
        "  normal emission, poly-3 χ(k)\n"
        "• Sb/Ag(111) 45 eV: compact 12-atom\n"
        "  hollow cluster, l_i=2 (4d → p, f),\n"
        "  IMFP = 4.5 Å, standalone R_(4d→p,f)\n"
        "• All 3 codes computed fresh with\n"
        "  independent internal MT potentials"
    )
    ax_leg.text(
        0.02, 0.56, note, transform=ax_leg.transAxes, va="top", ha="left",
        fontsize=8.5, linespacing=1.45,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#f7f9fb", edgecolor="#cccccc"),
    )

    fig.suptitle(
        "Fresh 3-Code Grounding: Compounds, O 1s PhD & Low-Energy Dual-Channel Sb/Ag(111)",
        fontsize=12.5, fontweight="bold",
    )
    out = OUT_DIR / "fresh_compounds_3codes.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Saved {out}")


def plot_fresh_phases_summary(rows: list[dict], phase_summary: dict, cu_curve):
    apply_publication_style()
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.6), constrained_layout=True)

    # (a) Cu delta_l(k): JAXspec vs fresh FEFF6L (with fresh Phagen points at 200 & 500 eV)
    ax = axes[0, 0]
    ks_j, ds_j, ks_f, ds_f = cu_curve
    colors = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00"]
    m_f = (ks_f >= 4.5) & (ks_f <= 12.2)
    for l in range(5):
        ref = ds_f[:, l].real
        jax_al = align_mod_pi(ds_j[:, l], np.interp(ks_j, ks_f, ref))
        ax.plot(ks_f[m_f], ref[m_f], color=colors[l], lw=1.5, label=f"l={l}")
        ax.plot(ks_j, jax_al, color=colors[l], marker="o", ms=4.5, ls="none")
        for key in ("Cu_200eV", "Cu_500eV"):
            ps = phase_summary[key]
            val = float(align_mod_pi(ps["phagen_delta_0_4"][l], np.interp(ps["k_phagen"], ks_f, ref)))
            ax.plot(ps["k_phagen"], val, color=colors[l], marker="^", ms=5.8, markeredgecolor="#222222", markeredgewidth=0.5, ls="none")
    ax.set_title("(a) Cu δ_l(k): FEFF6L (—), JAXspec (●), Phagen (▲)", fontsize=10.2, fontweight="bold", pad=6)
    ax.set_xlabel("Wavevector k (Å⁻¹)")
    ax.set_ylabel("Re δ_l (rad)")
    ax.set_xlim(4.5, 12.2)
    ax.legend(ncol=5, loc="lower left", fontsize=8.0, frameon=True)
    ax.grid(True, alpha=0.25)

    # (b) Partial-wave delta_l (l=0..4) for Cu 500, Ni 200, Fe 200, O(MgO) 200
    ax = axes[0, 1]
    l_idx = np.arange(5)
    offsets = [("Cu_500eV", "Cu 500 eV", 0.0), ("Ni_200eV", "Ni 200 eV", 2.4), ("Fe_200eV", "Fe 200 eV", 4.8), ("MgO_200eV", "O (MgO) 200 eV", 7.2)]
    done = False
    for key, lbl, off in offsets:
        ps = phase_summary[key]
        ax.plot(l_idx, np.array(ps["feff_delta_0_4"]) + off, color="#222222", marker="s", ms=4.2, lw=1.2, label="FEFF6L (fresh)" if not done else None)
        ax.plot(l_idx, np.array(ps["jax_delta_0_4"]) + off, color="#0072B2", marker="o", ms=4.8, ls="none", label="JAXspec (V_C+Σ_HL)" if not done else None)
        ax.plot(l_idx, np.array(ps["phagen_delta_0_4"]) + off, color="#D55E00", marker="^", ms=4.8, ls="none", label="Phagen (fresh)" if not done else None)
        ax.text(4.15, ps["feff_delta_0_4"][-1] + off + 0.05, lbl, fontsize=7.6, fontweight="bold", va="center")
        done = True
    ax.set_title("(b) Partial-Wave δ_l (l = 0..4, branch-aligned)", fontsize=10.2, fontweight="bold", pad=6)
    ax.set_xlabel("Angular momentum l")
    ax.set_ylabel("Re δ_l + offset (rad)")
    ax.set_xticks(l_idx)
    ax.set_xlim(-0.25, 5.45)
    ax.set_ylim(-3.8, 10.3)
    ax.legend(loc="upper left", fontsize=7.6, ncol=2, frameon=True, framealpha=0.95)
    ax.grid(True, alpha=0.25)

    # (c) Two-Layer 3-Code R-factor summary across all 9 polar cases
    ax = axes[1, 0]
    polar = [r for r in rows if r["category"] in ("metal", "oxide", "semiconductor")]
    short = [r["case"].replace("_200eV", "").replace("_500eV", "\n500") for r in polar]
    x = np.arange(len(polar))
    w = 0.20
    ax.bar(x - 1.5 * w, [float(r["L1_R_vs_msspec"]) for r in polar], width=w, color="#009E73", label="L1: Matched vs MsSpec")
    ax.bar(x - 0.5 * w, [float(r["Peer_R_edac_vs_msspec"]) for r in polar], width=w, color="#777777", label="Peer: EDAC vs MsSpec")
    ax.bar(x + 0.5 * w, [float(r["L2_R_jax_vs_msspec"]) for r in polar], width=w, color="#0072B2", label="L2: JAXspec vs MsSpec")
    ax.bar(x + 1.5 * w, [float(r["L2_R_jax_vs_edac"]) for r in polar], width=w, color="#D55E00", label="L2: JAXspec vs EDAC")
    ax.set_yscale("log")
    ax.set_ylim(1e-9, 50.0)
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=8.0)
    ax.set_ylabel("Normalized R-factor (log scale)")
    ax.set_title("(c) Two-Layer Verification (Fresh 3-Code Suite)", fontsize=10.2, fontweight="bold", pad=6)
    ax.legend(loc="upper center", ncol=2, fontsize=7.2, frameon=True, framealpha=0.95)
    ax.grid(True, axis="y", alpha=0.25)

    # (d) k_Phagen - k_JAXspec diagnostic bar (proves fresh Phagen X-alpha shift on Cu/Ni!)
    ax = axes[1, 1]
    dks = [float(r["dk_phagen_minus_jax"]) for r in polar]
    cols = ["#D55E00" if abs(v) > 0.03 else "#0072B2" for v in dks]
    bars = ax.bar(x, dks, width=0.58, color=cols, edgecolor="#444444", lw=0.6)
    ax.axhline(0.0, color="#222222", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=8.0)
    ax.set_ylabel("k_Phagen − k_JAXspec (Å⁻¹)")
    ax.set_title("(d) Interstitial Momentum Audit (Fresh Phagen vs Pure HL)", fontsize=10.2, fontweight="bold", pad=6)
    ymin, ymax = ax.get_ylim()
    ax.set_ylim(min(ymin, -0.02), ymax + 0.025)
    for b, v in zip(bars, dks):
        ax.text(b.get_x() + b.get_width() / 2, v + (0.003 if v >= 0 else -0.008), f"{v:+.3f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=7.0)
    ax.grid(True, axis="y", alpha=0.25)

    fig.suptitle(
        "Fresh Phase Shifts (FEFF6L / Phagen / JAXspec) & 3-Code Verification Summary",
        fontsize=12.5, fontweight="bold",
    )
    out = OUT_DIR / "fresh_phases_feff_summary.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Saved {out}")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows, curves, provenance, phase_data = run_polar_suite()
    phase_summary, cu_curve = run_fresh_feff_and_phases(phase_data)
    phd_row, phd_c = run_fresh_phd_mgo()
    sbag_row, sbag_c = run_fresh_sbag_45ev()
    all_rows = rows + [phd_row, sbag_row]

    save_result_json(
        OUT_DIR / "bench_grounding_fresh.json",
        {
            "description": "Sprint 2C Fresh 3-Code + FEFF6L MT Grounding (Zero stale outputs, zero MSCD, ONE JAXspec curve)",
            "rows": all_rows,
            "phase_summary": phase_summary,
            "provenance": provenance,
        },
    )
    fieldnames = sorted({k for r in all_rows for k in r.keys()})
    with (OUT_DIR / "bench_grounding_fresh.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in all_rows:
            w.writerow(r)
    print(f"Saved {OUT_DIR / 'bench_grounding_fresh.json'} and .csv")

    plot_fresh_metals(curves)
    plot_fresh_compounds(curves, phd_c, sbag_c)
    plot_fresh_phases_summary(all_rows, phase_summary, cu_curve)


if __name__ == "__main__":
    main()
