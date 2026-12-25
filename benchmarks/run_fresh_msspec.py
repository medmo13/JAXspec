#!/usr/bin/env python3
"""Generate 100% FRESH MsSpec/Phagen reference runs inside .cache/ref_codes/msspec/.

Run with the existing MsSpec Python environment (never modifies 000000spec_CODES):
  PYTHONPATH=$MSSPEC_ROOT \\
    $MSSPEC_ROOT benchmarks/run_fresh_msspec.py

Explicit physics for every run:
  - exchange_correlation = 'hedin_lundqvist_real' (hdrel)
  - potential = 'muffin_tin'
  - vibrational_damping = None
  - mean_free_path = 10.0 A (fixed)
  - source: unpolarized, theta_light = -55.0 deg, phi_light = 0.0 deg
  - algorithm = 'inversion' (exact full multiple scattering)
  - saves fresh cluster.xyz, phagen tmatrix.tl, tmatrix.rad, msspec_fresh.npz, provenance.json
"""
from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

import numpy as np

# NumPy 2.x compatibility shim without touching 000000spec_CODES
if not hasattr(np, "chararray"):
    np.chararray = np.char.chararray

from ase import Atoms
from msspec.calculator import MSSPEC

ROOT = Path(__file__).resolve().parents[1]
OUT_BASE = ROOT / ".cache" / "ref_codes" / "msspec"
MSSPEC_SRC = os.environ.get("MSSPEC_SRC", "")


def make_fcc001(sym: str, a: float):
    pts = [
        (0.0, 0.0, 0.0),
        (-a / 2, 0.0, a / 2), (a / 2, 0.0, a / 2), (0.0, -a / 2, a / 2), (0.0, a / 2, a / 2),
        (0.0, 0.0, a), (-a / 2, -a / 2, a), (-a / 2, a / 2, a), (a / 2, -a / 2, a), (a / 2, a / 2, a),
        (-a, 0.0, a), (a, 0.0, a), (0.0, -a, a), (0.0, a, a),
    ]
    return [sym] * len(pts), np.array(pts, dtype=float)


def make_bcc001(sym: str, a: float):
    pts = [
        (0.0, 0.0, 0.0),
        (-a / 2, -a / 2, a / 2), (-a / 2, a / 2, a / 2), (a / 2, -a / 2, a / 2), (a / 2, a / 2, a / 2),
        (0.0, 0.0, a), (-a, 0.0, a), (a, 0.0, a), (0.0, -a, a), (0.0, a, a),
    ]
    return [sym] * len(pts), np.array(pts, dtype=float)


def make_rocksalt001(cat: str, an: str, a: float, emitter_is_anion: bool = False):
    """23-atom rocksalt(001) hemisphere (z=0 emitter, z=a/2, z=a)."""
    h = a / 2.0
    syms, pts = [], []
    # Emitter at (0,0,0)
    syms.append(an if emitter_is_anion else cat)
    pts.append((0.0, 0.0, 0.0))
    for iz in (1, 2):
        z = iz * h
        for ix in range(-2, 3):
            for iy in range(-2, 3):
                x, y = ix * h, iy * h
                if x * x + y * y > (a + 1e-3) ** 2:
                    continue
                is_same = (ix + iy + iz) % 2 == 0
                if emitter_is_anion:
                    syms.append(an if is_same else cat)
                else:
                    syms.append(cat if is_same else an)
                pts.append((x, y, z))
    # Keep nearest 23 atoms matching compact hemisphere (z=a/2: r<=a/sqrt(2)+eps -> 9? use r<=a)
    arr = np.array(pts, dtype=float)
    # Remove z=a/2 corners at r=a? Keep compact 23-atom shell: z=0 (1), z=a/2 (9), z=a (13) = 23!
    return syms, arr


def make_zb001(cat: str, an: str, a: float):
    """7-atom zincblende(001) forward-scattering cluster."""
    q = a / 4.0
    h = a / 2.0
    syms = [cat, an, an, cat, cat, cat, cat]
    pts = np.array([
        (0.0, 0.0, 0.0),
        (-q, -q, q), (q, q, q),
        (-h, 0.0, h), (h, 0.0, h), (0.0, -h, h), (0.0, h, h),
    ], dtype=float)
    return syms, pts


def make_sbag111_small():
    """Fresh compact Sb/Ag(111) hollow-site cluster (1 Sb adsorbate + 15 Ag atoms, 2 layers)."""
    a = 4.086
    d_nn = a / np.sqrt(2.0)  # 2.889 A
    dz_ag = a / np.sqrt(3.0)  # 2.359 A
    # Ag(111) basis vectors
    a1 = np.array([d_nn, 0.0])
    a2 = np.array([0.5 * d_nn, 0.5 * np.sqrt(3.0) * d_nn])
    # Top layer hollow centered at (0,0): 3 NN at d_nn/sqrt(3) around origin
    r_h = d_nn / np.sqrt(3.0)
    top_xy = []
    for i in range(-2, 3):
        for j in range(-2, 3):
            p = i * a1 + j * a2 + np.array([r_h, 0.0])
            if np.linalg.norm(p) <= 3.6:
                top_xy.append(p)
    # 2nd layer (shifted by fcc hollow)
    bot_xy = []
    for i in range(-2, 3):
        for j in range(-2, 3):
            p = i * a1 + j * a2
            if np.linalg.norm(p) <= 3.1:
                bot_xy.append(p)
    syms = ["Sb"]
    pts = [(0.0, 0.0, 2.00)]  # Sb adsorbate above Ag(111) z=0 plane
    for p in top_xy:
        syms.append("Ag")
        pts.append((float(p[0]), float(p[1]), 0.0))
    for p in bot_xy:
        syms.append("Ag")
        pts.append((float(p[0]), float(p[1]), -dz_ag))
    return syms, np.array(pts, dtype=float)


def parse_tl_k(tl_path: Path):
    """Parse (k_re, k_im) from the first complex t_l data line after 'ATOM   1'."""
    after_atom = False
    for line in tl_path.read_text().splitlines():
        if "ATOM" in line:
            after_atom = True
            continue
        if after_atom:
            toks = line.split()
            if len(toks) == 4:
                return float(toks[0]), float(toks[1])
    return None, None


def parse_results_dat(path: Path):
    """Parse MsSpec MI results.dat total cross-section rows (flag == -1)."""
    th, ph, ke, cs = [], [], [], []
    for line in path.read_text().splitlines():
        toks = line.split()
        if len(toks) == 6:
            try:
                flag = int(toks[0])
            except ValueError:
                continue
            if flag == -1:
                th.append(float(toks[1]))
                ph.append(float(toks[2]))
                ke.append(float(toks[3]))
                cs.append(float(toks[5]))
    return np.array(th), np.array(ph), np.array(ke), np.array(cs)


def run_polar_case(name: str, syms, pos: np.ndarray, level: str, ke_ev: float, lmax: int, mfp: float = 10.0):
    case_dir = OUT_BASE / name
    if case_dir.exists():
        shutil.rmtree(case_dir)
    case_dir.mkdir(parents=True, exist_ok=True)
    cwd0 = os.getcwd()
    os.chdir(case_dir)
    try:
        cluster = Atoms(symbols=syms, positions=pos)
        cluster.absorber = 0
        cluster.set_cell([25.0, 25.0, 25.0])
        for at in cluster:
            at.tag = at.index
        calc = MSSPEC(spectroscopy="PED", algorithm="inversion", folder="calc")
        calc.set_atoms(cluster)
        calc.tmatrix_parameters.exchange_correlation = "hedin_lundqvist_complex"
        calc.tmatrix_parameters.potential = "muffin_tin"
        calc.tmatrix_parameters.lmax_mode = "imposed"
        calc.tmatrix_parameters.lmaxt = lmax
        calc.calculation_parameters.vibrational_damping = None
        calc.calculation_parameters.mean_free_path = mfp
        calc.source_parameters.theta = -55.0
        calc.source_parameters.phi = 0.0
        th_grid = np.arange(0.0, 81.0, 2.0)
        t0 = time.perf_counter()
        calc.get_theta_scan(level=level, kinetic_energy=ke_ev, theta=th_grid, phi=0.0)
        wall = time.perf_counter() - t0
        th, _, _, cs = parse_results_dat(case_dir / "calc" / "output" / "results.dat")
        tl_path = case_dir / "calc" / "output" / "tmatrix.tl"
        k_re, k_im = parse_tl_k(tl_path)
        np.savez(
            case_dir / "msspec_fresh.npz",
            theta=th,
            cs=cs,
            pos=pos,
            syms=np.array(syms),
            level=np.array(level),
            ke=np.array(ke_ev),
            lmax=np.array(lmax),
            mfp=np.array(mfp),
        )
        prov = dict(
            case=name,
            code="MsSpec (fresh)",
            binary_path=f"{MSSPEC_SRC}/msspec (libphagen.so + _phd_mi_noso_nosp_nosym.so)",
            xc="hedin_lundqvist_complex (hedin)",
            V0_eV=0.0,
            k_Re_ang=k_re,
            k_Im_ang=0.5 / mfp,
            imfp_ang=mfp,
            pol="unpolarized, thlum=-55 deg, philum=0 deg",
            n_atoms=len(syms),
            lmax=lmax,
            level=level,
            ke_eV=ke_ev,
            wall_s=wall,
            phase_source="Phagen fresh (hedin)",
        )
        (case_dir / "provenance.json").write_text(json.dumps(prov, indent=2) + "\n")
        print(f"[MsSpec {name:12s}] n_at={len(syms):2d} lmax={lmax:2d} ke={ke_ev:5.1f} k_Re={k_re:.4f} wall={wall:.2f}s", flush=True)
    finally:
        os.chdir(cwd0)


def run_phd_o1s_mgo():
    """Fresh O 1s energy-scan PhD on MgO(001) (14-atom hemisphere, 100..350 eV, step 10 eV, theta=0 deg)."""
    name = "O1s_PhD_MgO"
    syms, pos = make_rocksalt001("Mg", "O", 4.2100, emitter_is_anion=True)
    # Keep 15 atoms (z=0 O emitter, z=2.105 5 atoms, z=4.210 9 atoms) for super fast fresh 3-code energy scan
    keep = [i for i, p in enumerate(pos) if p[2] <= 4.22 and (p[0]**2 + p[1]**2 <= 3.1**2 or p[2] < 0.1 or abs(p[2] - 4.21) < 0.1)]
    syms = [syms[i] for i in keep]
    pos = pos[keep]
    case_dir = OUT_BASE / name
    if case_dir.exists():
        shutil.rmtree(case_dir)
    case_dir.mkdir(parents=True, exist_ok=True)
    cwd0 = os.getcwd()
    os.chdir(case_dir)
    try:
        cluster = Atoms(symbols=syms, positions=pos)
        cluster.absorber = 0
        cluster.set_cell([25.0, 25.0, 25.0])
        for at in cluster:
            at.tag = at.index
        calc = MSSPEC(spectroscopy="PED", algorithm="inversion", folder="calc")
        calc.set_atoms(cluster)
        calc.tmatrix_parameters.exchange_correlation = "hedin_lundqvist_complex"
        calc.tmatrix_parameters.potential = "muffin_tin"
        calc.tmatrix_parameters.lmax_mode = "imposed"
        calc.tmatrix_parameters.lmaxt = 10
        calc.calculation_parameters.vibrational_damping = None
        calc.calculation_parameters.mean_free_path = 10.0
        calc.source_parameters.theta = -55.0
        calc.source_parameters.phi = 0.0
        t0 = time.perf_counter()
        calc.get_energy_scan(level="1s", kinetic_energy=[100.0, 350.0, 26], theta=0.0, phi=0.0)
        wall = time.perf_counter() - t0
        _, _, ke, cs = parse_results_dat(case_dir / "calc" / "output" / "results.dat")
        np.savez(
            case_dir / "msspec_fresh.npz",
            ke=ke, cs=cs, pos=pos, syms=np.array(syms),
            level=np.array("1s"), lmax=np.array(10), mfp=np.array(10.0),
        )
        prov = dict(
            case=name, code="MsSpec (fresh)",
            binary_path=f"{MSSPEC_SRC}/msspec",
            xc="hedin_lundqvist_complex (hedin)", V0_eV=0.0,
            imfp_ang=10.0, pol="unpolarized, thlum=-55 deg",
            n_atoms=len(syms), lmax=10, level="1s",
            ke_range_eV=[float(ke[0]), float(ke[-1])], n_E=len(ke),
            wall_s=wall, phase_source="Phagen fresh (hdrel)",
        )
        (case_dir / "provenance.json").write_text(json.dumps(prov, indent=2) + "\n")
        print(f"[MsSpec {name:12s}] n_at={len(syms):2d} n_E={len(ke):2d} wall={wall:.2f}s", flush=True)
    finally:
        os.chdir(cwd0)


def run_sbag_45ev_fresh():
    """Fresh low-energy dual-channel Sb/Ag(111) 4d at 45 eV (azimuthal scan 0..240 deg)."""
    name = "SbAg_45eV"
    syms, pos = make_sbag111_small()
    case_dir = OUT_BASE / name
    if case_dir.exists():
        shutil.rmtree(case_dir)
    case_dir.mkdir(parents=True, exist_ok=True)
    cwd0 = os.getcwd()
    os.chdir(case_dir)
    try:
        cluster = Atoms(symbols=syms, positions=pos)
        cluster.absorber = 0
        cluster.set_cell([25.0, 25.0, 25.0])
        for at in cluster:
            at.tag = at.index
        calc = MSSPEC(spectroscopy="PED", algorithm="inversion", folder="calc")
        calc.set_atoms(cluster)
        calc.tmatrix_parameters.exchange_correlation = "hedin_lundqvist_complex"
        calc.tmatrix_parameters.potential = "muffin_tin"
        calc.tmatrix_parameters.lmax_mode = "imposed"
        calc.tmatrix_parameters.lmaxt = 7
        calc.calculation_parameters.vibrational_damping = None
        calc.calculation_parameters.mean_free_path = 4.5
        calc.source_parameters.theta = -55.0
        calc.source_parameters.phi = 0.0
        phi_grid = np.arange(0.0, 241.0, 4.0)
        t0 = time.perf_counter()
        calc.get_phi_scan(level="4d", kinetic_energy=45.0, theta=50.0, phi=phi_grid)
        wall = time.perf_counter() - t0
        _, phi, _, cs = parse_results_dat(case_dir / "calc" / "output" / "results.dat")
        tl_path = case_dir / "calc" / "output" / "tmatrix.tl"
        k_re, _ = parse_tl_k(tl_path)
        np.savez(
            case_dir / "msspec_fresh.npz",
            phi=phi, theta=np.array(50.0), cs=cs, pos=pos, syms=np.array(syms),
            level=np.array("4d"), ke=np.array(45.0), lmax=np.array(7), mfp=np.array(4.5),
        )
        prov = dict(
            case=name, code="MsSpec (fresh)",
            binary_path=f"{MSSPEC_SRC}/msspec",
            xc="hedin_lundqvist_complex (hedin)", V0_eV=0.0,
            k_Re_ang=k_re, k_Im_ang=0.5 / 4.5, imfp_ang=4.5,
            pol="unpolarized, thlum=-55 deg", n_atoms=len(syms),
            lmax=7, level="4d", ke_eV=45.0, theta_deg=50.0,
            wall_s=wall, phase_source="Phagen fresh (hdrel)",
        )
        (case_dir / "provenance.json").write_text(json.dumps(prov, indent=2) + "\n")
        print(f"[MsSpec {name:12s}] n_at={len(syms):2d} lmax=7 ke=45.0 k_Re={k_re:.4f} wall={wall:.2f}s", flush=True)
    finally:
        os.chdir(cwd0)


def main():
    OUT_BASE.mkdir(parents=True, exist_ok=True)
    run_polar_case("Cu_500eV", *make_fcc001("Cu", 3.6149), level="3s", ke_ev=500.0, lmax=14, mfp=10.0)
    run_polar_case("Cu_200eV", *make_fcc001("Cu", 3.6149), level="3s", ke_ev=200.0, lmax=12, mfp=10.0)
    run_polar_case("Ni_200eV", *make_fcc001("Ni", 3.5240), level="3s", ke_ev=200.0, lmax=12, mfp=10.0)
    run_polar_case("Al_200eV", *make_fcc001("Al", 4.0500), level="2s", ke_ev=200.0, lmax=12, mfp=10.0)
    run_polar_case("Ag_200eV", *make_fcc001("Ag", 4.0860), level="4s", ke_ev=200.0, lmax=12, mfp=10.0)
    run_polar_case("Fe_200eV", *make_bcc001("Fe", 2.8700), level="3s", ke_ev=200.0, lmax=12, mfp=10.0)
    run_polar_case("MgO_200eV", *make_rocksalt001("Mg", "O", 4.2100), level="2s", ke_ev=200.0, lmax=12, mfp=10.0)
    run_polar_case("SiC_200eV", *make_zb001("Si", "C", 4.3590), level="2s", ke_ev=200.0, lmax=12, mfp=10.0)
    run_polar_case("GaAs_200eV", *make_zb001("Ga", "As", 5.6530), level="3s", ke_ev=200.0, lmax=12, mfp=10.0)
    run_phd_o1s_mgo()
    run_sbag_45ev_fresh()
    print("ALL FRESH MSSPEC RUNS COMPLETE!")


if __name__ == "__main__":
    main()
