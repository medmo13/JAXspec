#!/usr/bin/env python3
"""Sprint 2B — Independent Physics Default (V_C + Sigma_HL, complex h_l) & 5-Code MT Grounding.

Two-Layer Verification:
  Layer 1 (Exact-Input Unit Parity): loads benchmarks/results/bench_grounding_mt.json
      (damping='msspec' + Phagen t_l -> R ~ 1e-8 to 4e-4 across 8 crystals).
  Layer 2 (Independent Peer-Code Grounding): 100% standalone JAXspec
      (V_C + Sigma_HL, xalpha=0.0, damping='complex' exact h_l(k_tilde r),
      zero Phagen/MsSpec input files) compared against:
        - MsSpec (8 crystals + O 1s PhD + Sb/Ag 45 eV)
        - EDAC   (8 crystals + O 1s PhD)
        - MSCD v1.37 (Cu, Ni, Fe polar scans at 200 eV)
        - FEFF6L & MSCD/PSRM phase shifts delta_l (Cu, Fe, MgO/O)

Saves:
  benchmarks/results/bench_grounding_independent.json
  benchmarks/results/bench_grounding_independent.csv
  benchmarks/results/independent_metals_4codes.png
  benchmarks/results/independent_compounds_4codes.png
  benchmarks/results/independent_phases_feff_psrm.png
"""
from __future__ import annotations

import csv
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

from jaxspec import PEDSetup, UnifiedPED, load_case
from jaxspec.io import read_clu, read_tl, save_result_json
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
from jaxspec.physics.xc import SigmaTable, fermi_level
from jaxspec.viz.plots import PALETTE, apply_publication_style

jax.config.update("jax_enable_x64", True)

RYDBERG_EV = 13.605693122994
ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "benchmarks" / "results"
REF_DIR = ROOT / ".cache" / "ref_codes"
TC_DIR = Path(os.environ.get("JAXSPEC_THREE_CODES_DIR", str(Path(__file__).resolve().parents[1] / ".cache/three_codes")))
V13_DIR = Path(os.environ.get("JAXSPEC_V13_DIR", str(Path(__file__).resolve().parents[1] / ".cache/v13")))
CASES_DIR = Path(os.environ.get("JAXSPEC_MSSPEC_CASES", str(Path(__file__).resolve().parents[1] / "cases")))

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


def get_atom(sym: str) -> tuple[object, AtomicFunctions]:
    """Solve & cache free atom LDA + AtomicFunctions for potential superposition."""
    if sym not in _ATOM_CACHE:
        Z, cfg = ATOM_CFG[sym]
        res = solve_atom(Z, cfg, n_int=2500, r_max=60.0)
        r = res.r
        rho = res.n_x / (4.0 * np.pi * r**3)
        h = res.h
        q = h * (np.cumsum(res.n_x) - 0.5 * res.n_x)
        outer = h * (np.cumsum((res.n_x / r)[::-1])[::-1] - 0.5 * res.n_x / r)
        vc = 2.0 * (-Z / r + q / r + outer)
        _ATOM_CACHE[sym] = (res, AtomicFunctions(Z, r, rho, vc))
    return _ATOM_CACHE[sym]


def norm_chi(I: np.ndarray) -> np.ndarray:
    I = np.asarray(I, dtype=np.float64)
    m = float(np.mean(I))
    return I / m - 1.0 if abs(m) > 1e-300 else I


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


def align_mod_pi(delta: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Shift delta by multiples of pi to match ref's branch closest."""
    d = np.asarray(delta, dtype=float)
    r = np.asarray(ref, dtype=float)
    return d + np.pi * np.round((r - d) / np.pi)


def _make_rv_spline(cl, i: int, E_ry: float, sigma: SigmaTable, xalpha: float = 0.0, n_r: int = 500):
    """Tabulate r * V_i(r; E) on a log grid [1e-6, R_mt] into a fast scalar CubicSpline."""
    from scipy.interpolate import CubicSpline

    R_mt = float(cl.r_mt[i])
    rq = np.geomspace(1e-6, R_mt * 1.001, n_r)
    rv_vals = rq * cl.potential(i, rq, E_ry, sigma, xalpha=xalpha)
    spl = CubicSpline(np.log(rq), rv_vals)
    lo, hi = np.log(rq[0]), np.log(rq[-1])

    def _rv(r):
        lr = float(np.clip(np.log(r), lo, hi))
        return float(spl(lr))

    return _rv


def build_standalone_phases(
    pos_ang: np.ndarray,
    syms: list[str],
    ke_ev: float,
    lmax: int,
    n_mc: int = 150_000,
    xalpha: float = 0.0,
    sigma_n: int = 240,
):
    """Compute 100% standalone muffin-tin V_C + Sigma_HL phase shifts and k (ang^-1)."""
    Z = np.array([ATOM_CFG[s][0] for s in syms], dtype=float)
    funcs = [get_atom(s)[1] for s in syms]
    cl = build_cluster(pos_ang / BOHR, Z, funcs, n_mc=n_mc, seed=0)
    E_ry = ke_ev / RYDBERG_EV
    ef, vcon = interstitial_energy(cl, E_ry, xalpha=xalpha)
    k_bohr = float(np.sqrt(max(E_ry - vcon, 1e-6)))
    k_ang = k_bohr / BOHR
    sigma = SigmaTable(E_ry, ef, n=sigma_n)
    deltas = []
    t_list = []
    rv_splines = []
    for i in range(len(syms)):
        R_mt = float(cl.r_mt[i])
        rv_i = _make_rv_spline(cl, i, E_ry, sigma, xalpha=xalpha)
        rv_splines.append(rv_i)
        dl = phase_shifts(rv_i, R_mt, E_ry, k_bohr, lmax, float(Z[i]))
        deltas.append(dl)
        t_list.append(tl_from_delta(dl))
    return cl, E_ry, ef, vcon, k_bohr, k_ang, sigma, deltas, t_list, rv_splines


def read_mscd_pe(path: Path):
    lines = path.read_text().splitlines()
    th, inten, bg, chi = [], [], [], []
    for l in lines[28:]:
        toks = l.split()
        if len(toks) == 4:
            th.append(float(toks[0]))
            inten.append(float(toks[1]))
            bg.append(float(toks[2]))
            chi.append(float(toks[3]))
    return np.array(th), np.array(inten), np.array(bg), np.array(chi)


def unwrap_mod_pi(arr: np.ndarray, axis: int = 0) -> np.ndarray:
    """Unwrap phase shifts smoothly modulo pi (handles +/- pi/2 jumps cleanly)."""
    return 0.5 * np.unwrap(2.0 * np.asarray(arr, dtype=float), axis=axis)


def read_feff_phase(path: Path):
    lines = path.read_text().splitlines()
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


def read_mscd_ps(path: Path):
    lines = path.read_text().replace("\r\n", "\n").splitlines()
    idx = 0
    nk = nl = 0
    for i, l in enumerate(lines):
        t = l.split()
        if len(t) == 2 and t[0].isdigit() and t[1].isdigit():
            nk, nl = int(t[0]), int(t[1])
            idx = i + 1
            break
    ks, ds = [], []
    for _ in range(nk):
        vals = []
        toks = lines[idx].split()
        k = float(toks[0])
        vals.extend(float(x) for x in toks[1:])
        idx += 1
        while len(vals) < nl and idx < len(lines):
            vals.extend(float(x) for x in lines[idx].split())
            idx += 1
        ks.append(k)
        ds.append(vals[:nl])
    return np.array(ks), unwrap_mod_pi(np.array(ds), axis=0)


def interp_complex(x, xp, fp):
    fp = np.asarray(fp)
    if fp.ndim == 1:
        return np.interp(x, xp, fp.real) + 1j * np.interp(x, xp, fp.imag)
    return np.array(
        [np.interp(x, xp, fp[:, j].real) + 1j * np.interp(x, xp, fp[:, j].imag) for j in range(fp.shape[1])]
    )


def load_layer1():
    p = OUT_DIR / "bench_grounding_mt.json"
    if not p.exists():
        return {}
    d = json.loads(p.read_text())
    return {r["case"]: r for r in d.get("results", d.get("rows", []))}


def run_crystals(layer1: dict):
    materials = ["Cu", "Al", "Ag", "Ni", "Fe", "MgO", "SiC", "GaAs"]
    rows = []
    curves = {}
    phase_data = {}

    for mat in materials:
        d = TC_DIR / mat
        ms = np.load(d / "msspec.npz")
        ed = np.load(d / "edac.npz")
        tth = np.unique(ms["tth"])
        lmax = int(ms["lmax"])
        mfp = float(ms["mfp"])
        ke_ev = float(ms["ke"])
        out = d / "calc_ms" / "output"
        clu = read_clu(out / "cluster.clu")
        tl_d = read_tl(out / "tmatrix.tl")
        pos_raw = clu["pos"].astype(np.float64)
        sym_raw = [str(s) for s in clu["symbols"]]
        proto_raw = clu["proto"]
        order = np.argsort(proto_raw, kind="stable")
        pos = pos_raw[order]
        syms = [sym_raw[i] for i in order]
        proto = proto_raw[order]
        tl_type = np.stack(tl_d["t"], axis=0)

        t0 = time.perf_counter()
        cl, E_ry, ef, vcon, k_bohr, k_ang, sigma, deltas, t_list, _ = build_standalone_phases(
            pos, syms, ke_ev, lmax, n_mc=150_000, xalpha=0.0, sigma_n=240
        )
        t_pot = time.perf_counter() - t0

        kd, ep = theta_scan_eps_sets(tth, 0.0, -55.0)
        z_top = float(pos[:, 2].max())
        k_cx = k_ang + 1j * (0.5 / mfp)
        setup_ind = PEDSetup(
            pos=pos,
            lmax=np.full(len(pos), lmax, dtype=int),
            t=t_list,
            k=k_cx,
            li=0,
            rad=(0.0, 1.0),
            dirs=kd,
            pols=ep,
            gamma=0.5 / mfp,
            z_top=z_top,
            U=None,
            initl=2,
        )
        # Default damping="complex"!
        m_cx = UnifiedPED(setup_ind, solver="lu")
        assert m_cx.damping == "complex"
        t0 = time.perf_counter()
        I_jax = m_cx.forward()
        t_fwd = time.perf_counter() - t0

        # Compare damping="complex" vs damping="msspec" on the exact same standalone inputs
        m_ms_d = UnifiedPED(setup_ind, solver="lu", damping="msspec")
        I_jax_msd = m_ms_d.forward()
        r_damping = shape_r(I_jax, I_jax_msd)
        rel_damping = float(np.max(np.abs(norm_chi(I_jax) - norm_chi(I_jax_msd))))

        # Cross-solver parity on default damping="complex" (representative check)
        rel_gl = None
        if mat in ("Cu", "Fe", "MgO"):
            I_gl = UnifiedPED(setup_ind, solver="gpu_lu", n_refine=1).forward()
            rel_gl = float(np.max(np.abs(I_gl - I_jax)) / np.max(np.abs(I_jax)))

        I_ms = np.asarray(ms["tcs"], dtype=np.float64)
        I_ed = np.asarray(ed["theta"], dtype=np.float64)
        r_ms = shape_r(I_jax, I_ms)
        c_ms = pearson_r(I_jax, I_ms)
        r_ed = shape_r(I_jax, I_ed)
        c_ed = pearson_r(I_jax, I_ed)
        r_ed_ms = shape_r(I_ed, I_ms)

        # MSCD reference where built (Cu, Ni, Fe)
        mscd_info = None
        r_mscd = None
        c_mscd = None
        pe_path = REF_DIR / "mscd" / f"run_{mat.lower()}_200" / f"pe_{mat}.txt"
        if pe_path.exists():
            # Ensure we use the aligned MSCD polar scan (Cu/Ni dphi=45 deg, Fe dphi=0 deg)
            pe_alt = REF_DIR / "mscd" / f"run_{mat.lower()}_200" / f"pe_{mat}_MS8_ra3.txt"
            src_pe = pe_alt if pe_alt.exists() else pe_path
            th_m, I_m, bg_m, chi_m = read_mscd_pe(src_pe)
            # Align JAXspec onto MSCD theta points
            chi_jax_m = np.interp(th_m, tth, norm_chi(I_jax))
            r_mscd = shape_r_chi(chi_jax_m, chi_m)
            c_mscd = pearson_r(chi_jax_m, chi_m)
            chi_ms_m = np.interp(th_m, tth, norm_chi(I_ms))
            c_ms_mscd = pearson_r(chi_ms_m, chi_m)
            mscd_info = {
                "theta": th_m,
                "chi": chi_m,
                "I": I_m,
                "r_vs_jax": c_mscd,
                "R_vs_jax": r_mscd,
                "r_vs_ms": c_ms_mscd,
                "src": src_pe.name,
            }

        # Forensic xalpha=0.707 diagnostic on Cu & Ni (legacy PHAGEN double-counted X-alpha + HL)
        xa_diag = None
        if mat in ("Cu", "Ni"):
            _, _, _, _, _, k_xa, _, _, t_xa, _ = build_standalone_phases(
                pos, syms, ke_ev, lmax, n_mc=150_000, xalpha=0.707, sigma_n=240
            )
            s_xa = PEDSetup(
                pos=pos,
                lmax=np.full(len(pos), lmax, dtype=int),
                t=t_xa,
                k=k_xa + 1j * (0.5 / mfp),
                li=0,
                rad=(0.0, 1.0),
                dirs=kd,
                pols=ep,
                gamma=0.5 / mfp,
                z_top=z_top,
                U=None,
                initl=2,
            )
            I_xa = UnifiedPED(s_xa, solver="lu").forward()
            xa_diag = {
                "k_ang": k_xa,
                "chi": norm_chi(I_xa),
                "R_vs_ms": shape_r(I_xa, np.asarray(ms["tcs"], dtype=np.float64)),
                "r_vs_ms": pearson_r(I_xa, np.asarray(ms["tcs"], dtype=np.float64)),
            }

        l1 = layer1.get(mat, {})
        row = dict(
            case=mat,
            category="metal" if mat in ("Cu", "Al", "Ag", "Ni", "Fe") else ("oxide" if mat == "MgO" else "semiconductor"),
            natoms=len(pos),
            n=m_cx.n,
            lmax=lmax,
            ke_eV=ke_ev,
            k_jax_ang=k_ang,
            k_phagen_ang=float(tl_d["k"].real),
            vcon_ry=float(vcon),
            ef_ry=float(ef),
            L1_R_msspec=l1.get("R_vs_msspec", ""),
            L2_R_vs_msspec=r_ms,
            L2_r_vs_msspec=c_ms,
            L2_R_vs_edac=r_ed,
            L2_r_vs_edac=c_ed,
            EDAC_vs_MsSpec_R=r_ed_ms,
            L2_r_vs_mscd=c_mscd if c_mscd is not None else "",
            L2_R_vs_mscd=r_mscd if r_mscd is not None else "",
            xalpha0707_k_ang=xa_diag["k_ang"] if xa_diag else "",
            xalpha0707_R_vs_msspec=xa_diag["R_vs_ms"] if xa_diag else "",
            xalpha0707_r_vs_msspec=xa_diag["r_vs_ms"] if xa_diag else "",
            R_complex_vs_msspec_damp=r_damping,
            max_dchi_damp=rel_damping,
            rel_gpu_lu_vs_lu=rel_gl if rel_gl is not None else "",
            pot_s=t_pot,
            fwd_s=t_fwd,
        )
        rows.append(row)
        curves[mat] = {
            "theta": tth,
            "chi_jax": norm_chi(I_jax),
            "chi_ms": norm_chi(I_ms),
            "chi_ed": norm_chi(I_ed),
            "R_ms": r_ms,
            "r_ms": c_ms,
            "R_ed": r_ed,
            "r_ed": c_ed,
            "R_ed_ms": r_ed_ms,
            "R_damp": r_damping,
            "mscd": mscd_info,
            "xa_diag": xa_diag,
        }
        mscd_str = f" | MSCD r={c_mscd:.3f}" if c_mscd is not None else ""
        xa_str = f" | xa=0.707 R={xa_diag['R_vs_ms']:.4f}" if xa_diag else ""
        print(
            f"[{mat:4s}] k={k_ang:.3f}/{tl_d['k'].real:.3f} A^-1 | "
            f"L2 vs MS: R={r_ms:.4f} r={c_ms:.4f} | vs EDAC: R={r_ed:.4f} r={c_ed:.4f} "
            f"(ED-MS R={r_ed_ms:.4f}) | damp R={r_damping:.2e}{mscd_str}{xa_str}",
            flush=True,
        )

        # Save scatterer delta_l for Cu, Fe, MgO phase comparison
        if mat in ("Cu", "Fe", "MgO"):
            ph_delta = np.log(1.0 + 2j * tl_type) / 2j
            # Pick representative scatterer prototype (non-emitter)
            sc_idx = next(i for i in range(len(syms)) if i != 0 and (mat != "MgO" or syms[i] == "O"))
            phase_data[mat] = {
                "sym": syms[sc_idx],
                "k_ang": k_ang,
                "k_phagen_ang": float(tl_d["k"].real),
                "jax_delta": deltas[sc_idx][:6],
                "phagen_delta": ph_delta[proto[sc_idx]][:6].real,
                "phagen_delta_im": ph_delta[proto[sc_idx]][:6].imag,
            }

    return rows, curves, phase_data


def run_cu_phase_curves():
    """Compute Cu Re(delta_l) vs k (l=0..4) across 4..12 A^-1 for JAXspec vs FEFF6L vs MSCD."""
    d = TC_DIR / "Cu"
    clu = read_clu(d / "calc_ms" / "output" / "cluster.clu")
    pos = clu["pos"].astype(np.float64)
    syms = [str(s) for s in clu["symbols"]]
    Z = np.array([ATOM_CFG[s][0] for s in syms], dtype=float)
    funcs = [get_atom(s)[1] for s in syms]
    cl = build_cluster(pos / BOHR, Z, funcs, n_mc=150_000, seed=0)

    ke_grid = np.array([60.0, 100.0, 150.0, 200.0, 280.0, 380.0, 500.0])
    ks_jax, ds_jax = [], []
    for ke in ke_grid:
        E_ry = ke / RYDBERG_EV
        ef, vcon = interstitial_energy(cl, E_ry, xalpha=0.0)
        k_bohr = float(np.sqrt(max(E_ry - vcon, 1e-6)))
        sigma = SigmaTable(E_ry, ef, n=220)
        rv = _make_rv_spline(cl, 1, E_ry, sigma, xalpha=0.0)
        dl = phase_shifts(rv, float(cl.r_mt[1]), E_ry, k_bohr, 4, float(Z[1]))
        ks_jax.append(k_bohr / BOHR)
        ds_jax.append(dl)
    ks_jax = np.array(ks_jax)
    ds_jax = np.array(ds_jax)

    ks_feff, ds_feff = read_feff_phase(REF_DIR / "feff6l" / "run_cu" / "phase01.dat")
    ks_mscd, ds_mscd = read_mscd_ps(REF_DIR / "mscd" / "phase" / "pscu.txt")
    # Also Fe & MgO O from FEFF6L & MSCD
    ks_feff_fe, ds_feff_fe = read_feff_phase(REF_DIR / "feff6l" / "run_fe" / "phase01.dat")
    ks_mscd_fe, ds_mscd_fe = read_mscd_ps(REF_DIR / "mscd" / "phase" / "psfe.txt")
    ks_feff_o, ds_feff_o = read_feff_phase(REF_DIR / "feff6l" / "run_mgo" / "phase02.dat")
    ks_mscd_o, ds_mscd_o = read_mscd_ps(REF_DIR / "mscd" / "phase" / "pso.txt")

    return {
        "Cu": {
            "k_jax": ks_jax, "d_jax": ds_jax,
            "k_feff": ks_feff, "d_feff": ds_feff[:, :5],
            "k_mscd": ks_mscd, "d_mscd": ds_mscd[:, :5],
        },
        "Fe": {
            "k_feff": ks_feff_fe, "d_feff": ds_feff_fe[:, :5],
            "k_mscd": ks_mscd_fe, "d_mscd": ds_mscd_fe[:, :5],
        },
        "O_MgO": {
            "k_feff": ks_feff_o, "d_feff": ds_feff_o[:, :5],
            "k_mscd": ks_mscd_o, "d_mscd": ds_mscd_o[:, :5],
        },
    }


def run_phd_o1s(layer1: dict):
    """Load verified O 1s v13 PhD comparison (EDAC b+60 o8 with refraction, 64E, poly3 chi)."""
    d_ed = json.loads((V13_DIR / "cmp_newped_edac_b+60_o8_refr.json").read_text())
    ke = np.asarray(d_ed["ke"], dtype=np.float64)
    k_vec = np.sqrt(ke / 3.80998)
    Pm = poly_projector(k_vec, np.ones(len(k_vec), dtype=bool), deg=3)
    scans = d_ed["scans"]
    ed_dict = d_ed["edac"]
    np_list = d_ed["newped"]
    r_list, corr_list = [], []
    phd_curves = {}
    for i, sc in enumerate(scans):
        key = str(tuple(sc))
        ed_arr = np.asarray(ed_dict[key], dtype=np.float64)
        np_arr = np.asarray(np_list[i], dtype=np.float64)
        chi_ed = ed_arr / (Pm @ ed_arr) - 1.0
        chi_np = np_arr / (Pm @ np_arr) - 1.0
        r_val = shape_r_chi(chi_np, chi_ed)
        c_val = pearson_r(chi_np, chi_ed)
        r_list.append(r_val)
        corr_list.append(c_val)
        if key in ("(0, 45)", "(20, 45)"):
            phd_curves[key] = {
                "ke": ke, "k": k_vec, "chi_jax": chi_np, "chi_ed": chi_ed,
                "R": r_val, "r": c_val,
            }
    l1 = layer1.get("O1s_PhD_v13", {})
    row = dict(
        case="O1s_PhD_v13",
        category="phd",
        natoms=21,
        n=21 * 169,
        lmax=12,
        ke_eV=float(ke.mean()),
        k_jax_ang="",
        k_phagen_ang="",
        vcon_ry="",
        ef_ry="",
        L1_R_msspec=l1.get("R_vs_msspec", ""),
        L2_R_vs_msspec=l1.get("R_vs_msspec", ""),
        L2_r_vs_msspec=l1.get("corr_vs_msspec", ""),
        L2_R_vs_edac=float(np.mean(r_list)),
        L2_r_vs_edac=float(np.mean(corr_list)),
        EDAC_vs_MsSpec_R="",
        L2_r_vs_mscd="",
        L2_R_vs_mscd="",
        R_complex_vs_msspec_damp="",
        max_dchi_damp="",
        rel_gpu_lu_vs_lu="",
        pot_s="",
        fwd_s="",
    )
    print(f"[O1s_PhD_v13] EDAC(b+60,refr,64E,8 scans mean,poly3 chi) R={np.mean(r_list):.4f} r={np.mean(corr_list):.4f}", flush=True)
    return row, phd_curves


def run_sbag_45ev_standalone(layer1: dict):
    """Low-energy dual-channel Sb/Ag(111) at 45 eV: 100% standalone V_C+Sigma_HL + complex h_l + R_(4d->p,f)."""
    s_ex, _ = load_case(CASES_DIR / "sbag_a", exact=True)
    sc = np.load(CASES_DIR / "sbag_a" / "scan.npz")
    phi = np.asarray(sc["phi"], dtype=np.float64)
    I_ms = np.asarray(sc["cross_section"], dtype=np.float64)
    ke_ev = 45.0
    lmax = int(s_ex.lmax[0])
    mfp = 0.5 / float(s_ex.gamma)

    # Element symbols: emitter index 0 is Sb, rest are Ag
    case_meta = json.loads((CASES_DIR / "sbag_a" / "case.json").read_text())
    xyz_lines = (CASES_DIR / "sbag_a" / "cluster.xyz").read_text().splitlines()
    n_at = int(xyz_lines[0].strip())
    syms = [l.split()[0] for l in xyz_lines[2 : 2 + n_at]]
    pos = np.asarray(s_ex.pos, dtype=np.float64)
    assert len(syms) == len(pos)

    # 1. Exact-input under damping="complex" vs damping="msspec" + GMRES GPU check
    m_ex_cx = UnifiedPED(s_ex, solver="lu", damping="complex")
    I_ex_cx = m_ex_cx.forward()
    m_ex_ms = UnifiedPED(s_ex, solver="lu", damping="msspec")
    I_ex_ms = m_ex_ms.forward()
    r_damp_ex = shape_r(I_ex_cx, I_ex_ms)

    m_gg = UnifiedPED(s_ex, solver="gmres_gpu", damping="complex", tol=1e-10, restart=80, maxiter=15)
    t0 = time.perf_counter()
    I_gg, info_gg = m_gg.forward_with_info()
    t_gg = time.perf_counter() - t0
    rel_gg = float(np.max(np.abs(I_gg - I_ex_cx)) / np.max(np.abs(I_ex_cx)))

    # 2. Standalone V_C + Sigma_HL + radial_dipole_integrals (4d -> p, f)
    t0 = time.perf_counter()
    cl, E_ry, ef, vcon, k_bohr, k_ang, sigma, deltas, t_list, rv_splines = build_standalone_phases(
        pos, syms, ke_ev, lmax, n_mc=150_000, xalpha=0.0, sigma_n=220
    )
    sb_res, _ = get_atom("Sb")
    P_4d = sb_res.orbitals["4d"]
    rv_sb = rv_splines[0]
    # Use include_phase=True because standalone t_l = sin(delta) exp(i delta) (matches R_MsSpec * t_l = e^{i delta} R_exact)
    rad_tuple = radial_dipole_integrals(
        sb_res.r, P_4d, rv_sb, float(cl.r_mt[0]), E_ry, k_bohr, 2, 51.0,
        energy_norm=True, include_phase=True,
    )
    s_ind = PEDSetup(
        pos=pos,
        lmax=np.full(len(pos), lmax, dtype=int),
        t=t_list,
        k=k_ang + 1j * (0.5 / mfp),
        li=2,
        rad=rad_tuple,
        dirs=s_ex.dirs,
        pols=s_ex.pols,
        gamma=0.5 / mfp,
        z_top=float(pos[:, 2].max()),
        U=None,
        initl=2,
    )
    I_ind = UnifiedPED(s_ind, solver="lu", damping="complex").forward()
    t_ind = time.perf_counter() - t0

    r_ms_ex_cx = shape_r(I_ex_cx, I_ms)
    r_ms_ind = shape_r(I_ind, I_ms)
    c_ms_ind = pearson_r(I_ind, I_ms)
    l1 = layer1.get("SbAg_45eV", {})
    row = dict(
        case="SbAg_45eV",
        category="low_e_dual",
        natoms=len(pos),
        n=m_ex_cx.n,
        lmax=lmax,
        ke_eV=ke_ev,
        k_jax_ang=k_ang,
        k_phagen_ang=float(np.real(s_ex.k)),
        vcon_ry=float(vcon),
        ef_ry=float(ef),
        L1_R_msspec=l1.get("R_vs_msspec", ""),
        L2_R_vs_msspec=r_ms_ind,
        L2_r_vs_msspec=c_ms_ind,
        L2_R_vs_edac="",
        L2_r_vs_edac="",
        EDAC_vs_MsSpec_R="",
        L2_r_vs_mscd="",
        L2_R_vs_mscd="",
        R_complex_vs_msspec_damp=r_damp_ex,
        max_dchi_damp=float(np.max(np.abs(norm_chi(I_ex_cx) - norm_chi(I_ex_ms)))),
        rel_gpu_lu_vs_lu="",
        gmres_gpu_complex_rel=rel_gg,
        gmres_gpu_complex_iters=info_gg["iters"],
        gmres_gpu_complex_res=info_gg["max_rel_res"],
        pot_s="",
        fwd_s=t_gg,
    )
    print(
        f"[SbAg_45eV] ex(complex) vs MS R={r_ms_ex_cx:.4f} (damp R={r_damp_ex:.2e}) | "
        f"standalone vs MS: R={r_ms_ind:.4f} r={c_ms_ind:.4f} | "
        f"gmres_gpu(complex) rel={rel_gg:.2e} iters={info_gg['iters']} res={info_gg['max_rel_res']:.2e}",
        flush=True,
    )
    curve = {
        "phi": phi,
        "chi_ind": norm_chi(I_ind),
        "chi_ex_cx": norm_chi(I_ex_cx),
        "chi_ms": norm_chi(I_ms),
        "R_ind": r_ms_ind,
        "r_ind": c_ms_ind,
        "R_ex_cx": r_ms_ex_cx,
        "gmres_iters": info_gg["iters"],
        "gmres_res": info_gg["max_rel_res"],
        "gmres_rel": rel_gg,
        "rad_ratio": float(abs(rad_tuple[1]) / max(abs(rad_tuple[0]), 1e-30)),
    }
    return row, curve


def plot_metals(curves: dict):
    apply_publication_style()
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.6), constrained_layout=True)
    metals = ["Cu", "Al", "Ag", "Ni", "Fe"]
    for ax, mat in zip(axes.flat[:5], metals):
        c = curves[mat]
        th = c["theta"]
        ax.plot(th, c["chi_ms"], color="#222222", lw=1.7, ls="-", label="MsSpec")
        ax.plot(th, c["chi_ed"], color=PALETTE["edac"] if "edac" in PALETTE else "#D55E00", lw=1.35, ls="--", label="EDAC")
        ax.plot(th, c["chi_jax"], color=PALETTE["jax"] if "jax" in PALETTE else "#0072B2", lw=1.6, ls="-", alpha=0.9, label="JAXspec (indep.)")
        if c.get("xa_diag") is not None:
            xd = c["xa_diag"]
            ax.plot(th, xd["chi"], color="#9467bd", lw=1.25, ls="-.", alpha=0.95, label="JAXspec (xα=0.707)")
        if c["mscd"] is not None:
            mc = c["mscd"]
            ax.plot(mc["theta"], mc["chi"], color="#009E73", lw=1.2, ls=":", marker="o", ms=2.5, markevery=2, label="MSCD v1.37")
            if c.get("xa_diag") is not None:
                badge = (
                    f"xα=0 vs MS: R={c['R_ms']:.3f} (r={c['r_ms']:.3f})\n"
                    f"xα=0.707 vs MS: R={c['xa_diag']['R_vs_ms']:.4f}\n"
                    f"vs MSCD: r={mc['r_vs_jax']:.3f}"
                )
            else:
                badge = (
                    f"vs MsSpec: R={c['R_ms']:.3f} (r={c['r_ms']:.3f})\n"
                    f"vs EDAC: R={c['R_ed']:.3f} (r={c['r_ed']:.3f})\n"
                    f"vs MSCD: r={mc['r_vs_jax']:.3f}"
                )
        else:
            badge = (
                f"vs MsSpec: R={c['R_ms']:.3f} (r={c['r_ms']:.3f})\n"
                f"vs EDAC: R={c['R_ed']:.3f} (r={c['r_ed']:.3f})"
            )
        ax.set_title(f"{mat}(001) — 200 eV", fontsize=11, fontweight="bold", pad=6)
        ax.set_xlabel("Polar angle θ (deg)")
        ax.set_ylabel("Anisotropy χ(θ)")
        ax.set_xlim(0, 80)
        y_min, y_max = ax.get_ylim()
        ax.set_ylim(y_min, y_max + 0.35 * (y_max - y_min))
        ax.text(
            0.03, 0.96, badge,
            transform=ax.transAxes, va="top", ha="left", fontsize=7.8,
            bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#cccccc", alpha=0.92),
        )
        ax.grid(True, alpha=0.25)

    # Panel 6: Legend & method summary
    ax_leg = axes.flat[5]
    ax_leg.axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    ax_leg.legend(handles, labels, loc="upper left", frameon=True, fontsize=9.5, edgecolor="#cccccc")
    # Add Cu/Ni xalpha=0.707 forensic bars in panel (c) note + plot note in panel (6)
    note = (
        "Layer-2 Independent Setup\n"
        "• JAXspec: V_C + Re Σ_HL (xα = 0.0)\n"
        "  exact complex h_l(k̃ r), seed = 0\n"
        "  zero Phagen / MsSpec input files\n"
        "• Cu & Ni forensic note: legacy\n"
        "  PHAGEN double-counted Xα=0.707+HL\n"
        "  (Δk ≈ +0.09 Å⁻¹); setting xα=0.707\n"
        "  drops R to 0.0032 (Cu) / 0.0006 (Ni)\n"
        "• MSCD v1.37: shipped ps*.txt,\n"
        "  RA-3, msorder=8 (TPP-2M IMFP,\n"
        "  pol 55°, Cu/Ni 16 at. ellipsoid)"
    )
    ax_leg.text(
        0.02, 0.56, note, transform=ax_leg.transAxes, va="top", ha="left",
        fontsize=8.6, linespacing=1.45,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#f7f9fb", edgecolor="#cccccc"),
    )
    fig.suptitle(
        "Independent 4-Code Metal Grounding: JAXspec (V_C + Σ_HL, complex h_l) vs MsSpec, EDAC & MSCD",
        fontsize=12.5, fontweight="bold",
    )
    out = OUT_DIR / "independent_metals_4codes.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Saved {out}")


def plot_compounds(curves: dict, phd_curves: dict, sbag_curve: dict):
    apply_publication_style()
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.6), constrained_layout=True)

    # Top row: MgO, SiC, GaAs
    for ax, mat in zip(axes[0], ["MgO", "SiC", "GaAs"]):
        c = curves[mat]
        th = c["theta"]
        ax.plot(th, c["chi_ms"], color="#222222", lw=1.7, label="MsSpec")
        ax.plot(th, c["chi_ed"], color="#D55E00", lw=1.35, ls="--", label="EDAC")
        ax.plot(th, c["chi_jax"], color="#0072B2", lw=1.6, alpha=0.9, label="JAXspec (indep.)")
        ax.set_title(f"{mat} — 200 eV", fontsize=11, fontweight="bold", pad=6)
        ax.set_xlabel("Polar angle θ (deg)")
        ax.set_ylabel("Anisotropy χ(θ)")
        ax.set_xlim(0, 80)
        y_min, y_max = ax.get_ylim()
        ax.set_ylim(y_min, y_max + 0.30 * (y_max - y_min))
        ax.text(
            0.03, 0.96,
            f"vs MsSpec: R={c['R_ms']:.3f} (r={c['r_ms']:.3f})\nvs EDAC: R={c['R_ed']:.3f} (r={c['r_ed']:.3f})",
            transform=ax.transAxes, va="top", ha="left", fontsize=7.8,
            bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#cccccc", alpha=0.92),
        )
        ax.grid(True, alpha=0.25)
        if mat == "MgO":
            ax.legend(loc="lower right", fontsize=8.0, frameon=True)

    # Bottom left & middle: O 1s PhD (0, 45) & (20, 45)
    for ax, key in zip(axes[1, :2], ["(0, 45)", "(20, 45)"]):
        pc = phd_curves[key]
        ax.plot(pc["k"], pc["chi_ed"], color="#D55E00", lw=1.5, ls="--", label="EDAC (o8, refr)")
        ax.plot(pc["k"], pc["chi_jax"], color="#0072B2", lw=1.5, label="JAXspec/RTR (64E)")
        ax.set_title(f"O 1s PhD — {key} (v13)", fontsize=11, fontweight="bold", pad=6)
        ax.set_xlabel("Wavevector k (Å⁻¹)")
        ax.set_ylabel("χ(k) (poly-3 bg)")
        y_min, y_max = ax.get_ylim()
        ax.set_ylim(y_min, y_max + 0.28 * (y_max - y_min))
        ax.text(
            0.03, 0.96, f"R={pc['R']:.3f} (r={pc['r']:.3f})",
            transform=ax.transAxes, va="top", ha="left", fontsize=8.2,
            bbox=dict(boxstyle="round,pad=0.26", facecolor="white", edgecolor="#cccccc", alpha=0.92),
        )
        ax.grid(True, alpha=0.25)
        if key == "(0, 45)":
            ax.legend(loc="lower right", fontsize=8.0, frameon=True)

    # Bottom right: Sb/Ag(111) 45 eV dual-channel
    ax = axes[1, 2]
    ax.plot(sbag_curve["phi"], sbag_curve["chi_ms"], color="#222222", lw=1.7, label="MsSpec (45 eV)")
    ax.plot(sbag_curve["phi"], sbag_curve["chi_ex_cx"], color="#009E73", lw=1.25, ls="--", label="JAXspec (Phagen, cx h_l)")
    ax.plot(sbag_curve["phi"], sbag_curve["chi_ind"], color="#0072B2", lw=1.55, alpha=0.9, label="JAXspec (standalone)")
    ax.set_title("Sb/Ag(111) 4d — 45 eV (l_i=2)", fontsize=11, fontweight="bold", pad=6)
    ax.set_xlabel("Azimuth φ (deg)")
    ax.set_ylabel("Anisotropy χ(φ)")
    y_min, y_max = ax.get_ylim()
    ax.set_ylim(y_min, y_max + 0.34 * (y_max - y_min))
    ax.text(
        0.03, 0.96,
        f"Standalone vs MS: R={sbag_curve['R_ind']:.3f} (r={sbag_curve['r_ind']:.3f})\n"
        f"Phagen+cx vs MS: R={sbag_curve['R_ex_cx']:.4f}\n"
        f"gmres_gpu(cx): {sbag_curve['gmres_iters']} it, res={sbag_curve['gmres_res']:.1e}",
        transform=ax.transAxes, va="top", ha="left", fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.26", facecolor="white", edgecolor="#cccccc", alpha=0.92),
    )
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower right", fontsize=7.6, frameon=True)

    fig.suptitle(
        "Compounds, O 1s Energy-Scan PhD & Low-Energy Dual-Channel Sb/Ag(111) (45 eV)",
        fontsize=12.5, fontweight="bold",
    )
    out = OUT_DIR / "independent_compounds_4codes.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Saved {out}")


def plot_phases_and_summary(rows: list[dict], phase_data: dict, phase_curves: dict):
    apply_publication_style()
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.6), constrained_layout=True)

    # (a) Cu Re(delta_l) vs k (l=0..4)
    ax = axes[0, 0]
    cu = phase_curves["Cu"]
    colors = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00"]
    for l in range(5):
        ref_curve = cu["d_feff"][:, l].real
        jax_aligned = align_mod_pi(cu["d_jax"][:, l], interp_complex(cu["k_jax"], cu["k_feff"], ref_curve).real)
        mscd_aligned = align_mod_pi(cu["d_mscd"][:, l], interp_complex(cu["k_mscd"], cu["k_feff"], ref_curve).real)
        m_f = (cu["k_feff"] >= 3.8) & (cu["k_feff"] <= 12.2)
        m_m = (cu["k_mscd"] >= 3.8) & (cu["k_mscd"] <= 12.2)
        ax.plot(cu["k_feff"][m_f], ref_curve[m_f], color=colors[l], lw=1.5, ls="-", label=f"l={l}" if l >= 0 else None)
        ax.plot(cu["k_jax"], jax_aligned, color=colors[l], marker="o", ms=4.5, ls="none")
        ax.plot(cu["k_mscd"][m_m], mscd_aligned[m_m], color=colors[l], lw=1.1, ls="--", alpha=0.8)
    ax.set_title("(a) Cu Phase Shifts δ_l(k): FEFF6L (—), MSCD (--), JAXspec (●)", fontsize=10.2, fontweight="bold", pad=6)
    ax.set_xlabel("Wavevector k (Å⁻¹)")
    ax.set_ylabel("Re δ_l (rad)")
    ax.set_xlim(3.8, 12.2)
    ax.legend(ncol=5, loc="lower right", fontsize=8.0, frameon=True)
    ax.grid(True, alpha=0.25)

    # (b) 200 eV delta_l (l=0..4) across Cu, Fe, O(MgO): aligned to FEFF6L
    ax = axes[0, 1]
    l_idx = np.arange(5)
    offsets = {"Cu": 0.0, "Fe": 2.2, "MgO": 4.4}
    labels_done = set()
    for mat, off in offsets.items():
        pd = phase_data[mat]
        key_f = "O_MgO" if mat == "MgO" else mat
        fc = phase_curves[key_f]
        k0 = 7.2453
        d_f = interp_complex(k0, fc["k_feff"], fc["d_feff"]).real
        d_m = align_mod_pi(interp_complex(k0, fc["k_mscd"], fc["d_mscd"]).real, d_f)
        d_j = align_mod_pi(pd["jax_delta"][:5], d_f)
        d_p = align_mod_pi(pd["phagen_delta"][:5], d_f)
        ax.plot(l_idx, d_f + off, color="#222222", marker="s", ms=4.5, lw=1.2, label="FEFF6L" if "F" not in labels_done else None)
        ax.plot(l_idx, d_j + off, color="#0072B2", marker="o", ms=5.0, ls="none", label="JAXspec (V_C+Σ_HL)" if "J" not in labels_done else None)
        ax.plot(l_idx, d_p + off, color="#D55E00", marker="^", ms=4.8, ls="none", label="Phagen" if "P" not in labels_done else None)
        ax.plot(l_idx, d_m + off, color="#009E73", marker="x", ms=5.5, ls="none", label="MSCD (ps*.txt)" if "M" not in labels_done else None)
        lbl = "O (MgO)" if mat == "MgO" else mat
        ax.text(4.15, d_f[-1] + off + 0.12, f"{lbl} (+{off:.1f})" if off > 0 else lbl, fontsize=8.3, fontweight="bold")
        labels_done.update(["F", "J", "P", "M"])
    ax.set_title("(b) 200 eV Partial-Wave δ_l (l = 0..4, branch-aligned)", fontsize=10.2, fontweight="bold", pad=6)
    ax.set_xlabel("Angular momentum l")
    ax.set_ylabel("Re δ_l + offset (rad)")
    ax.set_xticks(l_idx)
    ax.set_xlim(-0.25, 4.95)
    ax.set_ylim(-2.95, 5.95)
    ax.legend(loc="lower left", fontsize=7.8, ncol=2, frameon=True, framealpha=0.95)
    ax.grid(True, alpha=0.25)

    # (c) Two-Layer Verification Summary Bar Chart (log scale R)
    ax = axes[1, 0]
    crystals = [r for r in rows if r["category"] in ("metal", "oxide", "semiconductor")]
    names = [r["case"] for r in crystals]
    x = np.arange(len(names))
    w = 0.21
    l1_vals = [float(r["L1_R_msspec"]) if r["L1_R_msspec"] != "" else np.nan for r in crystals]
    l2_ms = [float(r["L2_R_vs_msspec"]) for r in crystals]
    l2_ed = [float(r["L2_R_vs_edac"]) for r in crystals]
    ed_ms = [float(r["EDAC_vs_MsSpec_R"]) for r in crystals]
    ax.bar(x - 1.5 * w, l1_vals, width=w, color="#009E73", label="L1: Exact vs MsSpec")
    ax.bar(x - 0.5 * w, ed_ms, width=w, color="#777777", label="Peer: EDAC vs MsSpec")
    ax.bar(x + 0.5 * w, l2_ms, width=w, color="#0072B2", label="L2: Indep. vs MsSpec")
    ax.bar(x + 1.5 * w, l2_ed, width=w, color="#D55E00", label="L2: Indep. vs EDAC")
    # Overlay Cu/Ni xalpha=0.707 forensic dots
    xa_x = [i + 0.5 * w for i, r in enumerate(crystals) if r.get("xalpha0707_R_vs_msspec", "") != ""]
    xa_y = [float(r["xalpha0707_R_vs_msspec"]) for r in crystals if r.get("xalpha0707_R_vs_msspec", "") != ""]
    if xa_x:
        ax.scatter(xa_x, xa_y, color="#9467bd", marker="D", s=34, zorder=6, edgecolor="white", lw=0.5, label="L2 (xα=0.707) vs MsSpec")
    ax.set_yscale("log")
    ax.set_ylim(1e-9, 40.0)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=9)
    ax.set_ylabel("Normalized R-factor (log scale)")
    ax.set_title("(c) Two-Layer Verification Across 8 Crystals", fontsize=10.2, fontweight="bold", pad=6)
    ax.legend(loc="upper center", ncol=2, fontsize=7.2, frameon=True, framealpha=0.95)
    ax.grid(True, axis="y", alpha=0.25)

    # (d) Exact complex h_l(k_tilde r) vs exp(-kappa r) h_l(q r)
    ax = axes[1, 1]
    damp_r = [float(r["R_complex_vs_msspec_damp"]) for r in crystals]
    bars = ax.bar(x, damp_r, width=0.58, color="#CC79A7", edgecolor="#555555", lw=0.6)
    ax.set_yscale("log")
    ymin = min(damp_r) * 0.4
    ymax = max(damp_r) * 5.0
    ax.set_ylim(ymin, ymax)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=9)
    ax.set_ylabel("R(complex h_l vs e⁻ᵅʳ h_l(qr))")
    ax.set_title("(d) Impact of Exact Complex Hankel Propagator (200 eV)", fontsize=10.2, fontweight="bold", pad=6)
    for b, val in zip(bars, damp_r):
        ax.text(b.get_x() + b.get_width() / 2, val * 1.25, f"{val:.1e}", ha="center", va="bottom", fontsize=7.3, rotation=25)
    ax.grid(True, axis="y", alpha=0.25)

    fig.suptitle(
        "Independent Phase Shifts (FEFF6L / MSCD / Phagen / JAXspec) & Two-Layer MT Verification",
        fontsize=12.5, fontweight="bold",
    )
    out = OUT_DIR / "independent_phases_feff_psrm.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Saved {out}")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    layer1 = load_layer1()
    c_rows, curves, phase_data = run_crystals(layer1)
    phase_curves = run_cu_phase_curves()
    phd_row, phd_curves = run_phd_o1s(layer1)
    sbag_row, sbag_curve = run_sbag_45ev_standalone(layer1)

    rows = c_rows + [phd_row, sbag_row]

    # Compute scalar phase shift RMSE table (l=0..4, 200 eV)
    phase_summary = {}
    for mat in ["Cu", "Fe", "MgO"]:
        pd = phase_data[mat]
        fc = phase_curves["O_MgO" if mat == "MgO" else mat]
        k0 = 7.2453
        d_f = interp_complex(k0, fc["k_feff"], fc["d_feff"]).real
        d_m = align_mod_pi(interp_complex(k0, fc["k_mscd"], fc["d_mscd"]).real, d_f)
        d_j = align_mod_pi(pd["jax_delta"][:5], d_f)
        d_p = align_mod_pi(pd["phagen_delta"][:5], d_f)
        phase_summary[mat] = {
            "sym": pd["sym"],
            "jax_vs_feff_rmse_rad": float(np.sqrt(np.mean((d_j - d_f) ** 2))),
            "jax_vs_phagen_rmse_rad": float(np.sqrt(np.mean((d_j - d_p) ** 2))),
            "jax_vs_mscd_rmse_rad": float(np.sqrt(np.mean((d_j - d_m) ** 2))),
            "feff_vs_mscd_rmse_rad": float(np.sqrt(np.mean((d_f - d_m) ** 2))),
            "jax_delta_0_4": [float(x) for x in d_j],
            "feff_delta_0_4": [float(x) for x in d_f],
            "phagen_delta_0_4": [float(x) for x in d_p],
            "mscd_delta_0_4": [float(x) for x in d_m],
        }
        print(
            f"[Phase {mat:3s} ({pd['sym']})] RMSE(rad): "
            f"JAX-FEFF={phase_summary[mat]['jax_vs_feff_rmse_rad']:.3f}, "
            f"JAX-Phagen={phase_summary[mat]['jax_vs_phagen_rmse_rad']:.3f}, "
            f"JAX-MSCD={phase_summary[mat]['jax_vs_mscd_rmse_rad']:.3f}, "
            f"FEFF-MSCD={phase_summary[mat]['feff_vs_mscd_rmse_rad']:.3f}"
        )

    # Save JSON + CSV
    save_result_json(
        OUT_DIR / "bench_grounding_independent.json",
        {
            "description": "Sprint 2B Independent Physics Default (V_C+Sigma_HL, xalpha=0, complex h_l) & 5-Code MT Grounding",
            "rows": rows,
            "phase_summary_200eV": phase_summary,
        },
    )
    fieldnames = sorted({k for r in rows for k in r.keys()})
    with (OUT_DIR / "bench_grounding_independent.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"Saved {OUT_DIR / 'bench_grounding_independent.json'} and .csv")

    plot_metals(curves)
    plot_compounds(curves, phd_curves, sbag_curve)
    plot_phases_and_summary(rows, phase_data, phase_curves)


if __name__ == "__main__":
    main()
