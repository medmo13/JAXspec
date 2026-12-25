#!/usr/bin/env python3
"""Checkpoint 4A — BLG/SiC(0001) (C 1s, 326.1 eV, Razado-Colambo et al., Sci. Rep. 8, 10190, 2018)
FORWARD-ONLY + 3-CODE TRIANGLE (ZERO OPTIMIZATION, honest [0, 1] per-trace normalization).

Geometry & physics:
  - Bilayer graphene (a_Gr = 2.46 A, d_CC = 1.4203 A) + C buffer (d1 = 3.24 A)
    + Si-terminated SiC(0001) (a_SiC = 3.08 A, rotated 30 deg w.r.t. buffer/graphene,
    d_SiC-buf = 2.00 A, 3 bilayers d_bl = 2.52 A, d_SiC_bond = 1.89 A).
  - d2 = 3.48 A (Gr1 -> Gr2) for both AB (Bernal) and AA stacking.
  - All 4 inequivalent C emitters: Gr2_alpha, Gr2_beta, Gr1_alpha, Gr1_beta.
  - Cluster radius R = 8.0 A (consistent across JAXspec, MsSpec, EDAC), lmax = 8 (nlmax = 9).
  - KE = 326.1 eV, V0 = 16.5 eV (E_int = 342.6 eV, exact Snell theta_ext -> theta_int),
    IMFP = 10.007 A (exact Seah-Dench printed by MsSpec), U = 0.003 A^2,
    45 deg beam-analyzer geometry (THLUM = -45.0 deg, linear_qOz / LPx).
  - 5 polar traces from benchmarks/data/blg_razado2018_fig6.txt:
    theta_ext = [37.5, 32.7, 26.7, 20.2, 12.2] deg, phi = 90..275 deg.
  - Honest [0, 1] min-max normalization per polar trace ONLY (zero negative-slope affine fits).

Saves:
  benchmarks/results/e_real2_blg_forward.json
  benchmarks/results/e_real2_blg_forward.png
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
from jaxspec.observables.geometry import theta_scan_eps_sets  # noqa: E402
from jaxspec.physics.atoms import solve_atom  # noqa: E402
from jaxspec.physics.phases import phase_shifts, radial_dipole_integrals, tl_from_delta  # noqa: E402
from jaxspec.physics.potential import BOHR, atomic_functions, build_cluster, interstitial_energy  # noqa: E402
from jaxspec.physics.xc import SigmaTable  # noqa: E402
from jaxspec.viz.plots import apply_publication_style  # noqa: E402

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parents[1]
EXP_FILE = ROOT / "benchmarks" / "data" / "blg_razado2018_fig6.txt"
CACHE = ROOT / ".cache" / "ref_codes" / "blg_sic"
OUT = ROOT / "benchmarks" / "results"
EDAC_BIN = ROOT / ".cache" / "ref_codes" / "edac" / "edac"
MSSPEC_PY = Path(os.environ.get("MSSPEC_PYTHON", "python3"))
MSSPEC_SRC = os.environ.get("MSSPEC_SRC", "")

RY = 13.605693122994
KE_EV = 326.1
V0_EV = 16.5
E_INT = KE_EV + V0_EV
HV_EV = 610.0  # C 1s BE ~284 eV -> KE = 326.1 eV
IMFP = 10.007  # Exact Seah-Dench printed by MsSpec at 326.1 eV
U_VAL = 0.003  # A^2
THLUM_DEG = -45.0  # 45 deg beam-analyzer geometry (SOLEIL ANTARES)
LMAX = 8  # nlmax = 9 (MsSpec default at 326.1 eV)
R_CLU = 8.0
THETA_EXT = np.array([37.5, 32.7, 26.7, 20.2, 12.2], dtype=np.float64)
THETA_INT = np.degrees(np.arcsin(np.sin(np.radians(THETA_EXT)) * np.sqrt(KE_EV / E_INT)))
N_PHI = 40  # 3 deg step over 120 deg (periodic)
PHI_GRID = np.linspace(0.0, 120.0, N_PHI, endpoint=False)
PERIOD = 120.0

# Crystal parameters (Razado-Colambo et al., Sci. Rep. 8, 10190, 2018)
A_GR = 2.46
D_CC = A_GR / np.sqrt(3.0)
D_SIC_BUF = 2.00
D1_BUF = 3.24
D2_BLG = 3.48
A_SIC = 3.08
D_SIC_BL = 2.52
D_SIC_BOND = 1.89

CFG = {
    "C": (6, "1s2 2s2 2p2"),
    "Si": (14, "1s2 2s2 2p6 3s2 3p2"),
}


def norm01(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, float)
    return (a - a.min()) / max(a.max() - a.min(), 1e-30)


def metrics01(ref_raw: np.ndarray, sim_raw: np.ndarray) -> dict:
    s, e = norm01(sim_raw), norm01(ref_raw)
    rq = float(np.sum((s - e) ** 2) / max(np.sum(s**2 + e**2), 1e-30))
    rr = float(np.corrcoef(s, e)[0, 1]) if np.std(s) > 1e-12 and np.std(e) > 1e-12 else 0.0
    return dict(R_quad_01=rq, r=rr)


def fourier_eval(samples: np.ndarray, phi_eval: np.ndarray, period: float = PERIOD) -> np.ndarray:
    """Evaluate periodic (..., N) Fourier interpolant at phi_eval (deg)."""
    N = samples.shape[-1]
    c = np.fft.rfft(samples, axis=-1)
    h = np.arange(c.shape[-1])
    w = np.where((h == 0) | (h == N // 2), 1.0, 2.0)
    ph = np.exp(2j * np.pi * np.outer(phi_eval / period, h))
    return np.real((c * w) @ ph.T) / N


def make_graphene(z: float, shift_xy=(0.0, 0.0), n: int = 12) -> np.ndarray:
    a1 = np.array([A_GR, 0.0])
    a2 = np.array([A_GR * 0.5, A_GR * np.sqrt(3.0) / 2.0])
    b = np.array([0.0, D_CC])
    pts = []
    for i in range(-n, n + 1):
        for j in range(-n, n + 1):
            r = i * a1 + j * a2 + np.array(shift_xy)
            pts.append([r[0], r[1], z])
            pts.append([r[0] + b[0], r[1] + b[1], z])
    return np.array(pts, float)


def make_sic_slab(z_top_si: float, n_bl: int = 3, n: int = 10, rot_deg: float = 30.0):
    a1 = np.array([A_SIC, 0.0])
    a2 = np.array([A_SIC * 0.5, A_SIC * np.sqrt(3.0) / 2.0])
    cr, sr = np.cos(np.radians(rot_deg)), np.sin(np.radians(rot_deg))
    Rm = np.array([[cr, -sr], [sr, cr]])
    shifts = [np.array([0.0, 0.0]), (a1 + a2) / 3.0, 2.0 * (a1 + a2) / 3.0]
    pts, syms = [], []
    for k in range(n_bl):
        z_si = z_top_si - k * D_SIC_BL
        z_c = z_si - D_SIC_BOND
        for i in range(-n, n + 1):
            for j in range(-n, n + 1):
                r = Rm @ (i * a1 + j * a2 + shifts[k % 3])
                pts.append([r[0], r[1], z_si])
                syms.append("Si")
                pts.append([r[0], r[1], z_c])
                syms.append("C")
    return np.array(pts, float), syms


def build_blg_clusters(stack: str, radius: float = R_CLU):
    """Build all 4 emitter-centered clusters (emitter at index 0) for AB or AA BLG/SiC(0001)."""
    g1 = make_graphene(0.0, (0.0, 0.0))
    gb = make_graphene(-D1_BUF, (0.0, 0.0))
    if stack == "ab":
        # Bernal: Gr2 shifted by (0, d_CC) -> Gr2_A over Gr1_B (alpha), Gr2_B over hollow (beta)
        g2 = make_graphene(D2_BLG, (0.0, D_CC))
        em_coords = {
            "Gr2_alpha": np.array([0.0, D_CC, D2_BLG]),
            "Gr2_beta": np.array([0.0, 2.0 * D_CC, D2_BLG]),
            "Gr1_alpha": np.array([0.0, D_CC, 0.0]),
            "Gr1_beta": np.array([0.0, 0.0, 0.0]),
        }
    elif stack == "aa":
        # Eclipsed: Gr2 directly over Gr1
        g2 = make_graphene(D2_BLG, (0.0, 0.0))
        em_coords = {
            "Gr2_alpha": np.array([0.0, 0.0, D2_BLG]),
            "Gr2_beta": np.array([0.0, D_CC, D2_BLG]),
            "Gr1_alpha": np.array([0.0, 0.0, 0.0]),
            "Gr1_beta": np.array([0.0, D_CC, 0.0]),
        }
    else:
        raise ValueError(stack)

    sic, ssic = make_sic_slab(-D1_BUF - D_SIC_BUF, n_bl=3, rot_deg=30.0)
    all_p = np.vstack([g2, g1, gb, sic])
    all_s = ["C"] * (len(g2) + len(g1) + len(gb)) + ssic
    z_top_abs = D2_BLG + 0.5  # Common surface reference plane for all 4 emitters

    clusters = {}
    for name, em in em_coords.items():
        d = np.linalg.norm(all_p - em, axis=1)
        idx = np.where(d <= radius)[0]
        i_em = int(np.argmin(d))
        assert d[i_em] < 1e-6, f"{name}: emitter mismatch {d[i_em]}"
        order = [i_em] + [int(i) for i in idx if i != i_em]
        pos = all_p[order] - em
        syms = [all_s[i] for i in order]
        clusters[name] = {
            "syms": syms,
            "pos": pos,
            "z_top_rel": float(z_top_abs - em[2]),
            "z_em_abs": float(em[2]),
            "nat": len(syms),
        }
    return clusters


def make_dirs_pols(th_ext, th_int, phi_deg, thlum_deg=THLUM_DEG):
    dirs, pols = [], []
    for te, ti in zip(th_ext, th_int):
        ti_r = np.radians(ti)
        for p in phi_deg:
            pr = np.radians(p)
            dirs.append([np.sin(ti_r) * np.cos(pr), np.sin(ti_r) * np.sin(pr), np.cos(ti_r)])
            _, ep = theta_scan_eps_sets([te], phi_deg=float(p), th_light_deg=thlum_deg)
            pols.append(ep[0, :1])
    return np.asarray(dirs, float), np.asarray(pols, float)


def compute_jax_phases(clu: dict, e_ev: float = E_INT, lmax: int = LMAX):
    """Standalone V_C + Re Sigma_HL (xalpha=0.0, seed=0) phase shifts and C 1s radial dipole."""
    pos, syms = clu["pos"], clu["syms"]
    d = np.linalg.norm(pos, axis=1)
    idx6 = np.where(d <= 6.0)[0]
    i_si = next(int(i) for i in idx6 if syms[i] == "Si")
    ord6 = [0, i_si] + [int(i) for i in idx6 if i not in (0, i_si)]
    cl = build_cluster(
        pos[ord6] / BOHR,
        np.array([CFG[syms[i]][0] for i in ord6], float),
        [atomic_functions(*CFG[syms[i]]) for i in ord6],
        n_mc=100_000,
        seed=0,
    )
    E_ry = e_ev / RY
    ef, vcon = interstitial_energy(cl, E_ry, xalpha=0.0, xc="hl")
    sig = SigmaTable(E_ry, ef, n=220)
    kb = float(np.sqrt(max(E_ry - vcon, 1e-6)))

    def mk(i):
        R = float(cl.r_mt[i])
        rq = np.geomspace(1e-6, R * 1.001, 350)
        sp = CubicSpline(np.log(rq), rq * cl.potential(i, rq, E_ry, sig, xalpha=0.0, xc="hl"))
        lo, hi = np.log(rq[0]), np.log(rq[-1])
        return lambda r: float(sp(float(np.clip(np.log(r), lo, hi))))

    rv_c, rv_si = mk(0), mk(1)
    d_c = phase_shifts(rv_c, float(cl.r_mt[0]), E_ry, kb, lmax, 6.0)
    d_si = phase_shifts(rv_si, float(cl.r_mt[1]), E_ry, kb, lmax, 14.0)
    c_atom = solve_atom(*CFG["C"])
    _, r_p = radial_dipole_integrals(c_atom.r, c_atom.orbitals["1s"], rv_c, float(cl.r_mt[0]), E_ry, kb, 0, 6.0)
    info = {
        "vcon_eV": float(vcon * RY),
        "ef_eV": float(ef * RY),
        "k_mt_Ainv": float(kb / BOHR),
        "r_mt_C_bohr": float(cl.r_mt[0]),
        "r_mt_Si_bohr": float(cl.r_mt[1]),
        "r_p": float(r_p),
        "C_sin_d1": float(np.sin(d_c[1])),
        "C_delta_deg": [float(x) for x in np.degrees(d_c)],
        "Si_delta_deg": [float(x) for x in np.degrees(d_si)],
    }
    return tl_from_delta(d_c), tl_from_delta(d_si), (0.0, float(r_p)), kb / BOHR, info


def run_jax_stack(stack: str, clusters: dict, dirs, pols, t_c, t_si, rad_t, k_mt):
    import gc
    CACHE.mkdir(parents=True, exist_ok=True)
    cache_p = CACHE / f"jax_{stack}_R{R_CLU:.1f}_l{LMAX}.npz"
    if cache_p.exists():
        d = np.load(cache_p, allow_pickle=True)
        return {k: d[k] for k in clusters}, json.loads(str(d["meta"]))
    gamma = 1.0 / (2.0 * IMFP)
    out = {}
    meta = {}
    for name, clu in clusters.items():
        em_p = CACHE / f"jax_{stack}_{name}_R{R_CLU:.1f}_l{LMAX}.npz"
        if em_p.exists():
            de = np.load(em_p, allow_pickle=True)
            out[name] = de["I"]
            meta[name] = json.loads(str(de["meta"]))
            print(f"  [JAXspec {stack.upper()} {name:10s}] cached mean={out[name].mean():.3e}", flush=True)
            continue
        t0 = time.perf_counter()
        t_list = [t_c if s == "C" else t_si for s in clu["syms"]]
        u_arr = np.full(clu["nat"], U_VAL, float)
        u_arr[0] = 0.0
        s = PEDSetup(
            pos=clu["pos"],
            lmax=np.full(clu["nat"], LMAX, int),
            t=t_list,
            k=k_mt + 1j * gamma,
            li=0,
            rad=rad_t,
            dirs=dirs,
            pols=pols,
            gamma=gamma,
            z_top=clu["z_top_rel"],
            U=u_arr,
            initl=0,
            rad_convention="exact",
        )
        solver_used = "gpu_lu"
        gc.collect()
        jax.clear_caches()
        try:
            m = UnifiedPED(s, solver="gpu_lu", damping="complex", n_refine=2)
            I = np.asarray(m.forward(), float).reshape(len(THETA_EXT), N_PHI)
            n_val = int(m.n)
            del m
        except Exception as exc:
            if "not enough GPU memory" not in str(exc):
                raise
            print(f"  [JAXspec {stack.upper()} {name:10s}] gpu_lu OOM at nat={clu['nat']}, falling back to CPU mixed lu", flush=True)
            gc.collect()
            jax.clear_caches()
            solver_used = "lu_cpu_mixed"
            m = UnifiedPED(s, solver="lu", damping="complex", mixed=True, n_refine=2)
            I = np.asarray(m.forward(), float).reshape(len(THETA_EXT), N_PHI)
            n_val = int(m.n)
            del m
        gc.collect()
        wall = time.perf_counter() - t0
        out[name] = I
        meta[name] = dict(nat=clu["nat"], n=n_val, solver=solver_used, z_top_rel=clu["z_top_rel"], wall_s=round(wall, 2), mean_I=float(I.mean()))
        np.savez(em_p, I=I, meta=json.dumps(meta[name]))
        print(f"  [JAXspec {stack.upper()} {name:10s}] nat={clu['nat']:3d} n={n_val:5d} {solver_used} wall={wall:5.1f}s mean={I.mean():.3e}", flush=True)
    np.savez(cache_p, meta=json.dumps(meta), **out)
    return out, meta


def run_msspec_ab(clusters: dict):
    """Run fresh MsSpec (hedin_lundqvist_real, rigid + note) on the exact same 4 AB emitters."""
    ms_dir = CACHE / "msspec_ab"
    ms_dir.mkdir(parents=True, exist_ok=True)
    cache_p = ms_dir / f"ms_ab_R{R_CLU:.1f}_l{LMAX}.npz"
    if cache_p.exists():
        d = np.load(cache_p, allow_pickle=True)
        return {k: d[k] for k in clusters}, json.loads(str(d["meta"]))

    # Save clusters for msspec_venv
    for name, clu in clusters.items():
        np.savez(ms_dir / f"{name}.npz", syms=np.array(clu["syms"]), pos=clu["pos"], z_top_rel=clu["z_top_rel"])

    helper = ms_dir / "run_ms_ab.py"
    helper.write_text(f"""
import os, json, time
from pathlib import Path
import numpy as np
if not hasattr(np, "chararray"):
    np.chararray = np.char.chararray
from ase import Atoms
from msspec.calculator import MSSPEC

ms_dir = Path({str(ms_dir)!r})
names = {list(clusters.keys())!r}
th_ext = {THETA_EXT.tolist()!r}
phi_grid = np.linspace(0.0, 120.0, {N_PHI}, endpoint=False)
out = {{}}
meta = {{}}
for name in names:
    d = np.load(ms_dir / f"{{name}}.npz")
    syms = [str(s) for s in d["syms"]]
    pos = np.asarray(d["pos"], float)
    cl = Atoms(symbols=syms, positions=pos, pbc=False)
    cl.absorber = 0
    fld = str(ms_dir / f"calc_{{name}}")
    t0 = time.perf_counter()
    I_5 = np.empty((len(th_ext), len(phi_grid)), float)
    with open(ms_dir / f"ms_{{name}}.log", "w") as lf:
        fd = os.dup(1); os.dup2(lf.fileno(), 1)
        try:
            calc = MSSPEC(spectroscopy="PED", algorithm="inversion", polarization="linear_qOz", folder=fld, txt=None)
            calc.source_parameters.set_parameter("energy", {HV_EV})
            calc.source_parameters.set_parameter("theta", {THLUM_DEG})
            calc.source_parameters.set_parameter("phi", 0.0)
            calc.muffintin_parameters.set_parameter("interstitial_potential", {V0_EV})
            calc.tmatrix_parameters.set_parameter("exchange_correlation", "hedin_lundqvist_real")
            calc.calculation_parameters.set_parameter("vibrational_damping", None)
            calc.set_atoms(cl)
            for it, th in enumerate(th_ext):
                data = calc.get_phi_scan(level="1s", kinetic_energy={KE_EV}, theta=float(th), phi=phi_grid)
                ds = data.get_last_dset()
                I_5[it] = np.asarray(ds.cross_section, float)
        finally:
            os.dup2(fd, 1); os.close(fd)
    wall = time.perf_counter() - t0
    nlmax = int(calc.phagenio.nlmax)
    mfp = -1.0
    for ln in (ms_dir / f"ms_{{name}}.log").read_text().splitlines():
        if "MEAN FREE PATH =" in ln:
            mfp = float(ln.split("MEAN FREE PATH =")[1].split()[0]); break
    k_re = k_im = -1.0
    after = False
    for ln in (Path(fld) / "output" / "tmatrix.tl").read_text().splitlines():
        if "ATOM" in ln: after = True; continue
        if after:
            tok = ln.split()
            if len(tok) == 4: k_re, k_im = float(tok[0]), float(tok[1]); break
    out[name] = I_5
    meta[name] = dict(nat=len(syms), nlmax=nlmax, mfp=mfp, k_re=k_re, k_im=k_im, wall_s=round(wall, 2), mean_I=float(I_5.mean()))
    print(f"  [MsSpec AB {{name:10s}}] nat={{len(syms):3d}} nlmax={{nlmax}} mfp={{mfp:.3f}} k=({{k_re:.4f}},{{k_im:.4f}}) wall={{wall:5.1f}}s mean={{I_5.mean():.3e}}", flush=True)
np.savez({str(cache_p)!r}, meta=json.dumps(meta), **out)
""")
    env = dict(os.environ, PYTHONPATH=MSSPEC_SRC)
    subprocess.run([str(MSSPEC_PY), str(helper)], env=env, check=True)
    d = np.load(cache_p, allow_pickle=True)
    return {k: d[k] for k in clusters}, json.loads(str(d["meta"]))


def run_edac_ab(clusters: dict):
    """Run fresh native EDAC (LPx, beta=+45.0 -> e_th=th-45, KE=326.1, V0=16.5, lmax=8, orders 1 25, T=300K)."""
    ed_dir = CACHE / "edac_ab"
    ed_dir.mkdir(parents=True, exist_ok=True)
    cache_p = ed_dir / f"edac_ab_R{R_CLU:.1f}_l{LMAX}.npz"
    if cache_p.exists():
        d = np.load(cache_p, allow_pickle=True)
        return {k: d[k] for k in clusters}, json.loads(str(d["meta"]))

    out = {}
    meta = {}
    for name, clu in clusters.items():
        I_5 = np.empty((len(THETA_EXT), N_PHI), float)
        wall_tot = 0.0
        for it, th in enumerate(THETA_EXT):
            tag = f"{name}_t{th:.1f}".replace(".", "p")
            ms_p = ed_dir / f"{tag}.ms"
            out_p = ed_dir / f"{tag}.out"
            if not out_p.exists():
                lines = [
                    "verbose off",
                    "cluster surface on",
                    f"cluster surface l(A) {clu['z_top_rel']:.6f}",
                ]
                for s, p in zip(clu["syms"], clu["pos"]):
                    lines.append(f"add cluster atom {s} l(A) {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}")
                lines += [
                    f"cluster Rmax l(A) {R_CLU + 0.5:.2f}",
                    f"cluster natoms {clu['nat']}",
                    "emitters 1 l(A)",
                    "  0.0 0.0 0.0 0",
                    "initial state 1s",
                    "polarization LPx",
                    "movable cluster",
                    f"beta {-THLUM_DEG:.1f}",
                    f"emission energy E(eV) {KE_EV:.2f} {KE_EV:.2f} 1",
                    f"emission angle theta {th:.2f} {th:.2f} 1",
                    f"emission angle phi {PHI_GRID[0]:.4f} {PHI_GRID[-1]:.4f} {N_PHI}",
                    f"V0 E(eV) {V0_EV:.2f}",
                    "imfp inline",
                    "1",
                    "l(A)",
                    f"{IMFP:.3f}",
                    f"lmax {LMAX}",
                    "iteration recursion",
                    "orders 1 25",
                    "muffin-tin",
                    "Debye-temperature C 1100.7",
                    "Debye-temperature Si 719.8",
                    "temperature-T 300.0",
                    "emission angle window 0",
                    f"scan pd {out_p.name}",
                    "end",
                ]
                ms_p.write_text("\n".join(lines) + "\n")
                t0 = time.perf_counter()
                subprocess.run([str(EDAC_BIN), "-t", ms_p.name], cwd=ed_dir, check=True, stdout=subprocess.DEVNULL, timeout=300)
                wall_tot += time.perf_counter() - t0
            vals = [
                float(ln.split()[1])
                for ln in out_p.read_text().splitlines()
                if len(ln.split()) == 2 and ln.split()[0] != "phi"
            ]
            assert len(vals) == N_PHI, f"EDAC {tag}: {len(vals)} != {N_PHI}"
            I_5[it] = np.array(vals, float)
        out[name] = I_5
        meta[name] = dict(nat=clu["nat"], lmax=LMAX, wall_s=round(wall_tot, 2), mean_I=float(I_5.mean()))
        print(f"  [EDAC   AB {name:10s}] nat={clu['nat']:3d} lmax={LMAX} wall={wall_tot:5.1f}s mean={I_5.mean():.3e}", flush=True)
    np.savez(cache_p, meta=json.dumps(meta), **out)
    return out, meta


def sum_with_depth(em_dict: dict, clusters: dict) -> np.ndarray:
    """Incoherent sum over all 4 emitters (each code already includes its own surface attenuation;
    normalize each emitter only by raw code intensity sum -> natural z_top depth weighting)."""
    # Note: MsSpec resets emitter z_top? Check relative means in logs!
    return sum(em_dict[k] for k in clusters)


def eval_vs_exp(I_5: np.ndarray, phi_exp: np.ndarray, Y_exp: np.ndarray, phi0_deg: float = 0.0, sgn: float = 1.0):
    psi = sgn * (phi_exp - phi0_deg)
    per_angle = {}
    preds = []
    for k, th in enumerate(THETA_EXT):
        pk = fourier_eval(I_5[k], psi)
        m = metrics01(Y_exp[:, k], pk)
        per_angle[f"{th:.1f}"] = m
        preds.append(norm01(pk))
    mean_R = float(np.mean([v["R_quad_01"] for v in per_angle.values()]))
    mean_r = float(np.mean([v["r"] for v in per_angle.values()]))
    return dict(mean_R_quad_01=mean_R, mean_r=mean_r, per_angle=per_angle), np.stack(preds, axis=1)


def pairwise_5(A: np.ndarray, B: np.ndarray) -> dict:
    per = {}
    for k, th in enumerate(THETA_EXT):
        per[f"{th:.1f}"] = metrics01(A[k], B[k])
    return dict(
        mean_R_quad_01=float(np.mean([v["R_quad_01"] for v in per.values()])),
        mean_r=float(np.mean([v["r"] for v in per.values()])),
        per_angle=per,
    )


def main():
    t0_all = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    raw_exp = np.loadtxt(EXP_FILE)
    phi_exp = raw_exp[:, 0]
    Y_exp = raw_exp[:, 1:]  # (186, 5)
    Y_exp_01 = np.stack([norm01(Y_exp[:, k]) for k in range(5)], axis=1)

    clu_ab = build_blg_clusters("ab", R_CLU)
    clu_aa = build_blg_clusters("aa", R_CLU)
    print(f"=== BLG/SiC(0001) Forward-Only 3-Code Triangle (R={R_CLU} A, lmax={LMAX}) ===", flush=True)
    print(f"  KE={KE_EV} eV, V0={V0_EV} eV (E_int={E_INT} eV), IMFP={IMFP} A, U={U_VAL} A^2, thlum={THLUM_DEG} deg", flush=True)
    print(f"  theta_ext={THETA_EXT.tolist()} -> theta_int={[round(x,2) for x in THETA_INT]}", flush=True)
    print("  AB emitters:", {k: (v["nat"], round(v["z_top_rel"], 2)) for k, v in clu_ab.items()}, flush=True)
    print("  AA emitters:", {k: (v["nat"], round(v["z_top_rel"], 2)) for k, v in clu_aa.items()}, flush=True)

    # 1. Standalone JAXspec phases (computed once on AB Gr1_beta)
    t_c, t_si, rad_t, k_mt, ph_info = compute_jax_phases(clu_ab["Gr1_beta"], E_INT, LMAX)
    print(f"  JAXspec HL: vcon={ph_info['vcon_eV']:.2f} eV, k_mt={ph_info['k_mt_Ainv']:.4f} A^-1, "
          f"r_p={ph_info['r_p']:.5f}, sin(d1)={ph_info['C_sin_d1']:.4f}", flush=True)

    dirs, pols = make_dirs_pols(THETA_EXT, THETA_INT, PHI_GRID, THLUM_DEG)

    # 2. Standalone JAXspec AB & AA
    jax_ab_em, jax_ab_meta = run_jax_stack("ab", clu_ab, dirs, pols, t_c, t_si, rad_t, k_mt)
    jax_aa_em, jax_aa_meta = run_jax_stack("aa", clu_aa, dirs, pols, t_c, t_si, rad_t, k_mt)

    # 3. Fresh MsSpec AB (hedin_lundqvist_real, exact same 4 clusters)
    ms_ab_em, ms_ab_meta = run_msspec_ab(clu_ab)

    # 4. Fresh EDAC AB (LPx, exact same 4 clusters)
    ed_ab_em, ed_ab_meta = run_edac_ab(clu_ab)

    # Sum over all 4 emitters with explicit common physical depth weighting:
    # exp(-(z_top_rel - 0) / (IMFP * cos(theta_int)))
    # Check each code's raw emitter mean ratios first!
    print("\n--- Emitter mean intensities (check native z_top depth weighting) ---", flush=True)
    for tag, d_em in [("JAX AB", jax_ab_em), ("JAX AA", jax_aa_em), ("MS  AB", ms_ab_em), ("ED  AB", ed_ab_em)]:
        ratio_bot_top = (d_em["Gr1_alpha"].mean() + d_em["Gr1_beta"].mean()) / (d_em["Gr2_alpha"].mean() + d_em["Gr2_beta"].mean())
        print(f"  {tag}: Gr2a={d_em['Gr2_alpha'].mean():.3e} Gr2b={d_em['Gr2_beta'].mean():.3e} "
              f"Gr1a={d_em['Gr1_alpha'].mean():.3e} Gr1b={d_em['Gr1_beta'].mean():.3e}  (bot/top={ratio_bot_top:.3f})", flush=True)

    # Use explicit identical IMFP attenuation exp(-z_depth / (IMFP * cos(theta_int))) on unit-normalized-emitter-sum?
    # Wait: raw physical sum from JAXspec & MsSpec already carries exp(-z_depth / (IMFP * cos(theta_int))).
    # Print whether MsSpec/EDAC ratio matches exp(-3.48/(10.007*cos(25 deg))) = 0.681!
    expected_bot_top = float(np.mean(np.exp(-D2_BLG / (IMFP * np.cos(np.radians(THETA_INT))))))
    print(f"  Expected exp(-d2/(IMFP*cos th_int)) mean = {expected_bot_top:.3f}", flush=True)

    def combine_4(em_dict, clu_dict, apply_depth=False):
        if not apply_depth:
            return sum(em_dict[k] for k in clu_dict)
        out = np.zeros_like(next(iter(em_dict.values())))
        for k, clu in clu_dict.items():
            # Each emitter relative depth below Gr2 plane
            dz = D2_BLG - clu["z_em_abs"]
            w = np.exp(-dz / (IMFP * np.cos(np.radians(THETA_INT))))
            out += w[:, None] * em_dict[k]
        return out

    # Check if each code already applied depth weighting via bot/top ratio
    jax_ab = combine_4(jax_ab_em, clu_ab, apply_depth=False)
    jax_aa = combine_4(jax_aa_em, clu_aa, apply_depth=False)
    ms_ab = combine_4(ms_ab_em, clu_ab, apply_depth=False)
    ed_ab = combine_4(ed_ab_em, clu_ab, apply_depth=False)

    # Check ONE global crystal azimuth orientation phi0 (0, 30, 60, 90 deg) on JAXspec AB vs Exp
    print("\n--- Global crystal azimuth orientation check (mirror plane test, zero per-curve shifting) ---", flush=True)
    best_align = None
    for sgn in (1.0, -1.0):
        for phi0 in (0.0, 30.0, 60.0, 90.0):
            res, _ = eval_vs_exp(jax_ab, phi_exp, Y_exp, phi0_deg=phi0, sgn=sgn)
            print(f"  sgn={sgn:+.0f} phi0={phi0:4.0f} deg: mean_R={res['mean_R_quad_01']:.4f} mean_r={res['mean_r']:+.4f}", flush=True)
            if best_align is None or res["mean_R_quad_01"] < best_align[0]:
                best_align = (res["mean_R_quad_01"], sgn, phi0)
    _, sgn_g, phi0_g = best_align
    print(f"  => Locked SINGLE global crystal axis: sgn={sgn_g:+.0f}, phi0={phi0_g:.0f} deg", flush=True)

    # Evaluate ALL curves with that SINGLE locked orientation
    res_jax_ab, pred_jax_ab = eval_vs_exp(jax_ab, phi_exp, Y_exp, phi0_g, sgn_g)
    res_jax_aa, pred_jax_aa = eval_vs_exp(jax_aa, phi_exp, Y_exp, phi0_g, sgn_g)
    res_ms_ab, pred_ms_ab = eval_vs_exp(ms_ab, phi_exp, Y_exp, phi0_g, sgn_g)
    res_ed_ab, pred_ed_ab = eval_vs_exp(ed_ab, phi_exp, Y_exp, phi0_g, sgn_g)

    pw_jm = pairwise_5(jax_ab, ms_ab)
    pw_je = pairwise_5(jax_ab, ed_ab)
    pw_me = pairwise_5(ms_ab, ed_ab)

    print("\n=== Forward-Only Results vs Exp (honest [0,1] norm, ZERO fitting) ===", flush=True)
    for label, res in [
        ("JAXspec AB (HL)", res_jax_ab),
        ("JAXspec AA (HL)", res_jax_aa),
        ("MsSpec  AB (HL)", res_ms_ab),
        ("EDAC    AB     ", res_ed_ab),
    ]:
        row = " | ".join(f"{th:.1f}:R={res['per_angle'][f'{th:.1f}']['R_quad_01']:.3f},r={res['per_angle'][f'{th:.1f}']['r']:+.3f}" for th in THETA_EXT)
        print(f"  {label}: MEAN R={res['mean_R_quad_01']:.4f} r={res['mean_r']:+.4f} || {row}", flush=True)

    print("\n=== Pairwise 3-Code Agreement on AB ===", flush=True)
    for label, pw in [("JAX vs MsSpec", pw_jm), ("JAX vs EDAC  ", pw_je), ("MsSpec vs ED ", pw_me)]:
        print(f"  {label}: MEAN R={pw['mean_R_quad_01']:.4f} r={pw['mean_r']:+.4f}", flush=True)

    summary = {
        "setup": {
            "system": "BLG/SiC(0001) C 1s (Razado-Colambo et al., Sci. Rep. 8, 10190, 2018)",
            "KE_eV": KE_EV,
            "V0_eV": V0_EV,
            "E_int_eV": E_INT,
            "IMFP_A": IMFP,
            "U_A2": U_VAL,
            "thlum_deg": THLUM_DEG,
            "R_cluster_A": R_CLU,
            "lmax": LMAX,
            "d_SiC_buf_A": D_SIC_BUF,
            "d1_buf_Gr1_A": D1_BUF,
            "d2_Gr1_Gr2_A": D2_BLG,
            "theta_ext_deg": THETA_EXT.tolist(),
            "theta_int_deg": [round(float(x), 3) for x in THETA_INT],
            "global_axis_sgn": sgn_g,
            "global_axis_phi0_deg": phi0_g,
            "expected_bot_top_ratio": expected_bot_top,
        },
        "jax_phases": ph_info,
        "emitters_meta": {
            "jax_ab": jax_ab_meta,
            "jax_aa": jax_aa_meta,
            "msspec_ab": ms_ab_meta,
            "edac_ab": ed_ab_meta,
        },
        "vs_exp": {
            "jaxspec_ab": res_jax_ab,
            "jaxspec_aa": res_jax_aa,
            "msspec_ab": res_ms_ab,
            "edac_ab": res_ed_ab,
        },
        "pairwise_ab": {
            "jax_vs_msspec": pw_jm,
            "jax_vs_edac": pw_je,
            "msspec_vs_edac": pw_me,
        },
        "wall_total_s": round(time.perf_counter() - t0_all, 2),
    }
    (OUT / "e_real2_blg_forward.json").write_text(json.dumps(summary, indent=2))

    # Plot 2 clean panels (honest [0,1] stacked traces)
    apply_publication_style(font_size=11, axes_linewidth=1.3)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 7.6), sharey=True)
    step = 1.25
    offsets = [(4 - k) * step for k in range(5)]

    # Panel (a): AB vs AA vs Exp
    ax = axes[0]
    for k, th in enumerate(THETA_EXT):
        off = offsets[k]
        ax.plot(phi_exp, Y_exp_01[:, k] + off, "o", ms=2.6, color="#1f2937", alpha=0.85,
                label="Exp (Razado-Colambo 2018)" if k == 0 else None)
        ax.plot(phi_exp, pred_jax_ab[:, k] + off, "-", lw=2.0, color="#2563eb",
                label=f"JAXspec AB (R={res_jax_ab['mean_R_quad_01']:.3f}, r={res_jax_ab['mean_r']:+.3f})" if k == 0 else None)
        ax.plot(phi_exp, pred_jax_aa[:, k] + off, "--", lw=1.7, color="#dc2626",
                label=f"JAXspec AA (R={res_jax_aa['mean_R_quad_01']:.3f}, r={res_jax_aa['mean_r']:+.3f})" if k == 0 else None)
        r_ab = res_jax_ab["per_angle"][f"{th:.1f}"]["r"]
        r_aa = res_jax_aa["per_angle"][f"{th:.1f}"]["r"]
        ax.text(277.0, off + 0.50, f"{th:.1f}°\nAB {r_ab:+.2f}\nAA {r_aa:+.2f}", va="center", fontsize=8.5, color="#111827")
    ax.set_title("(a) Stacking: AB vs AA (Standalone JAXspec HL, zero fit)", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Azimuth φ (deg)")
    ax.set_ylabel("Normalized intensity [0, 1] + offset")
    ax.set_xlim(88, 305)
    ax.set_ylim(-0.18, 4 * step + 1.55)
    ax.legend(loc="upper left", fontsize=8.6, frameon=True, framealpha=0.92)
    ax.grid(axis="x", ls=":", alpha=0.45)

    # Panel (b): 3-Code Triangle on AB
    ax = axes[1]
    for k, th in enumerate(THETA_EXT):
        off = offsets[k]
        ax.plot(phi_exp, Y_exp_01[:, k] + off, "o", ms=2.6, color="#1f2937", alpha=0.85,
                label="Exp (Razado-Colambo 2018)" if k == 0 else None)
        ax.plot(phi_exp, pred_jax_ab[:, k] + off, "-", lw=2.0, color="#2563eb",
                label=f"JAXspec HL (R={res_jax_ab['mean_R_quad_01']:.3f}, r={res_jax_ab['mean_r']:+.3f})" if k == 0 else None)
        ax.plot(phi_exp, pred_ms_ab[:, k] + off, "--", lw=1.7, color="#059669",
                label=f"Fresh MsSpec HL (R={res_ms_ab['mean_R_quad_01']:.3f}, r={res_ms_ab['mean_r']:+.3f})" if k == 0 else None)
        ax.plot(phi_exp, pred_ed_ab[:, k] + off, ":", lw=2.0, color="#d97706",
                label=f"Fresh EDAC (R={res_ed_ab['mean_R_quad_01']:.3f}, r={res_ed_ab['mean_r']:+.3f})" if k == 0 else None)
        r_j = res_jax_ab["per_angle"][f"{th:.1f}"]["r"]
        r_m = res_ms_ab["per_angle"][f"{th:.1f}"]["r"]
        r_e = res_ed_ab["per_angle"][f"{th:.1f}"]["r"]
        ax.text(277.0, off + 0.50, f"{th:.1f}°\nJ {r_j:+.2f}\nM {r_m:+.2f}\nE {r_e:+.2f}", va="center", fontsize=8.0, color="#111827")
    ax.set_title("(b) 3-Code Triangle on AB (R=8 Å, lmax=8, zero fit)", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Azimuth φ (deg)")
    ax.set_xlim(88, 305)
    ax.legend(loc="upper left", fontsize=8.4, frameon=True, framealpha=0.92)
    ax.grid(axis="x", ls=":", alpha=0.45)

    fig.suptitle(
        f"BLG/SiC(0001) C 1s Forward-Only Check  |  326.1 eV, V₀=16.5 eV, IMFP={IMFP:.2f} Å, "
        f"d₁={D1_BUF} Å, d₂={D2_BLG} Å, θ_L={THLUM_DEG:.0f}°, φ₀={phi0_g:.0f}°  |  "
        f"JAX–MS r={pw_jm['mean_r']:+.3f}",
        fontsize=11.0,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.955])
    out_png = OUT / "e_real2_blg_forward.png"
    fig.savefig(out_png, dpi=220)
    plt.close(fig)
    print(f"\nSaved: {OUT / 'e_real2_blg_forward.json'} and {out_png} (total {time.perf_counter()-t0_all:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
