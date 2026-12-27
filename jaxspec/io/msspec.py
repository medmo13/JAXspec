"""Readers for MsSpec calculation folders and operator dumps."""

from __future__ import annotations

import gzip
import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from ..observables.geometry import polarizations, theta_scan_geometry
from ..observables.ped import PEDSetup
from ..physics.thermal import ATOMIC_MASS, debye_uj, free_atoms

MASS = ATOMIC_MASS


def _text(path):
    path = Path(path)
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as fh:
            return fh.read()
    return path.read_text()


def read_clu(path):
    """cluster.clu -> dict(symbols, Z, pos (float32, Angstrom), proto (0-based prototype index))."""
    sym, Z, pos, proto = [], [], [], []
    for line in _text(path).splitlines():
        f = line.split()
        if len(f) >= 7 and f[0].isdigit():
            sym.append(f[1])
            Z.append(int(f[2]))
            pos.append([float(f[3]), float(f[4]), float(f[5])])
            proto.append(int(f[6]) - 1)
    return dict(symbols=sym, Z=np.array(Z), pos=np.array(pos, np.float32), proto=np.array(proto))


def read_tl(path) -> dict[str, Any]:
    """tmatrix.tl -> dict(k (complex, conjugated), lmax (per prototype), t (list of complex arrays))."""
    lines = _text(path).splitlines()
    head = lines[0].split()
    nproto = int(head[0])
    i = 1
    lmax = []
    while len(lmax) < nproto:
        lmax += [int(x) for x in lines[i].split()]
        i += 1
    lmax = lmax[:nproto]
    t, k = [], None
    for p in range(nproto):
        assert "ATOM" in lines[i], lines[i]
        i += 1
        tp = []
        for _l in range(lmax[p] + 1):
            f = lines[i].split()
            i += 1
            kf = complex(float(f[0]), float(f[1]))
            tf = complex(float(f[2]), float(f[3]))
            tp.append(np.conj(tf))
            k = np.conj(kf)
        t.append(np.array(tp, np.complex128))
    if k is None:
        raise ValueError("no t-matrix entries in " + str(path))
    return dict(k=complex(k), lmax=np.array(lmax), t=t)


def read_rad(path):
    """tmatrix.rad -> complex dipole radial integrals (R(li->li-1), R(li->li+1)), conjugated."""
    for line in _text(path).splitlines():
        if line.rstrip().endswith("regular"):
            v = [float(x) for x in line.split()[:4]]
            return (
                complex(np.conj(complex(v[0], v[1]))),
                complex(np.conj(complex(v[2], v[3]))),
            )
    raise ValueError("no radial integrals in " + str(path))


def read_spec(path):
    """Extract key fields from MsSpec spec.dat."""
    txt = Path(path).read_text().splitlines()
    out = {}

    def fields(tag):
        for line in txt:
            if tag in line:
                return line.strip().strip("*").split()
        raise KeyError(tag)

    li = fields("LI,S-O,INITL,I_SO")
    out["level"] = li[0]
    out["li"] = "spdfg".index(li[0][-1])
    out["initl"] = int(li[2])
    f = fields("SPECTRO,ISPIN,IDICHR,IPOL")
    out["idichr"], out["ipol"] = int(f[2]), int(f[3])
    f = fields("THLUM,PHILUM,ELUM")
    out["thlum"], out["philum"], out["elum"] = float(f[0]), float(f[1]), float(f[2])
    f = fields("IMOD,IMOY,ACCEPT,ICHKDIR")
    out["imod"], out["imoy"] = int(f[0]), int(f[1])
    f = fields("ISOM,NONVOL,NPATH,VINT")
    out["vint"] = float(f[3])
    f = fields("IDWSPH,ISPEED,IATT,IPRINT")
    out["idwsph"], out["ispeed"], out["iatt"] = int(f[0]), int(f[1]), int(f[2])
    f = fields("IDCM,TD,T,RSJ")
    out["idcm"], out["td"], out["temp"], out["rsj"] = int(f[0]), float(f[1]), float(f[2]), float(f[3])
    f = fields("ILPM,XLPM0")
    out["ilpm"], out["xlpm0"] = int(f[0]), float(f[1])
    return out


def read_log_geometry(path):
    """Per scan point: internal detector direction, light direction, and internal theta from MsSpec log."""
    det, lum, thint = [], [], []
    num = r"(-?\d+\.\d+)"
    for line in Path(path).read_text().splitlines():
        m = re.search(
            r"DIRECTION OF THE DETECTOR\s*:\s*\(\s*" + num + r"\s*,\s*" + num + r"\s*,\s*" + num, line
        )
        if m:
            det.append([float(m.group(i)) for i in (1, 2, 3)])
        m = re.search(r"DIRECTION OF THE LIGHT\s*:\s*\(\s*" + num + r"\s*,\s*" + num + r"\s*,\s*" + num, line)
        if m:
            lum.append([float(m.group(i)) for i in (1, 2, 3)])
        m = re.search(r"INTERNAL THETA\s*=\s*" + num, line)
        if m:
            thint.append(float(m.group(1)))
    return np.array(det), np.array(lum), np.array(thint)


def read_log_mfp(path):
    """Electron mean free path (Angstrom) printed by MsSpec for each energy."""
    out = []
    for line in Path(path).read_text().splitlines():
        m = re.search(r"MEAN FREE PATH =\s*(\d+\.\d+) ANGSTROEMS", line)
        if m:
            out.append(float(m.group(1)))
    return out


def load_dump(path):
    """Operator dump (v2_controls.f): int32 N, NRHS, complex128 A and B column-major."""
    with open(path, "rb") as fh:
        n, q = np.fromfile(fh, np.int32, 2)
        A = np.fromfile(fh, np.complex128, n * n).reshape(n, n, order="F")
        B = np.fromfile(fh, np.complex128, n * q).reshape(n, q, order="F")
    return A, B


def load_case(case_dir, exact: bool = True, mfp: float | None = None):
    """Load a MsSpec case folder -> ``(PEDSetup, meta_dict)``."""
    c = Path(case_dir)
    meta = json.loads((c / "case.json").read_text())
    clu = read_clu(c / "calc/output/cluster.clu")
    tl = read_tl(c / "calc/output/tmatrix.tl")
    rad = read_rad(c / "calc/output/tmatrix.rad")
    spec = read_spec(c / "calc/input/spec.dat")
    order = np.argsort(clu["proto"], kind="stable")
    assert clu["proto"][order][0] == 0 and np.sum(clu["proto"] == 0) == 1, (
        "absorber must be the only atom of prototype 1"
    )
    pos = clu["pos"][order].astype(np.float64)
    proto = clu["proto"][order]
    lmax = tl["lmax"][proto]
    t = [tl["t"][p] for p in proto]
    log = c.parent / "logs" / (c.name + ".log")
    mfp_list = [mfp] if mfp is not None else read_log_mfp(log)
    gamma = 1.0 / (2.0 * mfp_list[0]) if spec["iatt"] == 1 and spec["ilpm"] != -1 else 0.0
    z_top = float(np.max(pos[:, 2]))
    surface = np.abs(z_top - pos[:, 2]) <= 1e-4
    U = None
    if meta.get("temperature") is not None and spec["idwsph"] == 0 and spec["idcm"] == 1:
        syms = np.array(clu["symbols"])[order]
        ujj = np.array([debye_uj(MASS[sy], spec["td"], spec["temp"]) for sy in syms])
        U = (3.0 + free_atoms(pos) * (spec["rsj"] - 1.0)) * ujj
    deg = 0.017453 if exact else np.pi / 180
    if meta["scan"] == "theta":
        th = np.linspace(*meta["theta"])
        d, light = theta_scan_geometry(th, meta["phi"], spec["thlum"], spec["vint"], meta["ke"], deg=deg)
    elif meta["scan"] == "theta_phi":
        sc = np.load(c / "scan.npz")
        td_ext = np.asarray(sc["theta"], float) * deg
        ph = np.asarray(sc["phi"], float) * deg
        if abs(spec["vint"]) >= 1e-3:
            u = abs(spec["vint"]) / (meta["ke"] + abs(spec["vint"]))
            td = np.sign(td_ext) * np.arcsin(np.sqrt(np.clip(np.sin(td_ext) ** 2 * (1 - u), 0.0, 1.0)))
        else:
            td = td_ext
        tld = td_ext + spec["thlum"] * deg
        d = np.stack([np.sin(td) * np.cos(ph), np.sin(td) * np.sin(ph), np.cos(td)], -1)
        light = np.stack([np.sin(tld) * np.cos(ph), np.sin(tld) * np.sin(ph), np.cos(tld)], -1)
    else:
        ph = np.linspace(*meta["phi"]) * deg
        td_ext = meta["theta"] * deg
        if abs(spec["vint"]) >= 1e-3:
            u = abs(spec["vint"]) / (meta["ke"] + abs(spec["vint"]))
            td = np.sign(td_ext) * np.arcsin(np.sqrt(np.clip(np.sin(td_ext) ** 2 * (1 - u), 0.0, 1.0)))
        else:
            td = td_ext
        tld = td_ext + spec["thlum"] * deg
        d = np.stack([np.sin(td) * np.cos(ph), np.sin(td) * np.sin(ph), np.full_like(ph, np.cos(td))], -1)
        light = np.stack(
            [np.sin(tld) * np.cos(ph), np.sin(tld) * np.sin(ph), np.full_like(ph, np.cos(tld))], -1
        )
    s = PEDSetup(
        pos=pos,
        lmax=lmax,
        t=t,
        k=tl["k"],
        li=spec["li"],
        rad=rad,
        dirs=d,
        pols=polarizations(light, spec["ipol"]),
        gamma=gamma,
        z_top=z_top,
        U=U,
        surface=surface,
        rsj=spec["rsj"],
        initl=spec["initl"],
    )
    return s, dict(meta=meta, spec=spec, light=light, symbols=np.array(clu["symbols"])[order])
