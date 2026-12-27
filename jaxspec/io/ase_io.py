"""ASE integration: construct a centered spherical cluster and PEDSetup directly from ``ase.Atoms``."""

from __future__ import annotations

import numpy as np


def from_ase(
    atoms,
    emitter: int = 0,
    radius: float = 6.0,
    shape: str = "hemisphere",
    z_surf: float | None = None,
    z_min: float | None = None,
    z_max: float | None = None,
    lmax: int = 6,
    t=None,
    k: complex = 5.0 + 0.1j,
    li: int = 0,
    rad: tuple = (0.0, 1.0),
    dirs=None,
    pols=None,
    gamma: float | None = None,
    U=None,
    surface=None,
    rsj: float = 1.2,
    initl: int = 2,
    rad_convention: str = "phagen",
    return_setup: bool = False,
):
    """Extract a surface cluster centered under the emitter axis (emitter placed at atom 0 / origin).

    Parameters
    ----------
    shape:
        ``"hemisphere"`` (default, standard surface PED/XPD/PhD cut): flat crystal surface
        plane at ``z = z_surf`` facing the detector (``z <= z_surf``) with a curved
        hemispherical bowl underneath, ``||r - (x_e, y_e, z_surf)|| <= radius``.
        ``"sphere"``: bulk-centered sphere ``||r - r_e|| <= radius``.
    z_surf:
        Surface plane height in the input ``atoms`` frame (defaults to ``max(atoms.positions[:, 2])``).

    Returns a dict ``{"pos", "symbols", "Z", "z_top", "surface", "emitter_idx"}`` by default,
    or a ``PEDSetup`` if ``return_setup=True`` (and ``dirs``/``pols`` are provided or defaulted).
    """
    from ..observables.geometry import fixed_light, hemisphere
    from ..observables.ped import PEDSetup
    from ..physics.thermal import free_atoms

    if shape not in ("hemisphere", "sphere"):
        raise ValueError(f"Unknown shape={shape!r}; expected 'hemisphere' or 'sphere'.")
    if float(radius) < 0.0:
        raise ValueError(f"radius must be non-negative, got {radius!r}.")

    pos_all = np.asarray(atoms.get_positions(), dtype=np.float64)
    syms_all = list(atoms.get_chemical_symbols())
    Z_all = np.asarray(atoms.get_atomic_numbers(), dtype=int)

    n_all = len(pos_all)
    emitter = int(emitter)
    if not (0 <= emitter < n_all):
        raise IndexError(f"emitter index {emitter} out of range for {n_all} atoms.")

    origin = pos_all[emitter].copy()
    rel = pos_all - origin
    dist_em = np.linalg.norm(rel, axis=1)
    if shape == "hemisphere":
        z_surf_abs = float(np.max(pos_all[:, 2])) if z_surf is None else float(z_surf)
        cut_center = np.array([origin[0], origin[1], z_surf_abs], dtype=np.float64)
        dist_cut = np.linalg.norm(pos_all - cut_center, axis=1)
        keep = (pos_all[:, 2] <= z_surf_abs + 1e-9) & (dist_cut <= float(radius) + 1e-9)
    else:
        keep = dist_em <= float(radius) + 1e-9
    if z_min is not None:
        keep &= rel[:, 2] >= float(z_min) - 1e-9
    if z_max is not None:
        keep &= rel[:, 2] <= float(z_max) + 1e-9
    keep[emitter] = True

    idxs = np.where(keep)[0]
    # Put emitter first (atom 0), remaining sorted by distance from emitter
    others = [int(i) for i in idxs if i != emitter]
    others.sort(key=lambda i: (dist_em[i], i))
    order = [int(emitter)] + others

    pos = rel[order]
    symbols = [syms_all[i] for i in order]
    Z = Z_all[order]
    z_top = float(np.max(pos[:, 2]))
    surf = free_atoms(pos) if surface is None else np.asarray(surface, dtype=bool)

    out = {
        "pos": pos,
        "symbols": symbols,
        "Z": Z,
        "z_top": z_top,
        "surface": surf,
        "emitter_idx": order,
    }
    if not return_setup:
        return out

    N = len(pos)
    lmax_arr = np.full(N, int(lmax), dtype=int) if np.ndim(lmax) == 0 else np.asarray(lmax, dtype=int)
    if t is None:
        t_list = [np.zeros(int(lm) + 1, dtype=np.complex128) for lm in lmax_arr]
    elif isinstance(t, np.ndarray) and t.ndim == 2:
        t_list = [t[j, : int(lmax_arr[j]) + 1] for j in range(N)]
    else:
        t_list = list(t)
    if dirs is None:
        dirs, _th, _ph = hemisphere(theta_max=60.0, dtheta=15.0, dphi_eq=15.0)
    if pols is None:
        pols = fixed_light(len(dirs))
    gam = float(np.imag(k)) if gamma is None else float(gamma)
    return PEDSetup(
        pos=pos,
        lmax=lmax_arr,
        t=t_list,
        k=complex(k),
        li=int(li),
        rad=tuple(rad),
        dirs=np.asarray(dirs, dtype=np.float64),
        pols=np.asarray(pols, dtype=np.float64),
        gamma=gam,
        z_top=z_top,
        U=None if U is None else np.asarray(U, dtype=np.float64),
        surface=surf,
        rsj=float(rsj),
        initl=int(initl),
        rad_convention=rad_convention,
    )
