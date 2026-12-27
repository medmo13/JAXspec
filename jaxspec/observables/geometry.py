"""Detector grids, polarizations, symmetry-domain rotations, and multi-emitter averaging."""

from __future__ import annotations

import numpy as np


def polarizations(light, ipol: int = 0):
    """Polarization vectors for a light direction (MsSpec phddif_mi.f):
    IPOL = 0 gives both orthogonal polarizations (unpolarized sum)."""
    light = np.asarray(light, float)
    th = np.arccos(np.clip(light[..., 2], -1, 1))
    ph = np.arctan2(light[..., 1], light[..., 0])
    e1 = np.stack([np.cos(th) * np.cos(ph), np.cos(th) * np.sin(ph), -np.sin(th)], -1)
    e2 = np.stack([-np.sin(ph), np.cos(ph), np.zeros_like(ph)], -1)
    if ipol == 0:
        return np.stack([e1, e2], -2)
    return (e1 if ipol > 0 else e2)[..., None, :]


def theta_scan_geometry(
    theta_deg,
    phi_deg: float = 0.0,
    thlum_deg: float = -55.0,
    vint: float = 0.0,
    ekin: float | None = None,
    deg: float = np.pi / 180,
):
    """Detector (internal) and light directions for a polar scan with IMOD = 1."""
    th = np.asarray(theta_deg, float) * deg
    ph = phi_deg * deg
    thi = th
    if abs(vint) >= 1e-3:
        if ekin is None:
            raise ValueError("ekin must be provided when abs(vint) >= 1e-3.")
        u = abs(vint) / (ekin + abs(vint))
        thi = np.sign(th) * np.arcsin(np.sqrt(np.clip(np.sin(th) ** 2 * (1 - u), 0.0, 1.0)))
    d = np.stack([np.sin(thi) * np.cos(ph), np.sin(thi) * np.sin(ph), np.cos(thi)], -1)
    tl = th + thlum_deg * deg
    light = np.stack([np.sin(tl) * np.cos(ph), np.sin(tl) * np.sin(ph), np.cos(tl)], -1)
    return d, light


def theta_scan_eps_sets(theta_deg, phi_deg: float = 0.0, th_light_deg: float = -55.0):
    """Sample-rotation geometry returning ``(kdir[nd,3], eps_sets[nd,2,3])`` (unpolarized)."""
    th = np.radians(np.asarray(theta_deg, float))
    ph = np.radians(phi_deg)
    kdir = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], -1)
    tl = th + np.radians(th_light_deg)
    eps1 = np.stack([np.cos(tl) * np.cos(ph), np.cos(tl) * np.sin(ph), -np.sin(tl)], -1)
    eps2 = np.broadcast_to(np.array([-np.sin(ph), np.cos(ph), 0.0]), eps1.shape)
    return kdir, np.stack([eps1, eps2], axis=1)


def movable_cluster_geometry(
    theta_deg, phi_deg, beta_deg: float = 55.0, v0_ev: float = 0.0, e_kin_ev: float = 500.0
):
    """EDAC ``movable cluster`` geometry (``edac.cpp:2386-2392, 10793, 13252``).

    Returns ``(dirs[nd,3], pols[nd,2,3], transmission[nd])`` for a fixed angle
    ``beta_deg`` between photon beam and electron analyzer as the sample tilts.
    Applies Snell refraction and the surface transmission Jacobian
    ``cos(theta_out) / cos(theta_int) / (1 + V0 / E_kin)`` when ``v0_ev > 0``.
    """
    th_out = np.radians(np.asarray(theta_deg, float))
    ph = np.radians(np.asarray(phi_deg, float))
    if th_out.shape != ph.shape:
        th_out, ph = np.broadcast_arrays(th_out, ph)
    th_out = th_out.ravel()
    ph = ph.ravel()
    if v0_ev > 0.0:
        ratio = np.sqrt(e_kin_ev / (e_kin_ev + v0_ev))
        th_int = np.arcsin(np.clip(np.sin(th_out) * ratio, -1.0, 1.0))
        trans = (np.cos(th_out) / np.cos(th_int)) / (1.0 + v0_ev / e_kin_ev)
    else:
        th_int = th_out
        trans = np.ones_like(th_out)
    dirs = np.column_stack(
        [
            np.sin(th_int) * np.cos(ph),
            np.sin(th_int) * np.sin(ph),
            np.cos(th_int),
        ]
    )
    e_th = th_out - np.radians(beta_deg)
    e1 = np.column_stack(
        [
            np.cos(e_th) * np.cos(ph),
            np.cos(e_th) * np.sin(ph),
            -np.sin(e_th),
        ]
    )
    e2 = np.column_stack([np.sin(ph), -np.cos(ph), np.zeros_like(ph)])
    return dirs, np.stack([e1, e2], axis=1), trans


def hemisphere(theta_max: float = 70.0, dtheta: float = 2.5, dphi_eq: float = 2.5, phi_range=(0.0, 360.0)):
    """Uniform-density hemisphere grid (n_phi(theta) ~ sin(theta), MsSpec STEREO=YES)."""
    th_list, ph_list = [], []
    for th in np.arange(0.0, theta_max + 1e-9, dtheta):
        span = phi_range[1] - phi_range[0]
        nph = max(1, int(round(span * np.sin(np.radians(th)) / dphi_eq))) if th > 0 else 1
        full = abs(span - 360.0) < 1e-9
        ph = phi_range[0] + span * np.arange(nph) / (nph if full else max(nph - 1, 1))
        th_list.append(np.full(nph, th))
        ph_list.append(ph)
    th = np.concatenate(th_list)
    ph = np.concatenate(ph_list)
    t, p = np.radians(th), np.radians(ph)
    d = np.stack([np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)], -1)
    return d, th, ph


def fixed_light(ndir: int, theta_light: float = 55.0, phi_light: float = 0.0, ipol: int = 0):
    """Polarizations for a light beam fixed in the laboratory."""
    t, p = np.radians(theta_light), np.radians(phi_light)
    light = np.tile([np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)], (ndir, 1))
    return polarizations(light, ipol)


def _cnv_ops(order: int) -> np.ndarray:
    """Proper/improper rotation matrices of point group C_{order,v} about the z axis."""
    ops = []
    for n in range(order):
        ang = 2.0 * np.pi * n / order
        c, s = np.cos(ang), np.sin(ang)
        R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        ops.append(R)
        ops.append(R @ np.diag([1.0, -1.0, 1.0]))
    return np.round(np.array(ops), 12)


def c3v_ops() -> np.ndarray:
    """6 operations of C3v about z."""
    return _cnv_ops(3)


def c4v_ops() -> np.ndarray:
    """8 operations of C4v about z."""
    return _cnv_ops(4)


def c6v_ops() -> np.ndarray:
    """12 operations of C6v about z."""
    return _cnv_ops(6)


def average_domains(intensity_per_domain, weights=None):
    """Incoherent weighted average of intensities across symmetry-equivalent domains."""
    arr = np.asarray(intensity_per_domain, dtype=float)
    if weights is None:
        return np.mean(arr, axis=0)
    w = np.asarray(weights, dtype=float)
    w = w / np.sum(w)
    return np.tensordot(w, arr, axes=(0, 0))


def average_emitters(intensity_list, weights=None, depths=None, mfp: float | None = None, cos_theta=None):
    """Incoherent average over inequivalent emitters (with optional escape-depth weighting).

    If ``depths``, ``mfp``, and ``cos_theta`` are supplied, each emitter ``e`` receives
    an extra attenuation weight ``exp(-depths[e] / (mfp * cos_theta))``.
    """
    arr = np.asarray(intensity_list, dtype=float)
    n_em = arr.shape[0]
    w = np.ones(n_em, dtype=float) if weights is None else np.asarray(weights, dtype=float)
    if depths is not None and mfp is not None and cos_theta is not None:
        d = np.asarray(depths, dtype=float)[:, None]
        ct = np.asarray(cos_theta, dtype=float)[None, :]
        att = np.exp(-d / (mfp * ct))
        num = np.sum((w[:, None] * att) * arr, axis=0)
        den = np.sum(w[:, None] * att, axis=0)
        return num / np.maximum(den, 1e-300)
    w = w / np.sum(w)
    return np.tensordot(w, arr, axes=(0, 0))


def snell_refract_jax(theta_out_rad, phi_rad, v0_ev, e_kin_ev):
    """Differentiable Snell refraction and surface transmission Jacobian in pure JAX.

    Returns ``(dirs[nd, 3], trans[nd])`` with ``trans = cos(th_out)/cos(th_int)/(1 + V0/E_kin)``.
    """
    import jax.numpy as jnp

    th_out = jnp.asarray(theta_out_rad)
    ph = jnp.asarray(phi_rad)
    v0_pos = jnp.maximum(v0_ev, 0.0)
    ratio = jnp.sqrt(e_kin_ev / jnp.maximum(e_kin_ev + v0_pos, 1e-12))
    sin_i = jnp.clip(jnp.sin(th_out) * ratio, -1.0 + 1e-12, 1.0 - 1e-12)
    th_int = jnp.arcsin(sin_i)
    cos_i = jnp.maximum(jnp.cos(th_int), 1e-12)
    trans = (jnp.cos(th_out) / cos_i) / (1.0 + v0_pos / e_kin_ev)
    dirs = jnp.stack([jnp.sin(th_int) * jnp.cos(ph), jnp.sin(th_int) * jnp.sin(ph), cos_i], axis=-1)
    return dirs, trans


def sym_c4v_jax(I_2d):
    """Exact differentiable C4v domain + mirror average on a uniform full-360 deg ``(n_th, n_ph)`` grid."""
    import jax.numpy as jnp

    n_ph = int(I_2d.shape[1])
    if n_ph % 4 != 0:
        raise ValueError(f"sym_c4v_jax requires n_ph divisible by 4 (got n_ph={n_ph}).")
    rev_idx = jnp.concatenate([jnp.array([0]), jnp.arange(n_ph - 1, 0, -1)])
    Im = I_2d[:, rev_idx]

    def _c4(A):
        return sum(jnp.roll(A, k * (n_ph // 4), axis=1) for k in range(4)) * 0.25

    return 0.5 * (_c4(I_2d) + _c4(Im))


def sym_c3v_jax(I_2d):
    """Exact differentiable C3v domain + mirror average on a uniform full-360 deg ``(n_th, n_ph)`` grid."""
    import jax.numpy as jnp

    n_ph = int(I_2d.shape[1])
    if n_ph % 3 != 0:
        raise ValueError(f"sym_c3v_jax requires n_ph divisible by 3 (got n_ph={n_ph}).")
    rev_idx = jnp.concatenate([jnp.array([0]), jnp.arange(n_ph - 1, 0, -1)])
    Im = I_2d[:, rev_idx]

    def _c3(A):
        return sum(jnp.roll(A, k * (n_ph // 3), axis=1) for k in range(3)) / 3.0

    return 0.5 * (_c3(I_2d) + _c3(Im))


def subtract_linear_polar_bg_jax(I_2d, thetas_deg):
    """Differentiable smooth linear polar background subtraction preserving ``theta=0`` features."""
    import jax.numpy as jnp

    th = jnp.asarray(thetas_deg)
    th_mean = jnp.mean(I_2d, axis=1)
    dt = th - jnp.mean(th)
    slope = jnp.sum(dt * (th_mean - jnp.mean(th_mean))) / jnp.maximum(jnp.sum(dt * dt), 1e-30)
    bg = (jnp.mean(th_mean) + slope * dt)[:, None]
    return I_2d - bg


def gaussian_angular_broaden(I_2d, thetas_deg, phis_deg, fwhm_deg):
    """Differentiable spherical Gaussian analyzer angular-resolution broadening in pure JAX.

    Models a finite isotropic acceptance cone (e.g. ESCALAB 220, PEARL) using the exact
    great-circle geodesic angle ``gamma = arccos(d_i . d_j)`` weighted by solid angle
    ``sin(theta_j)`` (with small floor at ``theta = 0`` so normal emission stays smooth).
    Preserves constant fields exactly and differentiates cleanly with respect to ``fwhm_deg``.
    """
    import jax.numpy as jnp

    sig_rad = jnp.radians(jnp.maximum(fwhm_deg, 1e-6) / 2.3548200450309493)
    th = jnp.radians(jnp.asarray(thetas_deg))
    ph = jnp.radians(jnp.asarray(phis_deg))
    sin_th = jnp.sin(th)
    cos_th = jnp.cos(th)
    dirs = jnp.stack(
        [
            (sin_th[:, None] * jnp.cos(ph)[None, :]).reshape(-1),
            (sin_th[:, None] * jnp.sin(ph)[None, :]).reshape(-1),
            jnp.broadcast_to(cos_th[:, None], (th.shape[0], ph.shape[0])).reshape(-1),
        ],
        axis=-1,
    )
    dot = jnp.clip(dirs @ dirs.T, -1.0, 1.0)
    # Use smooth 2*(1 - cos gamma) = 4 sin^2(gamma/2) to avoid arccos gradient singularity at dot == 1
    arg = jnp.maximum(2.0 * (1.0 - dot), 0.0)
    w_sa = jnp.broadcast_to(jnp.maximum(sin_th[:, None], 1e-3), (th.shape[0], ph.shape[0])).reshape(-1)
    K = jnp.exp(-0.5 * arg / (sig_rad * sig_rad)) * w_sa[None, :]
    K = K / jnp.maximum(jnp.sum(K, axis=1, keepdims=True), 1e-30)
    return (K @ I_2d.reshape(-1)).reshape(I_2d.shape)
