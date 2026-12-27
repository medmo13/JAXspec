"""Phase shifts and non-relativistic radial dipole integrals of a muffin-tin sphere (Ry, bohr).

Inside the sphere u'' = [l(l+1)/r^2 + V(r) - E] u, integrated outward from
r0 = 1e-5 with the series start u ~ r^(l+1) (1 - Z r/(l+1)). At the sphere
radius R the log-derivative gamma = u'/u - 1/R of R_l = u/r is matched to
free waves of wave number k (k^2 = E - V_con in the interstitial):
    tan delta_l = (k j_l'(kR) - gamma j_l(kR)) / (k y_l'(kR) - gamma y_l(kR)).

Non-relativistic radial dipole matrix elements (matching Phagen's ``dmxx`` convention):
    R(l_i -> l_f) = sqrt(k / pi) * int_0^R u_{l_f}(r) r P_core(r) dr
where P_core(r) = r R_core(r) is normalized to int |P_core|^2 dr = 1 (bohr),
and u_{l_f}(r) is matched at r = R to r [j_{l_f}(kr) cos delta - y_{l_f}(kr) sin delta]
(asymptotic amplitude 1/k, so sqrt(k/pi) u_{l_f} is energy-normalized in Ry).
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import spherical_jn, spherical_yn

C_RY = 274.071998  # Speed of light in Rydberg atomic units (2 / alpha)


def _solve_radial_ode(
    rv,
    R: float,
    E: float,
    l: int,
    Z: float,
    r0: float = 1e-5,
    rtol: float = 1e-11,
    relativistic: bool = False,
    c_ry: float = C_RY,
    dense_output: bool = False,
):
    """Integrate regular radial wavefunction on [r0, R] (NR Schrodinger or Koelling-Harmon SR)."""
    if not relativistic:

        def f(r, y):
            return [y[1], (l * (l + 1) / r**2 + rv(r) / r - E) * y[0]]

        a1 = -Z / (l + 1)
        u0 = r0 ** (l + 1) * (1.0 + a1 * r0)
        du0 = (l + 1) * r0**l * (1.0 + a1 * r0 * (l + 2) / (l + 1))
        s = solve_ivp(
            f, (r0, R), [u0, du0], method="DOP853", rtol=rtol, atol=1e-300, dense_output=dense_output
        )
        g = float(s.y[1, -1] / s.y[0, -1] - 1.0 / R)
        return s, g

    inv_c2 = 1.0 / (c_ry * c_ry)

    def f_sr(r, y):
        v = rv(r) / r
        m = 1.0 + (E - v) * inv_c2
        dp = y[0] / r + m * y[1]
        dq = -y[1] / r + (l * (l + 1) / (m * r * r) + v - E) * y[0]
        return [dp, dq]

    gamma = float(np.sqrt(max(l * (l + 1) + 1.0 - (2.0 * Z / c_ry) ** 2, 1e-8)))
    v0 = rv(r0) / r0
    m0 = 1.0 + (E - v0) * inv_c2
    # Include the leading -Z*r0/(l+1) Coulomb cusp correction (exact NR limit for c -> inf)
    a1 = -Z / (l + 1)
    p0 = r0**gamma * (1.0 + a1 * r0)
    q0 = r0 ** (gamma - 1.0) * ((gamma - 1.0) * (1.0 + a1 * r0) + a1 * r0) / m0
    # Use Radau or DOP853; DOP853 handles SR smoothly down to r0=1e-5 for all Z<=100
    s = solve_ivp(f_sr, (r0, R), [p0, q0], method="DOP853", rtol=rtol, atol=1e-300, dense_output=dense_output)
    vR = rv(R) / R
    mR = 1.0 + (E - vR) * inv_c2
    # At the MT boundary, match the Dirac small-component ratio m_out * Q/P (m_out = 1 + (E-v_out)/c^2 ~ 1).
    # For mt_zero="continuous", vR == 0 and mR == 1 + E/c^2; dividing by m_out keeps the boundary step consistent.
    m_out = 1.0 + E * inv_c2
    g = float((mR / m_out) * s.y[1, -1] / s.y[0, -1])
    return s, g


def phase_shift(
    rv,
    R: float,
    E: float,
    k: float,
    l: int,
    Z: float,
    r0: float = 1e-5,
    rtol: float = 1e-11,
    relativistic: bool = False,
    c_ry: float = C_RY,
) -> float:
    """rv(r) = r V(r) (Ry bohr), callable; returns delta_l in (-pi/2, pi/2].

    When ``relativistic=True``, solves the Koelling-Harmon (1977) scalar-relativistic
    radial equation in Rydberg atomic units (``c_ry = 2/alpha = 274.071998``).
    """
    _, g = _solve_radial_ode(rv, R, E, l, Z, r0=r0, rtol=rtol, relativistic=relativistic, c_ry=c_ry)
    x = k * R
    j, jp = spherical_jn(l, x), k * spherical_jn(l, x, True)
    y, yp = spherical_yn(l, x), k * spherical_yn(l, x, True)
    return float(np.arctan((jp - g * j) / (yp - g * y)))


def phase_shifts(
    rv, R: float, E: float, k: float, lmax: int, Z: float, relativistic: bool = False, c_ry: float = C_RY
) -> np.ndarray:
    """Array of phase shifts delta_0 .. delta_{lmax} (radians)."""
    return np.array(
        [phase_shift(rv, R, E, k, l, Z, relativistic=relativistic, c_ry=c_ry) for l in range(lmax + 1)]
    )


def tl_from_delta(delta):
    """Single-site t_l in the MsSpec convention: sin(delta) exp(i delta)."""
    d = np.asarray(delta)
    return np.sin(d) * np.exp(1j * d)


def phagen_rad_from_exact(r_exact, delta, min_sin: float = 1e-12):
    """Convert an exact radial dipole integral ``R_exact`` into Phagen's ``tmatrix.rad`` convention.

    Phagen stores ``R_rad = R_exact / sin(delta_l)`` so that multiplying by ``t_l = sin(delta_l) exp(i delta_l)``
    cancels ``sin(delta_l)`` and leaves ``R_exact * exp(i delta_l)``. Raises ``ValueError`` near a
    Ramsauer node where ``|sin(delta_l)| < min_sin`` (use ``PEDSetup(..., rad_convention="exact")``
    for pole-free evaluation at nodes).
    """
    s = float(np.sin(delta))
    if abs(s) < min_sin:
        raise ValueError(
            f"Cannot convert R_exact to Phagen tmatrix.rad convention near a Ramsauer node: "
            f"|sin(delta)| = {abs(s):.3e} < min_sin={min_sin:.3e}. "
            f"Use PEDSetup(..., rad_convention='exact') instead."
        )
    out = r_exact / s
    return complex(out) if np.iscomplexobj(out) else float(out)


def continuum_radial_wave(
    rv,
    R: float,
    E: float,
    k: float,
    l: int,
    Z: float,
    r_eval: np.ndarray,
    r0: float = 1e-5,
    rtol: float = 1e-11,
    include_phase: bool = False,
    relativistic: bool = False,
    c_ry: float = C_RY,
):
    """Integrate the regular radial continuum function u_l(r) = r R_l(r) on ``r_eval`` inside [r0, R].

    Normalized so that at r = R:
        u_l(R) = R [j_l(kR) cos(delta_l) - y_l(kR) sin(delta_l)]
    (or multiplied by exp(i delta_l) when ``include_phase=True``).
    Uses derivative matching fallback if ``u_l(R)`` lies near a node.
    Returns ``(u_l, delta_l)``.
    """
    r_eval = np.asarray(r_eval, dtype=float)
    mask = (r_eval >= r0) & (r_eval <= R)
    r_in = r_eval[mask]

    s, g = _solve_radial_ode(
        rv, R, E, l, Z, r0=r0, rtol=rtol, relativistic=relativistic, c_ry=c_ry, dense_output=True
    )
    uR = float(s.y[0, -1])
    x = k * R
    j, jp = spherical_jn(l, x), k * spherical_jn(l, x, True)
    y, yp = spherical_yn(l, x), k * spherical_yn(l, x, True)
    delta = float(np.arctan((jp - g * j) / (yp - g * y)))
    target_R = R * (j * np.cos(delta) - y * np.sin(delta))
    if abs(uR) >= 1e-6 * max(abs(float(s.y[1, -1]) * R), 1e-12):
        scale = target_R / uR
    else:
        # Node fallback: match derivative u'(R)
        duR = float(s.y[1, -1])
        dtarget_R = (j * np.cos(delta) - y * np.sin(delta)) + R * (jp * np.cos(delta) - yp * np.sin(delta))
        scale = dtarget_R / duR if abs(duR) > 1e-30 else 0.0
    if include_phase:
        scale = scale * np.exp(1j * delta)
    u_out = np.zeros(len(r_eval), dtype=complex if include_phase else float)
    if len(r_in) > 0:
        u_out[mask] = scale * s.sol(r_in)[0]
    return u_out, delta


def radial_dipole_integral(
    r_core: np.ndarray,
    P_core: np.ndarray,
    rv,
    R: float,
    E: float,
    k: float,
    lf: int,
    Z: float,
    r0: float = 1e-5,
    rtol: float = 1e-11,
    energy_norm: bool = True,
    include_phase: bool = False,
    relativistic: bool = False,
    c_ry: float = C_RY,
):
    """Electric-dipole radial integral (NR or Koelling-Harmon SR):

        R_{li -> lf} = [sqrt(k / pi)] * int_0^R u_{lf}(r) * r * P_core(r) dr   (bohr)

    Uses bound core wavefunction ``P_core(r) = r R_core(r)`` from ``jaxspec.physics.atoms.solve_atom``
    (normalized so ``int |P_core|^2 dr = 1``). Returns ``(R_val, delta_lf)``.
    """
    r_core = np.asarray(r_core, dtype=float)
    P_core = np.asarray(P_core, dtype=float)
    mask = (r_core >= r0) & (r_core <= R)
    r_sub = r_core[mask]
    p_sub = P_core[mask]
    u_sub, delta = continuum_radial_wave(
        rv,
        R,
        E,
        k,
        lf,
        Z,
        r_sub,
        r0=r0,
        rtol=rtol,
        include_phase=include_phase,
        relativistic=relativistic,
        c_ry=c_ry,
    )
    integrand = u_sub * r_sub * p_sub
    val = np.trapezoid(integrand, r_sub)
    if energy_norm:
        val = np.sqrt(k / np.pi) * val
    return (complex(val) if include_phase else float(val)), delta


def radial_dipole_integrals(
    r_core: np.ndarray,
    P_core: np.ndarray,
    rv,
    R: float,
    E: float,
    k: float,
    li: int,
    Z: float,
    **kwargs,
):
    """Compute exact dipole radial tuple ``(R_exact(li -> li-1), R_exact(li -> li+1))`` in bohr.

    Returns ``0.0`` for ``li - 1 < 0``. Because this returns ``R_exact`` (NOT Phagen's
    ``R_exact / sin(delta_l)``), pass it to ``PEDSetup(..., rad_convention="exact")``,
    or call ``radial_dipole_phagen(...)`` when using ``rad_convention="phagen"``.
    """
    r_minus = radial_dipole_integral(r_core, P_core, rv, R, E, k, li - 1, Z, **kwargs)[0] if li >= 1 else 0.0
    r_plus = radial_dipole_integral(r_core, P_core, rv, R, E, k, li + 1, Z, **kwargs)[0]
    return (r_minus, r_plus)


def radial_dipole_phagen(
    r_core: np.ndarray,
    P_core: np.ndarray,
    rv,
    R: float,
    E: float,
    k: float,
    li: int,
    Z: float,
    min_sin: float = 1e-12,
    **kwargs,
):
    """Compute Phagen ``tmatrix.rad``-convention tuple ``(R(li->li-1)/sin d_{li-1}, R(li->li+1)/sin d_{li+1})``.

    Uses ``phagen_rad_from_exact`` and raises ``ValueError`` if either channel sits on a
    Ramsauer node (``|sin(delta)| < min_sin``). Returns ``0.0`` for ``li - 1 < 0``.
    """
    if li >= 1:
        r_m, d_m = radial_dipole_integral(r_core, P_core, rv, R, E, k, li - 1, Z, **kwargs)
        r_minus = phagen_rad_from_exact(r_m, d_m, min_sin=min_sin)
    else:
        r_minus = 0.0
    r_p, d_p = radial_dipole_integral(r_core, P_core, rv, R, E, k, li + 1, Z, **kwargs)
    r_plus = phagen_rad_from_exact(r_p, d_p, min_sin=min_sin)
    return (r_minus, r_plus)
