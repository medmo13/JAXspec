"""Differentiable 3D scalar acoustic multiple-scattering module (Helmholtz T-matrix).

In empty space, a quantum electron obeys the Helmholtz equation ``(nabla^2 + k^2) psi = 0``
and an airborne acoustic pressure wave obeys the identical equation ``(nabla^2 + k^2) p = 0``.
Because JAXspec's free-space propagator ``G_0(k R)`` depends only on the dimensionless
product ``k R``, replacing the atomic radial-Schrodinger phase shifts with analytical
acoustic Mie coefficients ``t_l`` turns JAXspec directly into a differentiable 3D
acoustic metamaterial and beamformer designer using the exact same linear operator
``(I - T G_0) X = B`` and reverse-mode adjoint sensitivities.

Conventions match JAXspec's multiple-scattering basis (where ``G_0^{JAX} = i G_0^{std}``):

- Standard Neumann (rigid-sphere) Mie coefficient:
  ``t_l^{std} = -j_l'(ka) / h_l^{(1)'}(ka)``
- JAXspec MST convention:
  ``t_l^{JAX} = -i * t_l^{std} = exp(i delta_l) sin(delta_l)``
  satisfying the optical theorem ``Im(t_l^{JAX}) = |t_l^{JAX}|^2``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import sph_harm_y, spherical_jn, spherical_yn

from ..physics.angular import gaunt_table, lm_arrays, lm_index, nbasis
from ..physics.propagator import hankel_jax, ylm_jax


def rigid_sphere_tmatrix(ka: float, lmax: int) -> np.ndarray:
    """Exact sound-hard (Neumann) rigid-sphere Mie ``t_l`` in JAXspec MST convention.

    Args:
        ka: Dimensionless size parameter ``k * a = (2 * pi * f / c) * a > 0``.
        lmax: Maximum multipole order (``>= 0``).

    Returns:
        Complex array of shape ``(lmax + 1,)`` satisfying ``Im(t_l) = |t_l|^2``.
    """
    if ka <= 0.0:
        raise ValueError(f"Size parameter ka must be positive, got {ka}.")
    if lmax < 0:
        raise ValueError(f"lmax must be >= 0, got {lmax}.")
    t_std = np.array(
        [
            -spherical_jn(l, ka, derivative=True)
            / (spherical_jn(l, ka, derivative=True) + 1j * spherical_yn(l, ka, derivative=True))
            for l in range(lmax + 1)
        ],
        dtype=np.complex128,
    )
    return -1j * t_std


def penetrable_sphere_tmatrix(
    ka: float,
    k_in_a: float,
    rho_ratio: float,
    lmax: int,
) -> np.ndarray:
    """Exact penetrable fluid-sphere acoustic Mie ``t_l`` in JAXspec MST convention.

    Models a spherical scatterer of radius ``a`` with internal wavenumber ``k_in`` and
    mass-density ratio ``rho_ratio = rho_sphere / rho_host`` embedded in a fluid host
    (approaches :func:`rigid_sphere_tmatrix` as ``rho_ratio -> infinity``).

    Args:
        ka: Host dimensionless size parameter ``k_host * a > 0``.
        k_in_a: Interior dimensionless size parameter ``k_in * a > 0``.
        rho_ratio: Density ratio ``rho_sphere / rho_host > 0``.
        lmax: Maximum multipole order (``>= 0``).

    Returns:
        Complex array of shape ``(lmax + 1,)`` in JAXspec MST convention.
    """
    if ka <= 0.0 or k_in_a <= 0.0:
        raise ValueError(f"ka and k_in_a must be positive, got ka={ka}, k_in_a={k_in_a}.")
    if rho_ratio <= 0.0:
        raise ValueError(f"rho_ratio must be positive, got {rho_ratio}.")
    if lmax < 0:
        raise ValueError(f"lmax must be >= 0, got {lmax}.")
    out = np.empty(lmax + 1, dtype=np.complex128)
    for l in range(lmax + 1):
        j_ext = spherical_jn(l, ka)
        jp_ext = spherical_jn(l, ka, derivative=True)
        h_ext = j_ext + 1j * spherical_yn(l, ka)
        hp_ext = jp_ext + 1j * spherical_yn(l, ka, derivative=True)
        j_in = spherical_jn(l, k_in_a)
        jp_in = spherical_jn(l, k_in_a, derivative=True)
        # Pressure & normal-velocity continuity: q = (rho_host * k_in) / (rho_sphere * k_host)
        q = k_in_a / (rho_ratio * ka)
        num = q * j_ext * jp_in - jp_ext * j_in
        den = hp_ext * j_in - q * h_ext * jp_in
        t_std = num / den
        out[l] = -1j * t_std
    return out


def unit_hemisphere_grid(
    n_theta: int = 20,
    n_phi: int = 40,
    theta_min_deg: float = 4.0,
    theta_max_deg: float = 80.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate an upper-hemisphere unit direction grid ``(dirs, theta_rad, phi_rad)``."""
    th = np.radians(np.linspace(theta_min_deg, theta_max_deg, n_theta))
    ph = np.radians(np.linspace(0.0, 360.0, n_phi, endpoint=False))
    TT, PP = np.meshgrid(th, ph, indexing="ij")
    dirs = np.stack([np.sin(TT) * np.cos(PP), np.sin(TT) * np.sin(PP), np.cos(TT)], axis=-1).reshape(-1, 3)
    return dirs, th, ph


class AcousticArray:
    """Differentiable 3D scalar multiple-scattering solver for a monopole + ``N`` spheres.

    Places a unit point monopole source at the origin ``(0, 0, 0)`` surrounded by ``N``
    identical spherical scatterers at trainable coordinates ``scat_pos`` (same length unit
    as ``1 / k``, e.g., millimeters for ``k`` in ``mm^-1``).

    Example:
        >>> import jax, numpy as np
        >>> from jaxspec.observables.acoustic import AcousticArray, rigid_sphere_tmatrix, unit_hemisphere_grid
        >>> jax.config.update("jax_enable_x64", True)
        >>> k_mm = 2 * np.pi * 40e3 / 343.0 * 1e-3  # 40 kHz in air (mm^-1)
        >>> t_l = rigid_sphere_tmatrix(k_mm * 5.0, lmax=6)
        >>> dirs, _, _ = unit_hemisphere_grid(12, 24)
        >>> model = AcousticArray(n_spheres=6, k=k_mm, t_l=t_l, dirs=dirs)
        >>> pos0 = np.column_stack([22 * np.cos(np.linspace(0, 2*np.pi, 6, endpoint=False)),
        ...                         22 * np.sin(np.linspace(0, 2*np.pi, 6, endpoint=False)),
        ...                         np.full(6, 12.0)])
        >>> I_rel = model.intensity_ratio(pos0)  # normalized to bare monopole (1 / 4pi)
    """

    def __init__(
        self,
        n_spheres: int,
        k: complex | float,
        t_l: np.ndarray,
        dirs: np.ndarray,
        *,
        damping: str = "complex",
    ):
        if n_spheres < 1:
            raise ValueError(f"n_spheres must be >= 1, got {n_spheres}.")
        t_arr = np.asarray(t_l, dtype=np.complex128)
        if t_arr.ndim != 1 or len(t_arr) < 1:
            raise ValueError(f"t_l must be a non-empty 1D array, got shape {t_arr.shape}.")
        dirs_arr = np.asarray(dirs, dtype=np.float64)
        if dirs_arr.ndim != 2 or dirs_arr.shape[1] != 3:
            raise ValueError(f"dirs must have shape (D, 3), got {dirs_arr.shape}.")
        norms = np.linalg.norm(dirs_arr, axis=-1, keepdims=True)
        if np.any(norms <= 0.0):
            raise ValueError("dirs contains zero-length direction vector(s).")
        dirs_n = dirs_arr / norms

        k_c = complex(k)
        if np.real(k_c) <= 0.0:
            raise ValueError(f"Re(k) must be positive, got {k_c}.")

        self.n_spheres = int(n_spheres)
        self.k = k_c
        self.q = float(np.real(k_c))
        self.kappa = float(np.imag(k_c))
        self.t_l = t_arr
        self.lmax = len(t_arr) - 1
        self.damping = damping
        self.dirs = dirs_n
        self.n_atoms = self.n_spheres + 1
        self.nb = nbasis(self.lmax)
        self.n_dim = self.n_atoms * self.nb

        Lc = 2 * self.lmax
        l_arr, m_arr = lm_arrays(self.lmax)
        c = gaunt_table(self.lmax, self.lmax, Lc)
        ia, ib, iL = np.argwhere(c).T
        M = m_arr[ib] - m_arr[ia]
        col = lm_index(iL, M)
        val = 4.0 * np.pi * 1j * (1j**iL) * c[ia, ib, iL]
        W_np = np.zeros((self.nb * self.nb, nbasis(Lc)), dtype=np.complex128)
        W_np[ia * self.nb + ib, col] = val
        l_c, _ = lm_arrays(Lc)

        K_idx, J_idx = np.nonzero(~np.eye(self.n_atoms, dtype=bool))
        t_diag_np = np.zeros(self.n_dim, dtype=np.complex128)
        for j in range(1, self.n_atoms):
            t_diag_np[j * self.nb : (j + 1) * self.nb] = t_arr[l_arr]

        th = np.arccos(np.clip(dirs_n[:, 2], -1.0, 1.0))
        ph = np.arctan2(dirs_n[:, 1], dirs_n[:, 0])
        Y_np = np.column_stack(
            [sph_harm_y(int(l), int(m), th, ph) for l, m in zip(l_arr, m_arr, strict=True)]
        )

        W_jax = jnp.asarray(W_np)
        l_c_j = jnp.asarray(l_c)
        K_j = jnp.asarray(K_idx)
        J_j = jnp.asarray(J_idx)
        t_diag_j = jnp.asarray(t_diag_np)
        B_j = jnp.zeros(self.n_dim, dtype=jnp.complex128).at[0].set(1.0)
        Y_j = jnp.asarray(Y_np)
        dirs_j = jnp.asarray(dirs_n)
        nb = self.nb
        n_dim = self.n_dim
        n_atoms = self.n_atoms
        n_pairs = len(K_idx)
        k_val = self.k
        q_val = self.q
        kappa_val = self.kappa
        damping_mode = self.damping
        mono_I = 1.0 / (4.0 * np.pi)

        row_atom = K_j[:, None, None] * nb + jnp.arange(nb)[None, :, None]
        col_atom = J_j[:, None, None] * nb + jnp.arange(nb)[None, None, :]

        def _intensity_jax(scat_pos: jax.Array) -> jax.Array:
            pos = jnp.vstack([jnp.zeros((1, 3), dtype=jnp.float64), scat_pos])
            R = pos[K_j] - pos[J_j]
            r_p = jnp.sqrt(jnp.sum(R * R, axis=-1))
            if damping_mode == "complex":
                Phi = hankel_jax(Lc, k_val * r_p)[:, l_c_j] * ylm_jax(Lc, R)
            elif damping_mode == "msspec":
                Phi = (jnp.exp(-kappa_val * r_p)[:, None] * hankel_jax(Lc, q_val * r_p)[:, l_c_j]) * ylm_jax(
                    Lc, R
                )
            else:
                raise ValueError(f"Unknown damping={damping_mode!r}; expected 'complex' or 'msspec'.")
            Gb = (Phi @ W_jax.T).reshape(n_pairs, nb, nb)
            A = jnp.eye(n_dim, dtype=jnp.complex128)
            A = A.at[row_atom, col_atom].set(Gb * (-t_diag_j[row_atom]))
            X = jnp.linalg.solve(A, B_j).reshape(n_atoms, nb)
            phases = jnp.exp(-1j * q_val * (dirs_j @ pos.T))
            amp = jnp.sum(phases.T * (X @ Y_j.T), axis=0)
            return jnp.abs(amp) ** 2

        self._intensity_jax: Callable[[jax.Array], jax.Array] = _intensity_jax
        self._intensity_ratio_jax: Callable[[jax.Array], jax.Array] = lambda p: _intensity_jax(p) / mono_I
        self._jit_intensity = jax.jit(_intensity_jax)
        self._jit_intensity_ratio = jax.jit(self._intensity_ratio_jax)

    def intensity_jax(self, scat_pos: jax.Array) -> jax.Array:
        """Differentiable far-field total pressure intensity ``|p(k^)|^2`` (shape ``(D,)``)."""
        return self._intensity_jax(scat_pos)

    def intensity_ratio_jax(self, scat_pos: jax.Array) -> jax.Array:
        """Differentiable intensity divided by bare monopole intensity ``1 / (4*pi)``."""
        return self._intensity_ratio_jax(scat_pos)

    def intensity(self, scat_pos: np.ndarray) -> np.ndarray:
        """Evaluate far-field total pressure intensity ``|p(k^)|^2`` as a NumPy array."""
        p = np.asarray(scat_pos, dtype=np.float64)
        if p.shape != (self.n_spheres, 3):
            raise ValueError(f"Expected scat_pos shape {(self.n_spheres, 3)}, got {p.shape}.")
        return np.asarray(self._jit_intensity(jnp.asarray(p)), dtype=np.float64)

    def intensity_ratio(self, scat_pos: np.ndarray) -> np.ndarray:
        """Evaluate ``I / I_mono`` (1.0 for an unobstructed monopole) as a NumPy array."""
        p = np.asarray(scat_pos, dtype=np.float64)
        if p.shape != (self.n_spheres, 3):
            raise ValueError(f"Expected scat_pos shape {(self.n_spheres, 3)}, got {p.shape}.")
        return np.asarray(self._jit_intensity_ratio(jnp.asarray(p)), dtype=np.float64)

    def value_and_grad(
        self,
        loss_fn: Callable[[jax.Array], Any],
        *,
        has_aux: bool = False,
    ) -> Callable[..., Any]:
        """Return a JIT-compiled ``(value, grad_scat_pos)`` callable for ``loss_fn(scat_pos)``."""
        return jax.jit(jax.value_and_grad(loss_fn, has_aux=has_aux))

    @staticmethod
    def clearances(scat_pos: np.ndarray, sphere_radius: float) -> dict[str, float]:
        """Compute printability clearances for an array of identical spheres."""
        pos = np.asarray(scat_pos, dtype=np.float64)
        dmat = np.linalg.norm(pos[:, None] - pos[None], axis=-1)
        np.fill_diagonal(dmat, np.inf)
        r_e = np.linalg.norm(pos, axis=-1)
        min_center = float(dmat.min())
        return {
            "min_center_dist": min_center,
            "min_surface_gap": min_center - 2.0 * float(sphere_radius),
            "min_emitter_dist": float(r_e.min()),
            "max_radius": float(r_e.max()),
        }
