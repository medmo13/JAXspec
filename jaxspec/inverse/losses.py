"""Differentiable objective functions for PED/PhD."""

from __future__ import annotations

import jax.numpy as jnp


def chi(I, I0):
    """Modulation function chi = I / I0 - 1."""
    return I / jnp.maximum(I0, 1e-300) - 1.0


def r_factor(chi_t, chi_e, w=None):
    """Normalized R-factor: sum w (chi_t - chi_e)^2 / sum w (chi_t^2 + chi_e^2)."""
    w = jnp.ones_like(chi_t) if w is None else w
    return jnp.sum(w * (chi_t - chi_e) ** 2) / jnp.maximum(jnp.sum(w * (chi_t**2 + chi_e**2)), 1e-300)


def poisson_nll(I, counts):
    """Negative Poisson log-likelihood (up to a constant) with optimal scale c = sum n / sum I."""
    c = jnp.sum(counts) / jnp.maximum(jnp.sum(I), 1e-300)
    lam = jnp.maximum(c * I, 1e-300)
    return jnp.sum(lam - counts * jnp.log(lam))


def pair_distance_prior(
    pos,
    pos_ref,
    r_cut: float = 3.5,
    r_min_clash: float = 1.2,
    sigma_bond: float = 0.15,
    clash_weight: float = 10.0,
):
    """SO(3)- and translation-invariant harmonic bond-length + steric-clash regularizer.

    Penalizes ``mean(((r_ij - r_ij^0) / sigma_bond)^2)`` over reference bonded pairs
    ``0 < r_ij^0 <= r_cut`` plus ``clash_weight * sum(relu(r_min_clash - r_ij)^2) / N``
    over all distinct pairs (normalized per atom, not ``O(N^2)``, so steric walls stay
    effective on large clusters).
    """
    n = pos.shape[0]
    diff_ref = pos_ref[:, None, :] - pos_ref[None, :, :]
    d_ref = jnp.sqrt(jnp.sum(diff_ref * diff_ref, axis=-1) + 1e-24)
    diff = pos[:, None, :] - pos[None, :, :]
    d = jnp.sqrt(jnp.sum(diff * diff, axis=-1) + 1e-24)
    tri = jnp.triu(jnp.ones((n, n), dtype=bool), k=1)
    bond_mask = tri & (d_ref <= r_cut)
    bond_err = jnp.where(bond_mask, ((d - d_ref) / sigma_bond) ** 2, 0.0)
    n_bonds = jnp.maximum(jnp.sum(bond_mask), 1.0)
    clash = jnp.where(tri, jnp.maximum(r_min_clash - d, 0.0) ** 2, 0.0)
    n_atoms = jnp.maximum(jnp.asarray(n, dtype=pos.dtype), 1.0)
    return jnp.sum(bond_err) / n_bonds + clash_weight * (jnp.sum(clash) / n_atoms)
