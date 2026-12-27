"""Uncertainty quantification: Fisher information matrix, Gauss-Newton covariance, and CRB."""

from __future__ import annotations

import numpy as np


def fisher_matrix(J, sigma):
    """Fisher information matrix F = J^T diag(1 / sigma^2) J.

    J: (n_obs, n_par) Jacobian matrix d(model)/d(param).
    sigma: scalar or (n_obs,) standard deviation of each observation.
    """
    J = np.asarray(J, dtype=np.float64)
    sig = np.asarray(sigma, dtype=np.float64)
    if sig.ndim == 0:
        Jw = J / sig
    else:
        Jw = J / sig[:, None]
    return Jw.T @ Jw


def gauss_newton_cov(J, sigma, rcond: float = 1e-12):
    """Gauss-Newton parameter covariance matrix inv(F) (uses pinv for near-singular F)."""
    F = fisher_matrix(J, sigma)
    return np.linalg.pinv(F, rcond=rcond)


def cramer_rao_bounds(J, sigma, rcond: float = 1e-12):
    """Lower-bound 1-sigma parameter uncertainties sqrt(diag(inv(F))) and condition number."""
    F = fisher_matrix(J, sigma)
    cov = np.linalg.pinv(F, rcond=rcond)
    eigvals = np.linalg.eigvalsh(F)
    cond = float(eigvals.max() / max(eigvals.min(), 1e-300))
    sd = np.sqrt(np.maximum(np.diag(cov), 0.0))
    return sd, cov, cond


def fisher_eigenspectrum(J, sigma, r_hat=None, rank_tol: float = 1e-3):
    """Analyze the eigenspectrum of the Fisher information matrix.

    Returns eigenvalues/eigenvectors (sorted descending), effective rank
    (``lambda_k > rank_tol * lambda_max``), condition number, stiffest/softest
    1-sigma uncertainties, and optional radial projection ``|v_k . r_hat|^2``
    when ``r_hat`` has shape ``(n_atoms, 3)`` and ``J`` has ``3 * n_atoms`` columns.
    """
    F = fisher_matrix(J, sigma)
    vals, vecs = np.linalg.eigh(F)
    order = np.argsort(vals)[::-1]
    eigvals = np.maximum(vals[order], 1e-300)
    eigvecs = vecs[:, order]
    eff_rank = int(np.sum(eigvals > rank_tol * eigvals[0]))
    cond = float(eigvals[0] / eigvals[-1])
    rad_frac = None
    if r_hat is not None:
        rh = np.asarray(r_hat, dtype=np.float64)
        n_at = rh.shape[0]
        if eigvecs.shape[0] == 3 * n_at:
            rad_frac = np.array(
                [
                    float(np.sum(np.sum(eigvecs[:, k].reshape(n_at, 3) * rh, axis=1) ** 2))
                    for k in range(eigvecs.shape[1])
                ]
            )
    return {
        "eigvals": eigvals,
        "eigvecs": eigvecs,
        "eff_rank": eff_rank,
        "cond": cond,
        "sigma_stiff": float(1.0 / np.sqrt(eigvals[0])),
        "sigma_soft": float(1.0 / np.sqrt(eigvals[-1])),
        "radial_fraction": rad_frac,
    }


__all__ = ["cramer_rao_bounds", "fisher_eigenspectrum", "fisher_matrix", "gauss_newton_cov"]
