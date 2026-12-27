"""Gradient-based and multi-start optimizers for JAXspec inverse problems."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from .layers import levenberg_marquardt


def minimize_lbfgs(
    value_and_grad_fn, x0, bounds=None, maxiter: int = 100, ftol: float = 1e-12, gtol: float = 1e-8
):
    """Run SciPy L-BFGS-B using an exact ``x -> (float_loss, np_grad)`` callable."""
    x0 = np.asarray(x0, dtype=np.float64)

    def fun(x):
        val, grad = value_and_grad_fn(x)
        return float(val), np.asarray(grad, dtype=np.float64)

    return minimize(
        fun,
        x0,
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"maxiter": maxiter, "ftol": ftol, "gtol": gtol},
    )


def multi_start_lbfgs(value_and_grad_fn, starts, bounds=None, **kwargs):
    """Run ``minimize_lbfgs`` from multiple starting points; return ``(best_res, all_results)``."""
    results = [minimize_lbfgs(value_and_grad_fn, x0, bounds=bounds, **kwargs) for x0 in starts]
    best = min(results, key=lambda r: r.fun)
    return best, results


__all__ = ["levenberg_marquardt", "minimize_lbfgs", "multi_start_lbfgs"]
