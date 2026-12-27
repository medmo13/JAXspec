"""Restarted GMRES (JAX) for A X = B with a matrix-free A, several right-hand sides.

Supports:
- ``x0`` warm-start initial guess (default zeros).
- ``M`` optional left-preconditioner callable ``v -> M v`` (matching
  ``jax.scipy.sparse.linalg.gmres``: solves ``M A X = M B``).
- ``solve_with_info`` returning ``(X, info)`` with iteration counts (``iters``)
  and true relative residuals ``||A X - B|| / ||B||`` (``rel_res``).

Note: ``jax.scipy.sparse.linalg.gmres`` uses ``jax.lax.custom_linear_solve`` so
reverse-mode AD automatically solves the transposed system ``A^T Lambda = Q``.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.sparse.linalg import gmres as _gmres

jax.config.update("jax_enable_x64", True)


def residual(matvec, X, B):
    """Column-wise true relative residual ||A X - B||_2 / ||B||_2."""
    R = jax.vmap(matvec, in_axes=1, out_axes=1)(X) - B
    return jnp.linalg.norm(R, axis=0) / jnp.maximum(jnp.linalg.norm(B, axis=0), 1e-300)


def solve(matvec, B, tol: float = 1e-10, restart: int = 60, maxiter: int = 20, M=None, x0=None):
    """Solve A X = B for B[n, nrhs] -> X[n, nrhs]. Differentiable via custom_linear_solve.

    ``M`` is a left preconditioner (``M(b - A x)``) matching JAX's ``gmres`` convention.
    """

    def one(b, x0c):
        x, _ = _gmres(
            matvec,
            b,
            x0=x0c,
            tol=tol,
            atol=0.0,
            restart=restart,
            maxiter=maxiter,
            M=M,
            solve_method="batched",
        )
        return x

    if x0 is None:
        x0 = jnp.zeros_like(B)
    return jax.vmap(one, in_axes=(1, 1), out_axes=1)(B, x0)


def solve_with_info(matvec, B, tol: float = 1e-10, restart: int = 60, maxiter: int = 20, M=None, x0=None):
    """Solve A X = B and return ``(X, info)`` with iteration count and true relative residual.

    Uses left preconditioning ``M`` consistently with :func:`solve`.

    ``info`` dict keys:
        - ``rel_res``: np.ndarray [nrhs], true ||A X - B||_2 / ||B||_2
        - ``max_rel_res``: float, max over right-hand sides
        - ``iters``: int, matvec count on the first RHS via left-preconditioned Arnoldi
        - ``converged``: bool, True iff ``max_rel_res <= max(10 * tol, 1e-12)``
    """
    X = solve(matvec, B, tol=tol, restart=restart, maxiter=maxiter, M=M, x0=x0)
    res_vec = residual(matvec, X, B)
    max_res = float(jnp.max(res_vec))

    # Measure matvec count on the first RHS using matching left-preconditioned Arnoldi.
    x0_first = jnp.zeros(B.shape[0], dtype=B.dtype) if x0 is None else x0[:, 0]
    b0 = B[:, 0]
    apply_m = (lambda v: v) if M is None else M
    mb_norm = float(jnp.linalg.norm(apply_m(b0)))
    if mb_norm == 0.0:
        iters = 0
    else:
        x = x0_first
        r = apply_m(b0 - matvec(x))
        rnorm = float(jnp.linalg.norm(r))
        iters = 0
        done = rnorm <= tol * mb_norm
        for _cycle in range(maxiter):
            if done:
                break
            beta = rnorm
            V = [r / beta]
            H = np.zeros((restart + 1, restart), dtype=np.complex128)
            j_last = -1
            for j in range(restart):
                j_last = j
                w = apply_m(matvec(V[j]))
                iters += 1
                for i in range(j + 1):
                    h_ij = complex(jnp.vdot(V[i], w))
                    H[i, j] = h_ij
                    w = w - h_ij * V[i]
                hn = float(jnp.linalg.norm(w))
                H[j + 1, j] = hn
                if hn <= 1e-15:
                    # Happy breakdown (including j == 0)
                    done = True
                    break
                V.append(w / hn)
                e1 = np.zeros(j + 2, dtype=np.complex128)
                e1[0] = beta
                y, *_ = np.linalg.lstsq(H[: j + 2, : j + 1], e1, rcond=None)
                est = float(np.linalg.norm(H[: j + 2, : j + 1] @ y - e1))
                if est <= tol * mb_norm:
                    done = True
                    break
            if not done and j_last >= 0:
                m = j_last + 1
                e1 = np.zeros(m + 1, dtype=np.complex128)
                e1[0] = beta
                y, *_ = np.linalg.lstsq(H[: m + 1, :m], e1, rcond=None)
                dx = sum(y[i] * V[i] for i in range(m))
                x = x + dx
                r = apply_m(b0 - matvec(x))
                rnorm = float(jnp.linalg.norm(r))
                if rnorm <= tol * mb_norm:
                    done = True

    info = {
        "rel_res": np.asarray(res_vec),
        "max_rel_res": max_res,
        "iters": int(iters),
        "converged": bool(max_res <= max(10.0 * tol, 1e-12)),
    }
    return X, info
