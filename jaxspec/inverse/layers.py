"""Structure fit of layer relaxations and inner potential with exact derivatives."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

HB2M = 3.80998212  # hbar^2 / 2m in eV A^2


class LayerFit:
    def __init__(self, models, pos0, tl, k0, top_mask, deep_mask):
        self.models = models
        self.pos0 = jnp.asarray(pos0)
        self.tl = jnp.asarray(tl)
        self.k0 = k0
        self.top = jnp.asarray(top_mask, float)
        self.deep = jnp.asarray(deep_mask, float)
        self.z_top0 = float(np.max(np.asarray(pos0)[np.asarray(top_mask), 2]))

    def geometry(self, p):
        dz = p[0] * self.top + p[1] * self.deep
        pos = self.pos0.at[:, 2].add(dz)
        kr = jnp.sqrt(jnp.maximum(jnp.real(self.k0) ** 2 + p[2] / HB2M, 1e-6))
        return pos, kr + 1j * jnp.imag(self.k0), self.z_top0 + p[0]

    def curves(self, p):
        pos, k, zs = self.geometry(p)
        m0 = self.models[0]
        X = m0.solve_X(pos, self.tl, k)
        out = []
        for m in self.models:
            if m.iem == m0.iem and m.lmax == m0.lmax and m.li == m0.li and m.N == m0.N:
                Xm = X
            else:
                Xm = m.solve_X(pos, self.tl, k)
            I = m.intensity(pos, self.tl, k, X=Xm, z_surf=zs)
            out.append(I / jnp.maximum(jnp.mean(I), 1e-300))
        return jnp.concatenate(out)


def poisson_data(curves_true, counts, rng):
    """Normalized data with Poisson noise at `counts` mean counts per point (per scan)."""
    out, sig = [], []
    for c in curves_true:
        lam = c / c.mean() * counts
        n = rng.poisson(lam) if rng is not None else lam
        out.append(n / n.mean())
        sig.append(np.sqrt(np.maximum(lam, 1.0)) / n.mean())
    return np.concatenate(out), np.concatenate(sig)


def levenberg_marquardt(
    fun,
    p0,
    y,
    sig,
    max_iter: int = 20,
    tol: float = 1e-7,
    xtol: float = 1e-6,
    lam: float = 1e-3,
    log=print,
    bounds=None,
):
    """Minimize sum(((fun(p) - y)/sig)^2) using exact JAX forward-mode Jacobians."""
    res = jax.jit(lambda p: (fun(p) - y) / sig)
    jac = jax.jit(jax.jacfwd(lambda p: (fun(p) - y) / sig))
    p = jnp.asarray(p0, float)
    r = res(p)
    chi2 = float(r @ r)
    hist = [(np.asarray(p).tolist(), chi2)]
    for it in range(max_iter):
        J = jac(p)
        A = J.T @ J
        g = J.T @ r
        while True:
            dp = -jnp.linalg.solve(A + lam * jnp.diag(jnp.maximum(jnp.diag(A), 1e-12)), g)
            pn = p + dp
            if bounds is not None:
                pn = jnp.clip(pn, jnp.asarray(bounds[0], float), jnp.asarray(bounds[1], float))
                dp = pn - p
            rn = res(pn)
            c2 = float(rn @ rn)
            if c2 < chi2:
                lam = max(lam / 5, 1e-9)
                break
            lam *= 5
            if lam > 1e8:
                break
        if c2 >= chi2:
            break
        conv = abs(chi2 - c2) / max(chi2, 1e-300) < tol or float(jnp.max(jnp.abs(dp))) < xtol
        p, r, chi2 = pn, rn, c2
        hist.append((np.asarray(p).tolist(), chi2))
        log(f"  it {it}  p = {np.array2string(np.asarray(p), precision=5)}  chi2 = {chi2:.6g}")
        if conv:
            break
    J = jac(p)
    dof = max(len(y) - len(p), 1)
    cov = np.linalg.pinv(np.asarray(J.T @ J))
    return np.asarray(p), cov, chi2 / dof, hist
