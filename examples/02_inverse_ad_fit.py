#!/usr/bin/env python3
"""Example 02 — Exact reverse-mode AD surface-relaxation fit (L-BFGS-B) + Gauss-Newton sigma_GN.

Recovers a displaced top-layer Cu(001) spacing (dz_true = -0.12 A) from a noisy synthetic polar scan
using exact JAX adjoint gradients in < 20 s.

Run:
    XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 \
        .venv/bin/python examples/02_inverse_ad_fit.py
"""
from __future__ import annotations

import os
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import jax
import jax.numpy as jnp
import numpy as np
from ase.build import fcc100
from scipy.optimize import minimize

from jaxspec import PEDSetup, UnifiedPED, from_ase
from jaxspec.observables.geometry import theta_scan_eps_sets
from jaxspec.physics.phases import tl_from_delta

jax.config.update("jax_enable_x64", True)


def main():
    t0 = time.perf_counter()
    slab = fcc100("Cu", size=(5, 5, 5), a=3.615, vacuum=8.0)
    z_vals = np.unique(np.round(slab.get_positions()[:, 2], 4))
    layer2 = np.where(np.isclose(slab.get_positions()[:, 2], z_vals[-2], atol=0.05))[0]
    mid_xy = slab.get_positions()[layer2, :2].mean(axis=0)
    i_em = int(layer2[np.argmin(np.linalg.norm(slab.get_positions()[layer2, :2] - mid_xy, axis=1))])
    clu = from_ase(slab, emitter=i_em, radius=4.8, shape="hemisphere")
    pos0 = clu["pos"]
    top_mask = (pos0[:, 2] > 0.5).astype(np.float64)

    t_cu = tl_from_delta([0.45, -0.82, 0.55, 0.18])
    dirs, pols = theta_scan_eps_sets(np.linspace(0.0, 60.0, 21), phi_deg=0.0, th_light_deg=-55.0)
    setup = PEDSetup(
        pos=pos0,
        lmax=np.full(len(pos0), 3, int),
        t=[t_cu] * len(pos0),
        k=7.0 + 0.08j,
        li=0,
        rad=(0.0, 1.0),
        dirs=dirs,
        pols=pols,
        gamma=0.08,
        z_top=clu["z_top"] + 0.5,
        initl=0,
        rad_convention="exact",
    )

    m = UnifiedPED(setup, solver="lu", damping="complex")
    p0 = m.params()
    rest = {k: v for k, v in p0.items() if k != "pos"}
    pos0_j = jnp.asarray(pos0, dtype=jnp.float64)
    top_j = jnp.asarray(top_mask, dtype=jnp.float64)

    # Synthetic data at dz_true = -0.12 A with 0.5% Gaussian noise
    dz_true = -0.12
    dz_init = 0.15
    pos_true = pos0.copy()
    pos_true[:, 2] += dz_true * top_mask
    y_clean = m.forward(dict(p0, pos=jnp.asarray(pos_true)))
    rng = np.random.default_rng(0)
    sigma = 0.005 * float(np.mean(y_clean))
    y_obs = y_clean + rng.normal(0.0, sigma, size=y_clean.shape)
    y_obs_j = jnp.asarray(y_obs, dtype=jnp.float64)

    def loss_fn(dz_j):
        pos_j = pos0_j.at[:, 2].add(dz_j * top_j)
        I = m.intensity(dict(rest, pos=pos_j))
        return 0.5 * jnp.sum(((I - y_obs_j) / sigma) ** 2)

    vg = jax.jit(jax.value_and_grad(loss_fn))
    history = []

    def obj(x):
        v, g = vg(jnp.asarray(x[0], dtype=jnp.float64))
        history.append((float(x[0]), float(v)))
        return float(v), np.array([float(g)], dtype=np.float64)

    res = minimize(obj, np.array([dz_init]), method="L-BFGS-B", jac=True, bounds=[(-0.4, 0.4)])
    dz_fit = float(res.x[0])

    # Exact Gauss-Newton 1-sigma uncertainty via forward-mode AD Jacobian
    def residual_fn(dz_j):
        pos_j = pos0_j.at[:, 2].add(dz_j * top_j)
        I = m.backend.intensities(dict(rest, pos=pos_j), mode="ad")[0]
        return (I - y_obs_j) / sigma

    J = np.asarray(jax.jit(jax.jacfwd(residual_fn))(jnp.asarray(dz_fit, dtype=jnp.float64)))
    sig_gn = float(1.0 / np.sqrt(np.dot(J, J)))
    chi2_red = float(2.0 * res.fun / max(len(y_obs) - 1, 1))

    print("=== Example 02: Exact-AD Surface-Relaxation Fit (Cu(001), L-BFGS-B) ===")
    print(f"  dz_true   = {dz_true:+.4f} A")
    print(f"  dz_init   = {dz_init:+.4f} A  (chi2 = {history[0][1]:.1f})")
    print(f"  dz_fit    = {dz_fit:+.4f} +- {sig_gn:.4f} A  (error = {dz_fit - dz_true:+.4f} A)")
    print(f"  chi2_red  = {chi2_red:.3f}, fev = {len(history)}, wall = {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
