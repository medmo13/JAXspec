"""Physics-invariant and reverse-mode AD tests for jaxspec.observables.acoustic."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxspec.observables.acoustic import (
    AcousticArray,
    penetrable_sphere_tmatrix,
    rigid_sphere_tmatrix,
    unit_hemisphere_grid,
)

jax.config.update("jax_enable_x64", True)


def test_rigid_sphere_optical_theorem():
    t_l = rigid_sphere_tmatrix(ka=3.66, lmax=8)
    assert t_l.shape == (9,)
    # MST convention: Im(t_l) = |t_l|^2 (unitary elastic scattering)
    np.testing.assert_allclose(t_l.imag, np.abs(t_l) ** 2, atol=1e-13)


def test_penetrable_approaches_rigid_limit():
    ka = 2.4
    t_rig = rigid_sphere_tmatrix(ka=ka, lmax=5)
    t_pen = penetrable_sphere_tmatrix(ka=ka, k_in_a=ka * (343.0 / 2200.0), rho_ratio=1e9, lmax=5)
    np.testing.assert_allclose(t_pen, t_rig, rtol=1e-6, atol=1e-7)


def test_acoustic_so3_invariance():
    k_mm = 2.0 * np.pi * 40e3 / 343.0 * 1e-3
    t_l = rigid_sphere_tmatrix(ka=k_mm * 5.0, lmax=3)
    dirs, _, _ = unit_hemisphere_grid(6, 12)
    pos = np.array([[18.0, 4.0, 10.0], [-12.0, 14.0, 8.0], [2.0, -19.0, 14.0]])

    # Arbitrary SO(3) rotation around axis (1, 1, 1)
    u = np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0)
    ang = 0.73
    K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
    R = np.eye(3) + np.sin(ang) * K + (1.0 - np.cos(ang)) * (K @ K)

    m1 = AcousticArray(3, k_mm, t_l, dirs)
    m2 = AcousticArray(3, k_mm, t_l, dirs @ R.T)
    np.testing.assert_allclose(m1.intensity_ratio(pos), m2.intensity_ratio(pos @ R.T), rtol=1e-10, atol=1e-11)


def test_acoustic_reverse_mode_ad_vs_finite_diff():
    k_mm = 2.0 * np.pi * 40e3 / 343.0 * 1e-3
    t_l = rigid_sphere_tmatrix(ka=k_mm * 5.0, lmax=3)
    dirs, _, _ = unit_hemisphere_grid(6, 10)
    weights = np.linspace(0.5, 1.5, len(dirs))
    model = AcousticArray(3, k_mm, t_l, dirs)

    pos0 = np.array([[18.0, 3.0, 10.0], [-13.0, 15.0, 7.0], [1.0, -20.0, 15.0]])
    w_j = jnp.asarray(weights)

    def loss(p):
        return jnp.sum(w_j * model.intensity_ratio_jax(p))

    val, g_ad = model.value_and_grad(loss)(jnp.asarray(pos0))
    assert np.isfinite(float(val))
    g_ad_np = np.asarray(g_ad)

    eps = 1e-5
    g_fd = np.zeros_like(pos0)
    for i in range(pos0.shape[0]):
        for c in range(3):
            dp = np.zeros_like(pos0)
            dp[i, c] = eps
            g_fd[i, c] = (float(loss(jnp.asarray(pos0 + dp))) - float(loss(jnp.asarray(pos0 - dp)))) / (
                2.0 * eps
            )

    rel_err = np.linalg.norm(g_ad_np - g_fd) / np.linalg.norm(g_fd)
    assert rel_err < 1e-7


def test_acoustic_input_validation():
    with pytest.raises(ValueError):
        rigid_sphere_tmatrix(-1.0, 3)
    with pytest.raises(ValueError):
        penetrable_sphere_tmatrix(1.0, 1.0, 0.0, 3)
    t_l = rigid_sphere_tmatrix(1.0, 2)
    dirs, _, _ = unit_hemisphere_grid(4, 6)
    with pytest.raises(ValueError):
        AcousticArray(0, 0.5, t_l, dirs)
    m = AcousticArray(2, 0.5, t_l, dirs)
    with pytest.raises(ValueError):
        m.intensity(np.zeros((3, 3)))
