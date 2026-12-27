"""Unit tests for v0.7.0 physics, observables, and inverse upgrades."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from jaxspec.inverse import fisher_eigenspectrum, pair_distance_prior
from jaxspec.observables import (
    PEDSetup,
    UnifiedPhD,
    gaussian_angular_broaden,
    snell_refract_jax,
    subtract_linear_polar_bg_jax,
    sym_c3v_jax,
    sym_c4v_jax,
)
from jaxspec.physics.phases import C_RY, phase_shift, phase_shifts
from jaxspec.physics.potential import BOHR, atomic_functions, build_cluster, check_mt_step

jax.config.update("jax_enable_x64", True)


def test_scalar_relativistic_nr_limit_and_heavy_z():
    """Koelling-Harmon SR matches NR as c -> inf and shifts Au (Z=79) far more than C (Z=6)."""

    def yukawa_pot(Z):
        return lambda r: -2.0 * Z * np.exp(-1.1 * r)

    # 1. Exact NR limit on Au (Z=79) with c_ry = 1e8
    rv_au = yukawa_pot(79.0)
    E, R = 16.0, 2.7
    k = float(np.sqrt(E))
    for l in (0, 1, 2, 3):
        d_nr = phase_shift(rv_au, R, E, k, l, 79.0, relativistic=False)
        d_lim = phase_shift(rv_au, R, E, k, l, 79.0, relativistic=True, c_ry=1e8)
        assert abs(d_nr - d_lim) < 1e-8, f"l={l}: NR={d_nr}, SR(c=1e8)={d_lim}"

    # 2. Physical SR effect: large on Au (Z=79) s-wave, tiny on C (Z=6)
    d_au_nr = phase_shifts(rv_au, R, E, k, 3, 79.0, relativistic=False)
    d_au_sr = phase_shifts(rv_au, R, E, k, 3, 79.0, relativistic=True, c_ry=C_RY)
    assert abs(d_au_sr[0] - d_au_nr[0]) > 0.05, "Expected significant SR shift on Au s-wave"

    rv_c = yukawa_pot(6.0)
    d_c_nr = phase_shifts(rv_c, 1.35, E, k, 3, 6.0, relativistic=False)
    d_c_sr = phase_shifts(rv_c, 1.35, E, k, 3, 6.0, relativistic=True, c_ry=C_RY)
    assert np.max(np.abs(d_c_sr - d_c_nr)) < 0.02, "Expected tiny SR shift on C (Z=6)"


def test_differentiable_angular_broadening_and_snell():
    """Verify angular broadening, Snell refraction AD, and C3v/C4v idempotence."""
    thetas = jnp.linspace(4.0, 76.0, 19)
    phis = jnp.linspace(0.0, 360.0, 36, endpoint=False)
    # Constant preservation
    const_img = jnp.full((len(thetas), len(phis)), 3.14159)
    out_c = gaussian_angular_broaden(const_img, thetas, phis, 4.0)
    assert np.max(np.abs(np.asarray(out_c - const_img))) < 1e-13

    # AD vs central FD for fwhm_deg
    rng = np.random.default_rng(7)
    img = jnp.asarray(rng.uniform(0.0, 1.0, (len(thetas), len(phis))))
    loss_f = lambda w: jnp.sum(gaussian_angular_broaden(img, thetas, phis, w) ** 2)
    ad_w = float(jax.grad(loss_f)(3.5))
    h = 1e-5
    fd_w = float((loss_f(3.5 + h) - loss_f(3.5 - h)) / (2.0 * h))
    assert abs(ad_w - fd_w) / max(abs(fd_w), 1e-10) < 1e-6

    # Snell refraction AD vs FD wrt v0_ev
    th_r = jnp.radians(jnp.array([20.0, 45.0, 70.0]))
    ph_r = jnp.radians(jnp.array([0.0, 35.0, 110.0]))
    loss_s = lambda v0: jnp.sum(
        snell_refract_jax(th_r, ph_r, v0, 500.0)[0] ** 2 + snell_refract_jax(th_r, ph_r, v0, 500.0)[1]
    )
    ad_v = float(jax.grad(loss_s)(12.0))
    fd_v = float((loss_s(12.0 + 1e-4) - loss_s(12.0 - 1e-4)) / 2e-4)
    assert abs(ad_v - fd_v) / max(abs(fd_v), 1e-10) < 1e-6

    # Symmetry idempotence and linear bg zeroing on linear input
    s4 = sym_c4v_jax(img)
    assert np.max(np.abs(np.asarray(sym_c4v_jax(s4) - s4))) < 1e-13
    s3 = sym_c3v_jax(img)
    assert np.max(np.abs(np.asarray(sym_c3v_jax(s3) - s3))) < 1e-13
    lin = (2.0 + 0.05 * thetas)[:, None] * jnp.ones((1, len(phis)))
    assert np.max(np.abs(np.asarray(subtract_linear_polar_bg_jax(lin, thetas)))) < 1e-12


def test_pair_distance_prior_invariance_and_grad():
    """Verify zero at ref, SO(3)+translation invariance, steric clash, and AD vs FD."""
    pos_ref = jnp.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.2, 0.5], [0.0, 0.0, 2.5]])
    assert float(pair_distance_prior(pos_ref, pos_ref)) == 0.0

    # Perturbed, translated, rotated
    dp = jnp.array([[0.0, 0.0, 0.0], [0.08, -0.05, 0.03], [-0.04, 0.06, -0.02], [0.02, 0.03, -0.07]])
    p1 = pos_ref + dp
    ang = 0.73
    R = jnp.array([[np.cos(ang), -np.sin(ang), 0.0], [np.sin(ang), np.cos(ang), 0.0], [0.0, 0.0, 1.0]])
    p2 = p1 @ R.T + jnp.array([3.1, -1.7, 5.2])
    v1 = float(pair_distance_prior(p1, pos_ref))
    v2 = float(pair_distance_prior(p2, pos_ref))
    assert abs(v1 - v2) < 1e-12

    # AD vs FD
    g_ad = np.asarray(jax.grad(lambda p: pair_distance_prior(p, pos_ref))(p1), float)
    h = 1e-6
    p_p = p1.at[1, 0].add(h)
    p_m = p1.at[1, 0].add(-h)
    fd = float((pair_distance_prior(p_p, pos_ref) - pair_distance_prior(p_m, pos_ref)) / (2.0 * h))
    assert abs(g_ad[1, 0] - fd) / max(abs(fd), 1e-10) < 1e-7

    # Steric clash wall activates sharply below r_min_clash=1.2
    p_clash = pos_ref.at[1, 0].set(0.7)
    assert float(pair_distance_prior(p_clash, pos_ref)) > 1.0


def test_fisher_eigenspectrum_radial_vs_transverse():
    """Verify exact rank and radial/transverse decomposition on analytic 2-atom Jacobian."""
    # 2 atoms (6 coords): atom 0 along +z (0,0,1), atom 1 along +x (1,0,0)
    r_hat = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    # Stiffest mode along x of atom 0 (transverse), softest along z of atom 0 (radial)
    J = np.array(
        [
            [100.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 20.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.1, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 50.0, 0.0],
        ]
    )
    sp = fisher_eigenspectrum(J, sigma=1.0, r_hat=r_hat, rank_tol=1e-3)
    assert sp["eff_rank"] == 3  # 100^2, 50^2, 20^2 are > 1e-3 * 100^2
    assert abs(sp["sigma_stiff"] - 0.01) < 1e-12
    assert abs(sp["radial_fraction"][0] - 0.0) < 1e-12  # pure transverse


def test_unified_phd_forward_and_ad():
    """Verify UnifiedPhD multi-energy chi and exact pullback against central FD on CPU."""
    pos = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 2.1], [1.8, 0.0, 1.4]])
    lmax = 2
    t0 = np.array([0.2 + 0.1j, -0.15 + 0.25j, 0.05 + 0.08j])
    t1 = t0 * 0.9
    tl_arr = np.array([[t0, t0, t0], [t1, t1, t1]])
    k0_arr = np.array([5.0, 5.5])
    dirs = np.array([[0.0, 0.0, 1.0], [0.2, 0.0, np.sqrt(0.96)]])
    pols = np.tile(np.array([[[1.0, 0.0, 0.0]]]), (2, 1, 1))
    setup = PEDSetup(
        pos=pos,
        lmax=np.full(3, lmax, int),
        t=[t0, t0, t0],
        k=5.0 + 0.06j,
        li=0,
        rad=(0.0, 1.0),
        dirs=dirs,
        pols=pols,
        gamma=0.06,
        z_top=2.2,
        U=np.array([0.0, 0.005, 0.005]),
        initl=2,
    )
    phd = UnifiedPhD(setup, k0_arr, tl_arr, solver="lu", damping="complex", imfp_base=8.0)
    chi0 = phd.chi(pos, 5.0, 1.0, 0.005)
    assert chi0.shape == (2, 2)
    target = chi0 * 0.8 + 0.05
    ct = 2.0 * (chi0 - target)
    gp, gv, gs, gu = phd.pullback(pos, 5.0, 1.0, 0.005, ct)
    h = 1e-6

    def loss(p, v, s, u):
        c = phd.chi(p, v, s, u)
        return float(np.sum((c - target) ** 2))

    fd_z = (
        loss(pos + np.array([[0, 0, 0], [0, 0, h], [0, 0, 0]]), 5.0, 1.0, 0.005)
        - loss(pos - np.array([[0, 0, 0], [0, 0, h], [0, 0, 0]]), 5.0, 1.0, 0.005)
    ) / (2.0 * h)
    fd_v = (loss(pos, 5.0 + h, 1.0, 0.005) - loss(pos, 5.0 - h, 1.0, 0.005)) / (2.0 * h)
    fd_s = (loss(pos, 5.0, 1.0 + h, 0.005) - loss(pos, 5.0, 1.0 - h, 0.005)) / (2.0 * h)
    assert abs(gp[1, 2] - fd_z) / max(abs(fd_z), 1e-10) < 1e-6
    assert abs(gv - fd_v) / max(abs(fd_v), 1e-10) < 1e-6
    assert abs(gs - fd_s) / max(abs(fd_s), 1e-10) < 1e-6
    assert np.isfinite(gu)


def test_check_mt_step_diagnostic():
    """Verify check_mt_step flags the large 2D-gap MT step on a small graphene-like cluster."""
    c_fn = atomic_functions(6, "[He] 2s2 2p2")
    pos = np.array([[0.0, 0.0, 0.0], [1.42, 0.0, 0.0], [-0.71, 1.23, 0.0], [-0.71, -1.23, 0.0]]) / BOHR
    cl = build_cluster(pos, np.full(4, 6.0), [c_fn] * 4, n_mc=40_000, seed=0)
    diag = check_mt_step(cl, 24.0, xalpha=0.0, xc="hl")
    assert set(diag.keys()) == {"vcon_ev", "v_rmt_ev", "step_ev", "recommend_continuous"}
    assert diag["recommend_continuous"] is True
    assert abs(diag["step_ev"]) > 5.0
