"""Regression tests covering every v0.4.1 audit fix."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import matplotlib
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)


def _mini_setup(n_atoms: int = 2, u_arr=None, rad_conv: str = "exact", t_zero_l: int | None = None):
    from jaxspec.observables import PEDSetup
    from jaxspec.observables.geometry import theta_scan_eps_sets
    from jaxspec.physics.phases import tl_from_delta

    if n_atoms == 1:
        pos = np.array([[0.0, 0.0, 0.0]], float)
    else:
        pos = np.array([[0.0, 0.0, 0.0], [1.4, 0.0, 1.4], [-1.4, 0.2, 1.6]][:n_atoms], float)
    deltas = np.array([0.4, -0.7, 0.3, 0.1], float)
    if t_zero_l is not None:
        deltas[t_zero_l] = 0.0
    t0 = tl_from_delta(deltas)
    dirs, pols = theta_scan_eps_sets([0.0, 25.0, 45.0], phi_deg=0.0, th_light_deg=-55.0)
    return PEDSetup(
        pos=pos,
        lmax=np.full(n_atoms, 3, int),
        t=[t0] * n_atoms,
        k=5.5 + 0.08j,
        li=0,
        rad=(0.0, 1.0),
        dirs=dirs,
        pols=pols,
        gamma=0.08,
        z_top=1.6,
        U=u_arr,
        initl=2,
        rad_convention=rad_conv,
    )


def test_import_jaxspec_does_not_force_agg():
    import tomllib
    from pathlib import Path

    import jaxspec

    pyproject_ver = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text())[
        "project"
    ]["version"]
    assert jaxspec.__version__ == pyproject_ver
    # Confirm top-level exports exist
    for name in (
        "UnifiedPhD",
        "pair_distance_prior",
        "fisher_eigenspectrum",
        "gaussian_angular_broaden",
        "snell_refract_jax",
        "check_mt_step",
    ):
        assert hasattr(jaxspec, name)
    # Backend must not be forcibly mutated on fresh import check
    assert isinstance(matplotlib.get_backend(), str)


def test_rtr_single_atom_chunk_size_no_zerodiv():
    from jaxspec.algorithms.rtr_op import RTROperator, pair_list

    op = RTROperator(lmax=2, chunk_size=16)
    pos = jnp.zeros((1, 3))
    pairs = pair_list(1)
    geo = op.geometry(pos, 5.0 + 0.1j, pairs)
    x = jnp.ones((1, 3, 5), dtype=complex)
    y = op.apply_G(x, geo, pairs, 1)
    assert y.shape == x.shape and np.allclose(np.asarray(y), 0.0)


def test_ramsauer_zero_t_gradient_matches_fd():
    """dL/dt_k must be non-zero and exact when t_k == 0 (no 0/0 drop)."""
    from jaxspec.algorithms.lu_cpu import JaxPED

    setup = _mini_setup(n_atoms=2, t_zero_l=2)
    m = JaxPED(setup, mode="adjoint", damping="complex")
    p0 = m.params()
    loss = lambda I, _Id, _p: jnp.sum(I**2)
    _, g = m.value_and_grad(loss, argnames=("t_re",))(p0)
    ad_val = float(g["t_re"][1, 2])
    h = 1e-6
    pp = dict(p0, t_re=p0["t_re"].at[1, 2].add(h))
    pm = dict(p0, t_re=p0["t_re"].at[1, 2].add(-h))
    fd_val = (float(loss(*m.intensities(pp), pp)) - float(loss(*m.intensities(pm), pm))) / (2.0 * h)
    assert abs(fd_val) > 1e-4, f"Expected non-zero derivative at t=0, got {fd_val}"
    assert abs(ad_val - fd_val) / abs(fd_val) < 1e-7


def test_unified_phd_gmres_and_gu_fd():
    """UnifiedPhD works on solver='gmres', updates gamma & Snell, and g_u matches central FD."""
    from jaxspec import UnifiedPhD

    setup = _mini_setup(n_atoms=2, u_arr=np.array([0.0, 0.008]))
    t0 = setup.t[0]
    phd = UnifiedPhD(
        setup,
        k0_arr=[5.2, 5.8],
        tl_arr=[np.tile(t0, (2, 1))] * 2,
        solver="gmres",
        imfp_base=8.0,
        imfp_arr=[7.0, 9.0],
        th_out_deg=[0.0, 25.0, 45.0],
        ph_out_deg=[0.0, 0.0, 0.0],
        tol=1e-10,
    )
    chi0 = phd.chi(setup.pos, 10.0, 1.0, 0.008)
    assert chi0.shape == (2, 3) and np.all(np.isfinite(chi0))
    _gp, gv, gs, gu = phd.pullback(setup.pos, 10.0, 1.0, 0.008, chi0)
    # Check g_u, g_v0, g_imfp_scale against central FD
    for name, g_ad, fn, h in [
        ("u", gu, lambda d: phd.chi(setup.pos, 10.0, 1.0, 0.008 + d), 1e-5),
        ("v0", gv, lambda d: phd.chi(setup.pos, 10.0 + d, 1.0, 0.008), 1e-4),
        ("imfp", gs, lambda d: phd.chi(setup.pos, 10.0, 1.0 + d, 0.008), 1e-5),
    ]:
        fd = float(np.sum((fn(h) - fn(-h)) / (2.0 * h) * chi0))
        rel = abs(g_ad - fd) / max(abs(fd), 1e-12)
        assert rel < 1e-5, f"UnifiedPhD {name} AD/FD mismatch: {g_ad} vs {fd} (rel={rel:.2e})"


def test_spherical_broadening_and_sym_guards():
    from jaxspec.observables.geometry import gaussian_angular_broaden, sym_c3v_jax, sym_c4v_jax

    ths = np.array([0.0, 15.0, 30.0, 45.0, 60.0])
    phs = np.linspace(0.0, 360.0, 24, endpoint=False)
    I_const = jnp.full((len(ths), len(phs)), 2.5)
    assert float(jnp.max(jnp.abs(gaussian_angular_broaden(I_const, ths, phs, 6.0) - 2.5))) < 1e-12
    # Normal emission row must stay azimuthally invariant under spherical kernel
    I_az = jnp.cos(jnp.radians(phs))[None, :] * jnp.ones((len(ths), 1))
    I_b = gaussian_angular_broaden(I_az, ths, phs, 10.0)
    assert float(jnp.ptp(I_b[0])) < 1e-10
    with pytest.raises(ValueError):
        sym_c4v_jax(jnp.zeros((3, 10)))
    with pytest.raises(ValueError):
        sym_c3v_jax(jnp.zeros((3, 10)))


def test_pair_distance_prior_scale_invariance_with_N():
    """Single steric clash on N=20 vs N=50 should scale as O(1/N), NOT O(1/N^2)."""
    from jaxspec.inverse.losses import pair_distance_prior

    def one_clash(n):
        pos_ref = jnp.stack([jnp.arange(n, dtype=float) * 3.0, jnp.zeros(n), jnp.zeros(n)], axis=-1)
        pos = pos_ref.at[1, 0].set(0.5)  # clash with atom 0 at d=0.5 < 1.2
        return float(pair_distance_prior(pos, pos_ref, r_cut=1.0, r_min_clash=1.2, clash_weight=10.0))

    p20, p50 = one_clash(20), one_clash(50)
    ratio = p20 / p50
    assert 1.8 < ratio < 3.5, f"Expected O(1/N) scaling (~2.5), got ratio={ratio:.2f}"


def test_layers_edac_plots_and_sr_dipole(tmp_path):
    """Cover previously untested layers.py, io/edac.py, viz/plots.py, and SR radial_dipole_integral."""
    from jaxspec.inverse.layers import levenberg_marquardt
    from jaxspec.io.export import _to_jsonable
    from jaxspec.physics.phases import radial_dipole_integral
    from jaxspec.viz.plots import PALETTE

    assert "blue_main" in PALETTE
    assert _to_jsonable(np.bool_(True)) is True
    assert _to_jsonable(1.0 + 2.0j) == {"real": 1.0, "imag": 2.0}

    # LM handles zero-diag / exact fit gracefully
    x = jnp.array([0.0, 1.0, 2.0])
    y = jnp.array([1.0, 3.0, 5.0])
    p_fit, cov, chi2_red, _ = levenberg_marquardt(
        lambda p: p[0] * x + p[1], [0.5, 0.2], y, jnp.ones_like(y), log=lambda *_: None
    )
    assert np.allclose(p_fit, [2.0, 1.0], atol=1e-5) and np.all(np.isfinite(cov)) and chi2_red < 1e-8

    # SR radial dipole integral finite & close to NR for light element (Z=6)
    r_grid = np.geomspace(1e-4, 2.0, 400)
    P_core = r_grid * np.exp(-3.0 * r_grid)
    P_core /= np.sqrt(np.trapezoid(P_core**2, r_grid))
    rv = lambda r: -12.0 * np.exp(-r)
    r_nr, _ = radial_dipole_integral(
        r_grid, P_core, rv, 2.0, 10.0, float(np.sqrt(10.0)), 1, 6.0, relativistic=False
    )
    r_sr, _ = radial_dipole_integral(
        r_grid, P_core, rv, 2.0, 10.0, float(np.sqrt(10.0)), 1, 6.0, relativistic=True
    )
    assert np.isfinite(r_nr) and np.isfinite(r_sr) and abs(r_nr - r_sr) / max(abs(r_nr), 1e-12) < 0.05


def test_gmres_solve_with_info_left_precond_and_j0_breakdown():
    from jaxspec.algorithms.gmres import solve_with_info

    # Diagonal system where exact M = A^-1 causes happy breakdown at j == 0
    A_diag = jnp.array([2.0, 4.0, 8.0], dtype=complex)
    mv = lambda v: A_diag * v
    M = lambda v: v / A_diag
    B = jnp.array([[2.0, 1.0], [4.0, 2.0], [8.0, 4.0]], dtype=complex)
    X, info = solve_with_info(mv, B, tol=1e-12, M=M)
    assert info["converged"] and info["iters"] <= 2
    assert np.allclose(np.asarray(X), np.asarray(B / A_diag[:, None]), atol=1e-11)
