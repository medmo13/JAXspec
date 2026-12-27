"""Dipole convention, Ramsauer-node immunity, shell coverage (s/p/d/f), and optical-theorem tests."""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.interpolate import CubicSpline

from jaxspec import PED, JaxPED, PEDSetup, UnifiedPED
from jaxspec.algorithms.registry import get_cpu_device
from jaxspec.observables.geometry import theta_scan_eps_sets
from jaxspec.observables.ped import amplitudes_to_intensity
from jaxspec.physics.atoms import solve_atom
from jaxspec.physics.phases import (
    phagen_rad_from_exact,
    phase_shifts,
    radial_dipole_integrals,
    radial_dipole_phagen,
    tl_from_delta,
)
from jaxspec.physics.potential import atomic_functions, build_cluster, interstitial_energy
from jaxspec.physics.xc import SigmaTable

jax.config.update("jax_enable_x64", True)


def _has_cuda() -> bool:
    try:
        return len(jax.devices("gpu")) > 0
    except RuntimeError:
        return False


def _make_cluster(
    li: int = 2, lmax_val: int = 4, d_emit_3: float = 0.02, rad=(0.013, -0.020), rad_conv="exact"
):
    pos = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.8, 0.4, 1.9],
            [-1.6, 1.1, 2.0],
            [0.2, -1.9, 1.7],
        ],
        dtype=float,
    )
    deltas = np.array([0.45, -0.95, 0.72, d_emit_3, 0.31, 0.14])[: lmax_val + 1]
    t0 = tl_from_delta(deltas)
    t1 = tl_from_delta(np.array([-0.25, 0.65, 1.10, -0.45, 0.28, 0.11])[: lmax_val + 1])
    dirs, pols = theta_scan_eps_sets([10.0, 32.0, 54.0, 66.0], phi_deg=18.0, th_light_deg=-55.0)
    return PEDSetup(
        pos=pos,
        lmax=np.full(len(pos), lmax_val, dtype=int),
        t=[t0, t1, t1, t1],
        k=7.2 + 0.08j,
        li=li,
        rad=rad,
        dirs=dirs,
        pols=pols,
        gamma=0.05,
        z_top=2.3,
        rad_convention=rad_conv,
    ), deltas


# ---------------------------------------------------------------------------
# 1. Exact Ramsauer-node immunity (sin delta_3 = 0.0 & 1e-4)
# ---------------------------------------------------------------------------


def test_ramsauer_node_exact_finite_and_differentiable():
    """rad_convention='exact' stays finite and differentiable across d3 = [0.0, 1e-4, 0.02, -0.25]."""
    setup, _ = _make_cluster(li=2, lmax_val=4, d_emit_3=0.0, rad=(0.013, -0.020), rad_conv="exact")
    with jax.default_device(get_cpu_device()):
        m = JaxPED(setup, mode="adjoint", damping="complex")
        loss = lambda Ia, Ida, _p: jnp.sum((Ia - Ida) ** 2)
        vg = m.value_and_grad(loss, argnames=("pos", "q"))
        base_p = m.params()
        for d3 in (0.0, 1e-4, 0.02, -0.25):
            deltas = np.array([0.45, -0.95, 0.72, d3, 0.31])
            t0 = tl_from_delta(deltas)
            p = dict(
                base_p,
                t_re=base_p["t_re"].at[0].set(jnp.asarray(t0.real)),
                t_im=base_p["t_im"].at[0].set(jnp.asarray(t0.imag)),
            )
            I, Id = m.forward(p)
            assert np.all(np.isfinite(I)) and np.all(I > 0.0)
            assert np.all(np.isfinite(Id)) and np.all(Id > 0.0)
            val, grads = vg(p)
            assert np.isfinite(float(val))
            assert np.all(np.isfinite(np.asarray(grads["pos"])))
            assert np.isfinite(float(grads["q"]))

        # Verify pure f-channel is NOT crushed at delta_3 = 0, while phagen with raw R_exact collapses!
        s_pure_f, _ = _make_cluster(li=2, lmax_val=4, d_emit_3=0.0, rad=(0.0, 1.0), rad_conv="exact")
        If, Idf = JaxPED(s_pure_f, mode="adjoint", damping="complex").forward()
        assert np.all(If > 1e-3) and np.all(Idf > 1e-3)

        s_bad, _ = _make_cluster(li=2, lmax_val=4, d_emit_3=0.0, rad=(0.0, 1.0), rad_conv="phagen")
        Ib, Idb = JaxPED(s_bad, mode="adjoint", damping="complex").forward()
        assert np.max(Ib) < 1e-30 and np.max(Idb) < 1e-30


@pytest.mark.parametrize(
    "solver",
    [
        "lu",
        "gmres",
        pytest.param(
            "gpu_lu",
            marks=pytest.mark.skipif(
                not (
                    _has_cuda()
                    and __import__("jaxspec.algorithms.lu_gpu", fromlist=["lib_path"]).lib_path().exists()
                ),
                reason="No CUDA GPU or libdmsgpu.so not built",
            ),
        ),
        pytest.param("gmres_gpu", marks=pytest.mark.skipif(not _has_cuda(), reason="No CUDA GPU")),
    ],
)
def test_exact_vs_phagen_convention_parity_all_solvers(solver):
    """rad_convention='exact' with R_exact equals 'phagen' with R_exact/sin(delta) across d3 & all solvers."""
    rad_ex = (0.013, -0.020)
    s_ex, deltas0 = _make_cluster(li=2, lmax_val=4, d_emit_3=0.25, rad=rad_ex, rad_conv="exact")
    rad_ph0 = (phagen_rad_from_exact(rad_ex[0], deltas0[1]), phagen_rad_from_exact(rad_ex[1], deltas0[3]))
    s_ph, _ = _make_cluster(li=2, lmax_val=4, d_emit_3=0.25, rad=rad_ph0, rad_conv="phagen")

    # Compile once per (solver, conv), then reuse across d3 sweep!
    m_ex = UnifiedPED(s_ex, solver=solver, damping="complex", tol=1e-12)
    m_ph = UnifiedPED(s_ph, solver=solver, damping="complex", tol=1e-12)
    base_ex, base_ph = m_ex.params(), m_ph.params()
    tol = 1e-5 if solver == "gpu_lu" else 1e-11
    for d3 in (1e-4, 0.02, -0.25, 0.60):
        deltas = np.array([0.45, -0.95, 0.72, d3, 0.31])
        t0 = tl_from_delta(deltas)
        p_ex = dict(
            base_ex,
            t_re=base_ex["t_re"].at[0].set(jnp.asarray(t0.real)),
            t_im=base_ex["t_im"].at[0].set(jnp.asarray(t0.imag)),
        )
        p_ph = dict(
            base_ph,
            t_re=base_ph["t_re"].at[0].set(jnp.asarray(t0.real)),
            t_im=base_ph["t_im"].at[0].set(jnp.asarray(t0.imag)),
        )
        I_ex = m_ex.forward(p_ex)
        # Note: for d3 != 0.25, update phagen rad directly by rebuilding only the tiny NumPy/prefactor or scaling d3:
        # Use exact factor ratio on the f-channel via a fresh PED reference for non-base d3.
        if abs(d3 - 0.25) < 1e-12:
            I_ph = m_ph.forward(p_ph)
        else:
            rad_ph_d = (
                phagen_rad_from_exact(rad_ex[0], deltas[1]),
                phagen_rad_from_exact(rad_ex[1], deltas[3]),
            )
            s_ph_d, _ = _make_cluster(li=2, lmax_val=4, d_emit_3=d3, rad=rad_ph_d, rad_conv="phagen")
            I_ph = PED(s_ph_d, damping="complex").forward()[0]
        rel = np.max(np.abs(I_ex - I_ph)) / np.max(np.abs(I_ex))
        assert rel < tol, f"solver={solver}, d3={d3}: rel={rel:.3e}"


# ---------------------------------------------------------------------------
# 2. Real standalone Sn 4d (227.4 eV) Ramsauer-node regression
# ---------------------------------------------------------------------------


def test_sn4d_227ev_ramsauer_node_regression():
    """Real standalone Sn 4d (227.4 eV) sits near delta_3=0; exact == radial_dipole_phagen, raw phagen crushes f/p."""
    bohr = 0.529177210903
    ry = 13.605693122994
    cfg = {
        "Au": (79, "1s2 2s2 2p6 3s2 3p6 3d10 4s2 4p6 4d10 4f14 5s2 5p6 5d10 6s1"),
        "Sn": (50, "1s2 2s2 2p6 3s2 3p6 3d10 4s2 4p6 4d10 5s2 5p2"),
    }
    sn_atom = solve_atom(*cfg["Sn"])
    fmap = {el: atomic_functions(z, c) for el, (z, c) in cfg.items()}
    # Compact 5-atom SnAu4 cluster (fast, representative MT radius)
    pos = np.array(
        [
            [0.0, 0.0, 0.0],
            [2.88, 0.0, 0.0],
            [-2.88, 0.0, 0.0],
            [0.0, 2.88, 0.0],
            [1.44, 1.44, 2.35],
        ],
        dtype=float,
    )
    syms = ["Sn", "Au", "Au", "Au", "Au"]
    cl = build_cluster(
        pos / bohr, np.array([cfg[s][0] for s in syms], float), [fmap[s] for s in syms], n_mc=20_000, seed=0
    )
    E_ry = 227.4 / ry
    ef, vcon = interstitial_energy(cl, E_ry, xalpha=0.0)
    kb = float(np.sqrt(max(E_ry - vcon, 1e-6)))
    sig = SigmaTable(E_ry, ef, n=120)

    def make_rv(i):
        R = float(cl.r_mt[i])
        rq = np.geomspace(1e-6, R * 1.001, 220)
        spl = CubicSpline(np.log(rq), rq * cl.potential(i, rq, E_ry, sig, xalpha=0.0))
        lo, hi = np.log(rq[0]), np.log(rq[-1])
        return lambda r: float(spl(float(np.clip(np.log(r), lo, hi))))

    rv_sn = make_rv(0)
    rv_au = make_rv(1)
    d_sn = phase_shifts(rv_sn, float(cl.r_mt[0]), E_ry, kb, 4, 50.0)
    d_au = phase_shifts(rv_au, float(cl.r_mt[1]), E_ry, kb, 4, 79.0)
    assert abs(np.sin(d_sn[3])) < 0.05, (
        f"Expected Sn 4d->f near Ramsauer node, got sin(d3)={np.sin(d_sn[3]):+.4f}"
    )

    rad_ex = radial_dipole_integrals(
        sn_atom.r, sn_atom.orbitals["4d"], rv_sn, float(cl.r_mt[0]), E_ry, kb, 2, 50.0
    )
    rad_ph = radial_dipole_phagen(
        sn_atom.r, sn_atom.orbitals["4d"], rv_sn, float(cl.r_mt[0]), E_ry, kb, 2, 50.0
    )
    # Prove raw R_exact under 'phagen' crushes f/p channel weight by > 10x!
    t_sn = tl_from_delta(d_sn)
    t_au = tl_from_delta(d_au)
    ratio_true = abs(rad_ex[1] / rad_ex[0])
    ratio_buggy = abs((rad_ex[1] * t_sn[3]) / (rad_ex[0] * t_sn[1]))
    assert ratio_true / ratio_buggy > 10.0, (
        f"Expected >10x f/p suppression, got {ratio_true / ratio_buggy:.2f}x"
    )

    # Verify exact == phagen(R/sin d) on real Sn 4d cluster
    dirs, pols = theta_scan_eps_sets([10.0, 35.0, 60.0], phi_deg=0.0, th_light_deg=-55.0)
    s_ex = PEDSetup(
        pos=pos,
        lmax=np.full(5, 4, int),
        t=[t_sn] + [t_au] * 4,
        k=kb / bohr + 1j / 14.0,
        li=2,
        rad=rad_ex,
        dirs=dirs,
        pols=pols,
        rad_convention="exact",
    )
    s_ph = PEDSetup(
        pos=pos,
        lmax=np.full(5, 4, int),
        t=[t_sn] + [t_au] * 4,
        k=kb / bohr + 1j / 14.0,
        li=2,
        rad=rad_ph,
        dirs=dirs,
        pols=pols,
        rad_convention="phagen",
    )
    I_ex = UnifiedPED(s_ex, solver="lu", damping="complex").forward()
    I_ph = UnifiedPED(s_ph, solver="lu", damping="complex").forward()
    assert np.max(np.abs(I_ex - I_ph)) / np.max(I_ex) < 1e-12


# ---------------------------------------------------------------------------
# 3. All shells (s, p, d, f) + complex rad (no float truncation)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("li", [0, 1, 2, 3])
def test_all_shells_and_complex_rad_parity(li):
    """PED, JaxPED, PEDModel, and amplitudes_to_intensity agree to < 1e-12 for s/p/d/f, real/complex rad, both convs."""
    lmax_val = max(4, li + 1)
    for rad_conv in ("phagen", "exact"):
        for rad_pair in ((0.025, 0.041), (0.025 + 0.014j, 0.041 - 0.029j)):
            rad = (0.0, rad_pair[1]) if li == 0 else rad_pair
            setup, _ = _make_cluster(li=li, lmax_val=lmax_val, d_emit_3=0.18, rad=rad, rad_conv=rad_conv)
            ref = PED(setup, damping="complex")
            I_np, Id_np = ref.forward()
            with jax.default_device(get_cpu_device()):
                jp = JaxPED(setup, mode="adjoint", damping="complex")
                I_jx, Id_jx = jp.forward()
                # Check PEDModel/RtrPED directly on complex rad (1s & 4d) to cover both paths without excess compiles
                if rad_pair == (0.025 + 0.014j, 0.041 - 0.029j) and rad_conv == "exact":
                    I_gm = UnifiedPED(setup, solver="gmres", damping="complex", tol=1e-12).forward()
                    assert np.max(np.abs(I_gm - I_np)) / np.max(np.abs(I_np)) < 1e-11
                _, _, X, *_rest = ref._cache
                depth = setup.z_top - setup.pos[:, 2]
                I_hlp, Id_hlp = amplitudes_to_intensity(
                    X,
                    setup.pos,
                    0,
                    np.asarray(setup.t[0]),
                    setup.k,
                    lmax_val,
                    li,
                    setup.dirs,
                    setup.pols,
                    {li - 1: rad[0], li + 1: rad[1]} if li > 0 else {1: rad[1]},
                    depth,
                    setup.gamma,
                    rad_convention=rad_conv,
                )
            assert np.all(np.isfinite(I_np)) and np.all(I_np > 0.0)
            scale = np.max(np.abs(I_np))
            assert np.max(np.abs(I_jx - I_np)) / scale < 1e-12
            assert np.max(np.abs(Id_jx - Id_np)) / scale < 1e-12
            assert np.max(np.abs(I_hlp - I_np)) / scale < 1e-12
            assert np.max(np.abs(Id_hlp - Id_np)) / scale < 1e-12


# ---------------------------------------------------------------------------
# 4. phagen_rad_from_exact guard & optical theorem
# ---------------------------------------------------------------------------


def test_phagen_rad_from_exact_raises_at_node():
    with pytest.raises(ValueError, match="Ramsauer"):
        phagen_rad_from_exact(-0.02, 0.0)
    with pytest.raises(ValueError, match="Ramsauer"):
        phagen_rad_from_exact(-0.02, np.pi)
    with pytest.raises(ValueError, match="Ramsauer"):
        phagen_rad_from_exact(-0.02, 1e-14, min_sin=1e-12)
    # Complex value preserved
    out = phagen_rad_from_exact(0.1 + 0.2j, 0.5)
    assert isinstance(out, complex)
    assert abs(out - (0.1 + 0.2j) / np.sin(0.5)) < 1e-15


def test_optical_theorem_real_phase_shifts():
    deltas = np.linspace(-1.4, 1.4, 29)
    t = tl_from_delta(deltas)
    assert np.max(np.abs(np.abs(t) ** 2 - np.imag(t))) < 1e-15
