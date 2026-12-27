"""4-solver parity stress tests, full AD-vs-FD checks, GMRES honesty, and invalid-input guards."""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxspec import JaxPED, PEDModel, PEDSetup, UnifiedPED
from jaxspec.algorithms.registry import get_cpu_device
from jaxspec.observables.geometry import theta_scan_eps_sets
from jaxspec.physics.phases import tl_from_delta

jax.config.update("jax_enable_x64", True)


def _has_cuda() -> bool:
    try:
        return len(jax.devices("gpu")) > 0
    except RuntimeError:
        return False


def _stress_setup(
    rad_conv: str = "exact",
    li: int = 2,
    d3: float = 0.02,
    use_dw: bool = True,
    complex_rad: bool = True,
    lmax_val: int = 4,
    lmax_arr=None,
    pos=None,
):
    if pos is None:
        pos = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.65, -0.55, 1.85],
                [-1.50, 1.25, 1.95],
                [0.40, 1.75, -1.55],
            ],
            dtype=float,
        )
    deltas = np.array([0.42, -0.98, 0.65, d3, 0.29, 0.14])[: lmax_val + 1]
    t0 = tl_from_delta(deltas)
    t1 = tl_from_delta(np.array([-0.28, 0.72, 1.05, -0.51, 0.33, 0.12])[: lmax_val + 1])
    dirs, pols = theta_scan_eps_sets([10.0, 34.0, 58.0], phi_deg=22.0, th_light_deg=-55.0)
    if li == 0:
        rad = (0.0, 0.8 + 0.3j) if complex_rad else (0.0, 0.8)
    else:
        rad = (0.25 - 0.12j, 0.9 + 0.35j) if complex_rad else (0.25, 0.9)
    if lmax_arr is None:
        lmax_arr = np.full(len(pos), lmax_val, dtype=int)
    U = np.array([0.014, 0.010, 0.012, 0.011])[: len(pos)] if use_dw else None
    surface = np.array([True, False, False, False])[: len(pos)] if use_dw else None
    return PEDSetup(
        pos=pos,
        lmax=np.asarray(lmax_arr, dtype=int),
        t=[t0] + [t1] * (len(pos) - 1),
        k=7.1 + 0.09j,
        li=li,
        rad=rad,
        dirs=dirs,
        pols=pols,
        gamma=0.06,
        z_top=2.25,
        U=U,
        surface=surface,
        rsj=1.25,
        rad_convention=rad_conv,
    )


@pytest.mark.parametrize("rad_conv", ["phagen", "exact"])
@pytest.mark.parametrize(
    "solver",
    [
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
def test_4solver_parity_forward_and_grad_stress(rad_conv, solver):
    """All 4 solvers agree on forward and pos gradient with li=2, complex rad, DW, surface, and d3=0.02."""
    setup = _stress_setup(rad_conv=rad_conv, li=2, d3=0.02, use_dw=True, complex_rad=True)
    loss = lambda I, _p: jnp.sum(I**2)

    m_lu = UnifiedPED(setup, solver="lu", damping="complex")
    I_lu = m_lu.forward()
    _, g_lu = m_lu.value_and_grad(loss, argnames=("pos",))(m_lu.params())
    g_lu_np = np.asarray(g_lu["pos"])

    m_s = UnifiedPED(setup, solver=solver, damping="complex", tol=1e-12)
    I_s = m_s.forward()
    _, g_s = m_s.value_and_grad(loss, argnames=("pos",))(m_s.params())
    g_s_np = np.asarray(g_s["pos"])

    f_tol = 1e-5 if solver == "gpu_lu" else 1e-10
    g_tol = 1e-5 if solver == "gpu_lu" else 1e-9
    rel_I = np.max(np.abs(I_s - I_lu)) / np.max(np.abs(I_lu))
    rel_g = np.max(np.abs(g_s_np - g_lu_np)) / max(1e-30, np.max(np.abs(g_lu_np)))
    assert rel_I < f_tol, f"solver={solver}, rad_conv={rad_conv}: rel_I={rel_I:.3e}"
    assert rel_g < g_tol, f"solver={solver}, rad_conv={rad_conv}: rel_g={rel_g:.3e}"


@pytest.mark.parametrize("li", [0, 1, 2])
def test_ad_vs_central_fd_all_params_exact_conv(li):
    """Exact AD matches central FD to < 1e-8 for pos, q, kappa, and U at d3=0.0 and d3=0.28."""
    setup = _stress_setup(rad_conv="exact", li=li, d3=0.0, use_dw=True, complex_rad=True, lmax_val=4)
    with jax.default_device(get_cpu_device()):
        m = JaxPED(setup, mode="adjoint", damping="complex")
        base_p = m.params()
        loss = lambda I, Id, _p: jnp.sum((I - 0.5 * Id) ** 2)
        vg = m.value_and_grad(loss, argnames=("pos", "q", "kappa", "U"))

        def eval_loss(pd):
            Ia, Ida = m.intensities(pd)
            return float(loss(Ia, Ida, pd))

        h = 1e-6
        for d3 in (0.0, 0.28):
            deltas = np.array([0.42, -0.98, 0.65, d3, 0.29])
            t0 = tl_from_delta(deltas)
            p = dict(
                base_p,
                t_re=base_p["t_re"].at[0].set(jnp.asarray(t0.real)),
                t_im=base_p["t_im"].at[0].set(jnp.asarray(t0.imag)),
            )
            _, g = vg(p)
            for key in ("q", "kappa"):
                v = float(p[key])
                fd = (
                    eval_loss(dict(p, **{key: jnp.asarray(v + h)}))
                    - eval_loss(dict(p, **{key: jnp.asarray(v - h)}))
                ) / (2 * h)
                ad = float(g[key])
                rel = abs(ad - fd) / max(1.0, abs(fd))
                assert rel < 1e-8, f"li={li} d3={d3} param={key}: ad={ad:.6e} fd={fd:.6e} rel={rel:.3e}"
            for key in ("pos", "U"):
                arr = np.asarray(p[key], dtype=float)
                ad_arr = np.asarray(g[key], dtype=float)
                assert np.all(np.isfinite(ad_arr))
                for idx in np.ndindex(arr.shape):
                    ap, am = arr.copy(), arr.copy()
                    ap[idx] += h
                    am[idx] -= h
                    fd = (
                        eval_loss(dict(p, **{key: jnp.asarray(ap)}))
                        - eval_loss(dict(p, **{key: jnp.asarray(am)}))
                    ) / (2 * h)
                    ad = float(ad_arr[idx])
                    rel = abs(ad - fd) / max(1.0, abs(fd))
                    assert rel < 1e-8, (
                        f"li={li} d3={d3} param={key}[{idx}]: ad={ad:.6e} fd={fd:.6e} rel={rel:.3e}"
                    )


def test_gmres_convergence_and_residual_honesty():
    """forward_with_info() reports true residual < tol when converged and flags non-convergence honestly."""
    setup = _stress_setup(rad_conv="exact", li=2, d3=0.02, use_dw=True, complex_rad=False)
    m_ok = UnifiedPED(setup, solver="gmres", damping="complex", tol=1e-10, restart=40, maxiter=10)
    I_ok, info_ok = m_ok.forward_with_info()
    assert info_ok["converged"] is True
    assert info_ok["max_rel_res"] < 1e-9
    assert info_ok["iters"] >= 1
    assert np.all(np.isfinite(I_ok))

    m_bad = UnifiedPED(setup, solver="gmres", damping="complex", tol=1e-12, restart=1, maxiter=1)
    _, info_bad = m_bad.forward_with_info()
    assert info_bad["converged"] is False
    assert info_bad["max_rel_res"] > 1e-4


def test_invalid_input_guards():
    """Invalid solver, damping, rad_convention, lmax, overlapping atoms, and non-uniform lmax raise clearly."""
    s = _stress_setup()
    with pytest.raises(ValueError, match="Unknown solver"):
        UnifiedPED(s, solver="magic_solver")
    with pytest.raises(ValueError, match="damping"):
        UnifiedPED(s, solver="lu", damping="bogus")
    with pytest.raises(ValueError, match="rad_convention"):
        _stress_setup(rad_conv="bogus")
    with pytest.raises(ValueError, match="smaller than required"):
        _stress_setup(li=2, lmax_val=2)
    # Overlapping atoms
    pos_dup = s.pos.copy()
    pos_dup[2] = pos_dup[1] + np.array([1e-11, 0.0, 0.0])
    with pytest.raises(ValueError, match="Overlapping atoms"):
        _stress_setup(pos=pos_dup)
    # Non-uniform lmax on gmres
    s_nonuni = _stress_setup(lmax_val=4, lmax_arr=[4, 3, 4, 3])
    with pytest.raises(ValueError, match="uniform lmax"):
        UnifiedPED(s_nonuni, solver="gmres")
    # PEDModel invalid rad_convention & lmax
    with pytest.raises(ValueError, match="rad_convention"):
        PEDModel(2, 0, 3, s.dirs, s.pols, 1, {0: 1.0, 2: 1.0}, rad_convention="bad")
    with pytest.raises(ValueError, match="smaller than required"):
        PEDModel(2, 0, 1, s.dirs, s.pols, 1, {0: 1.0, 2: 1.0})


def test_chunked_rtr_forward_and_ad_parity():
    """Chunked RTROperator (with padded tail) matches unchunked forward & reverse-mode AD exactly."""
    import jax.numpy as jnp

    from jaxspec.algorithms.rtr_op import RTROperator, pair_list

    setup = _stress_setup(rad_conv="exact", li=1, d3=0.05, use_dw=True, complex_rad=False)
    n_at = len(setup.pos)
    lmax = int(setup.lmax[0])
    pairs = pair_list(n_at)  # 4*3 = 12 pairs -> chunk_size=5 forces tail pad of 3!
    k = complex(setup.k)
    tl = jnp.asarray(np.stack(setup.t))
    pos = jnp.asarray(setup.pos)
    rng = np.random.default_rng(7)
    x = jnp.asarray(
        rng.standard_normal((n_at, lmax + 1, 2 * lmax + 1))
        + 1j * rng.standard_normal((n_at, lmax + 1, 2 * lmax + 1))
    )

    op_full = RTROperator(lmax, "complex", chunk_size=None)
    op_chk = RTROperator(lmax, "complex", chunk_size=5)
    y_full = op_full.apply_A(x, tl, op_full.geometry(pos, k, pairs), pairs, n_at)
    y_chk = op_chk.apply_A(x, tl, op_chk.geometry(pos, k, pairs), pairs, n_at)
    assert float(jnp.max(jnp.abs(y_chk - y_full))) < 1e-13

    m_full = UnifiedPED(setup, solver="gmres", damping="complex", tol=1e-11, chunk_size=0)
    m_chk = UnifiedPED(setup, solver="gmres", damping="complex", tol=1e-11, chunk_size=5)
    assert m_chk.backend.op.chunk_size == 5
    I_full = m_full.forward()
    I_chk = m_chk.forward()
    assert float(np.max(np.abs(I_chk - I_full))) < 1e-13

    def loss(I, _p):
        return jnp.sum((I - 0.5) ** 2)

    p = m_full.params()
    _, g_full = m_full.value_and_grad(loss, argnames=("pos",))(p)
    _, g_chk = m_chk.value_and_grad(loss, argnames=("pos",))(p)
    gf = np.asarray(g_full["pos"])
    gc = np.asarray(g_chk["pos"])
    rel = np.linalg.norm(gc - gf) / max(np.linalg.norm(gf), 1e-30)
    assert rel < 1e-10
