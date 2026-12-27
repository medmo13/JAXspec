"""Tests for all 4 JAXspec solvers (lu, gpu_lu, gmres, gmres_gpu), PhDModel, and LayerFit.

GPU tests are marked with ``pytest.mark.skipif`` so CPU-only ``pytest`` passes cleanly.
"""

import os
import unittest
from pathlib import Path
from unittest.mock import patch

import pytest

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jnp
import numpy as np

from jaxspec import (
    SOLVERS,
    LayerFit,
    PEDModel,
    PEDSetup,
    PhDModel,
    UnifiedPED,
    levenberg_marquardt,
    load_case,
    make_solver,
    require_gpu_device,
)
from jaxspec.algorithms import lu_gpu
from jaxspec.observables.geometry import theta_scan_eps_sets

jax.config.update("jax_enable_x64", True)

MSSPEC_CASES = Path(
    os.environ.get("JAXSPEC_MSSPEC_CASES", str(Path(__file__).resolve().parents[1] / "cases"))
)


def _has_gpu() -> bool:
    try:
        return len(jax.devices("gpu")) > 0
    except RuntimeError:
        return False


HAS_GPU = _has_gpu()
HAS_GPU_LU = HAS_GPU and lu_gpu.lib_path().exists()


def _make_uniform_cluster(lmax=3, li=1, with_dw=False):
    pos = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.8075, 1.8075, 1.8075],
            [-1.8075, 1.8075, 1.8075],
            [1.8075, -1.8075, 1.8075],
            [-1.8075, -1.8075, 1.8075],
        ],
        dtype=np.float64,
    )
    rng = np.random.default_rng(7)
    tl_row = (0.04 + 0.06j) * (0.45 ** np.arange(lmax + 1))
    tl = np.tile(tl_row, (len(pos), 1))
    tl += (
        0.002
        * (rng.normal(size=tl.shape) + 1j * rng.normal(size=tl.shape))
        * (0.5 ** np.arange(lmax + 1)[None, :])
    )
    k = 2.5 + 0.12j
    theta_deg = np.array([-30.0, -10.0, 0.0, 15.0, 35.0])
    kdir, eps_sets = theta_scan_eps_sets(theta_deg, phi_deg=12.0, th_light_deg=-55.0)
    rad = (0.7, 1.3)
    z_top = float(np.max(pos[:, 2])) + 0.5
    U = np.array([0.0, 0.015, 0.015, 0.012, 0.012]) if with_dw else None
    surface = np.array([False, True, True, False, False]) if with_dw else None
    setup = PEDSetup(
        pos=pos,
        lmax=np.full(len(pos), lmax, dtype=int),
        t=[tl[j] for j in range(len(pos))],
        k=k,
        li=li,
        rad=rad,
        dirs=kdir,
        pols=eps_sets,
        gamma=float(np.imag(k)),
        z_top=z_top,
        U=U,
        surface=surface,
        rsj=1.2,
        initl=2,
    )
    return setup, tl, k, kdir, eps_sets, z_top


def _central_fd_richardson(fn, x, idx, h):
    vals = []
    for hh in (h, h / 2.0):
        xp = np.array(x, dtype=np.float64)
        xm = np.array(x, dtype=np.float64)
        xp[idx] += hh
        xm[idx] -= hh
        vals.append((float(fn(jnp.asarray(xp))) - float(fn(jnp.asarray(xm)))) / (2.0 * hh))
    return (4.0 * vals[1] - vals[0]) / 3.0


class TestAllSolvers(unittest.TestCase):
    def test_01_missing_gpu_raises_no_silent_fallback(self):
        with patch("jaxspec.algorithms.registry.jax.devices", return_value=[]):
            with self.assertRaises(RuntimeError):
                require_gpu_device()

    @pytest.mark.skipif(not HAS_GPU, reason="CUDA JAX device not available")
    def test_01b_gpu_device_detected(self):
        gpu = require_gpu_device()
        self.assertEqual(gpu.platform, "gpu")
        print(f"[test_01b_gpu_device] detected {gpu} ({gpu.device_kind})")

    def test_02_all_available_solvers_forward_and_grad_parity(self):
        setup, _tl, _k, _kdir, _eps, _z_top = _make_uniform_cluster(lmax=3, li=1)
        self.assertEqual(SOLVERS, ("lu", "gpu_lu", "gmres", "gmres_gpu"))

        ref_solver = make_solver(setup, solver="lu")
        p_ref = ref_solver.params()
        I_ref = ref_solver.forward(p_ref)
        I_tgt = jnp.asarray(I_ref * (1.0 + 0.05 * np.linspace(-1.0, 1.0, len(I_ref))))

        def loss_fn(I, _p):
            return jnp.sum((I - jnp.asarray(I_tgt)) ** 2)

        L_ref, g_ref = ref_solver.value_and_grad(loss_fn, argnames=("pos",))(p_ref)
        g_ref_pos = np.asarray(g_ref["pos"])
        idxs = [(0, 2), (1, 0), (1, 2), (2, 1), (4, 2)]

        active = ["lu", "gmres"]
        if HAS_GPU_LU:
            active.append("gpu_lu")
        if HAS_GPU:
            active.append("gmres_gpu")

        for name in active:
            m = UnifiedPED(setup, solver=name, tol=1e-12, restart=80, maxiter=20)
            expected_platform = "gpu" if name == "gmres_gpu" else "cpu"
            self.assertEqual(m.device.platform, expected_platform)

            p = m.params()
            I = m.forward(p)
            self.assertTrue(np.all(np.isfinite(I)))
            self.assertTrue(np.all(I > 0.0))

            rel_I = float(np.max(np.abs(I - I_ref)) / np.max(np.abs(I_ref)))
            L, g = m.value_and_grad(loss_fn, argnames=("pos",))(p)
            g_pos = np.asarray(g["pos"])
            rel_g_vs_lu = float(np.max(np.abs(g_pos - g_ref_pos)) / np.max(np.abs(g_ref_pos)))

            def f_pos(pos_arr, _m=m, _p=p):
                pd = dict(_p, pos=pos_arr)
                return float(loss_fn(_m.forward(pd), pd))

            fds = np.array([_central_fd_richardson(f_pos, p["pos"], idx, 1e-4) for idx in idxs])
            ads = np.array([g_pos[idx] for idx in idxs])
            rel_fd = float(np.max(np.abs(fds - ads)) / np.max(np.abs(g_pos)))

            print(
                f"[test_02_{name}] dev={m.device.platform} rel_I={rel_I:.3e} "
                f"rel_g_vs_lu={rel_g_vs_lu:.3e} pos_ad_vs_fd={rel_fd:.3e} L={float(L):.4e}"
            )
            self.assertLess(rel_I, 1e-12)
            self.assertLess(rel_g_vs_lu, 1e-11)
            self.assertLess(rel_fd, 1e-8)

    def test_02b_debye_waller_parity_lu_and_gmres(self):
        setup, _tl, _k, _kdir, _eps, _z_top = _make_uniform_cluster(lmax=3, li=1, with_dw=True)
        # Exercise complex radial dipole integrals (regression guard against float truncation)
        setup.rad = (0.7 - 0.15j, 1.3 + 0.25j)
        m_lu = make_solver(setup, solver="lu")
        m_gm = make_solver(setup, solver="gmres", tol=1e-13, restart=80, maxiter=20)
        I_lu = m_lu.forward()
        I_gm, info = m_gm.forward_with_info()
        rel_I = float(np.max(np.abs(I_gm - I_lu)) / np.max(np.abs(I_lu)))
        print(f"[test_02b_dw_parity] rel_I={rel_I:.3e} iters={info['iters']} res={info['max_rel_res']:.2e}")
        self.assertLess(rel_I, 1e-12)
        self.assertTrue(info["converged"])

        # Verify warm-start x0 reduces iterations
        p = m_gm.params()
        X_exact = m_gm.backend.solve_X(p["pos"], p["t_re"] + 1j * p["t_im"], p["q"] + 1j * p["kappa"])
        _, info_ws = m_gm.forward_with_info(p, x0=X_exact)
        self.assertLessEqual(info_ws["iters"], info["iters"])
        self.assertEqual(info_ws["iters"], 0)

    def test_02c_complex_damping_ladder_grad_and_4solvers(self):
        from jaxspec.physics.propagator import fields

        # 1. Verify NumPy holomorphic Cartesian ladder gradient (incl. polar axis bond!)
        R = np.array([[0.0, 0.0, 2.5], [1.2, -0.7, 1.9], [-2.1, 0.4, -0.8]], dtype=float)
        q, kappa = 2.5, 0.12
        Phi, dPhi, (dq, dkap) = fields(4, R, q, kappa, grad=True, dk=True, damping="complex")
        h = 1e-6
        for ax in range(3):
            Rp, Rm = R.copy(), R.copy()
            Rp[:, ax] += h
            Rm[:, ax] -= h
            fd = (fields(4, Rp, q, kappa, damping="complex") - fields(4, Rm, q, kappa, damping="complex")) / (
                2 * h
            )
            rel = np.max(np.abs(dPhi[ax] - fd)) / np.max(np.abs(fd))
            self.assertLess(rel, 1e-9, f"ladder dPhi/dR[{ax}] rel err={rel:.3e}")
        fd_q = (
            fields(4, R, q + h, kappa, damping="complex") - fields(4, R, q - h, kappa, damping="complex")
        ) / (2 * h)
        fd_k = (
            fields(4, R, q, kappa + h, damping="complex") - fields(4, R, q, kappa - h, damping="complex")
        ) / (2 * h)
        self.assertLess(np.max(np.abs(dq - fd_q)) / np.max(np.abs(fd_q)), 1e-9)
        self.assertLess(np.max(np.abs(dkap - fd_k)) / np.max(np.abs(fd_k)), 1e-9)

        # 2. Verify all available solvers default to damping='complex' and match < 1e-12
        setup, _tl, _k, _kdir, _eps, _z_top = _make_uniform_cluster(lmax=3, li=1)
        m_lu = UnifiedPED(setup, solver="lu")
        self.assertEqual(m_lu.damping, "complex")
        p_lu = m_lu.params()
        I_lu = m_lu.forward(p_lu)
        I_tgt = jnp.asarray(I_lu * (1.0 + 0.05 * np.linspace(-1.0, 1.0, len(I_lu))))

        def loss_fn(I, _p):
            return jnp.sum((I - jnp.asarray(I_tgt)) ** 2)

        names = ("pos", "q", "kappa", "t_re")
        _, g_lu = m_lu.value_and_grad(loss_fn, argnames=names)(p_lu)
        checks = {
            "pos": ([(0, 2), (1, 0), (4, 2)], 1e-4),
            "q": ([()], 1e-4),
            "kappa": ([()], 1e-4),
            "t_re": ([(0, 0), (4, 2)], 1e-5),
        }
        for kname, (idxs, step) in checks.items():
            g_arr = np.asarray(g_lu[kname])
            f_one = lambda x, _k=kname: float(
                loss_fn(m_lu.forward(dict(p_lu, **{_k: x})), dict(p_lu, **{_k: x}))
            )
            fds = np.array([_central_fd_richardson(f_one, p_lu[kname], idx, step) for idx in idxs])
            ads = np.array([g_arr[idx] for idx in idxs])
            rel_fd = float(np.max(np.abs(fds - ads)) / np.max(np.abs(g_arr)))
            self.assertLess(rel_fd, 1e-8, f"complex lu FD mismatch for {kname}: {rel_fd:.3e}")

        active = ["gmres"]
        if HAS_GPU_LU:
            active.append("gpu_lu")
        if HAS_GPU:
            active.append("gmres_gpu")
        for sname in active:
            m = UnifiedPED(setup, solver=sname, tol=1e-12, restart=80, maxiter=20)
            self.assertEqual(m.damping, "complex")
            p = m.params()
            I = m.forward(p)
            rel_I = float(np.max(np.abs(I - I_lu)) / np.max(np.abs(I_lu)))
            _, g = m.value_and_grad(loss_fn, argnames=("pos",))(p)
            rel_g = float(
                np.max(np.abs(np.asarray(g["pos"]) - np.asarray(g_lu["pos"])))
                / np.max(np.abs(np.asarray(g_lu["pos"])))
            )
            print(f"[test_02c_complex_{sname}] rel_I={rel_I:.3e} rel_g_pos={rel_g:.3e}")
            self.assertLess(rel_I, 1e-12)
            self.assertLess(rel_g, 1e-11)

    def test_03_cu001_s_lu_mixed(self):
        case_dir = MSSPEC_CASES / "cu001_s"
        if not case_dir.exists():
            self.skipTest(f"MsSpec case not found: {case_dir}")
        s, _ = load_case(case_dir, exact=True)
        m_dbl = make_solver(s, solver="lu", mixed=False)
        m_mix = make_solver(s, solver="lu", mixed=True, n_refine=1)
        I_dbl = m_dbl.forward()
        I_mix = m_mix.forward()
        rel_mix = float(np.max(np.abs(I_mix - I_dbl)) / np.max(np.abs(I_dbl)))
        print(f"[test_03_cu001_s_mixed] n={m_dbl.n} mixed_rel={rel_mix:.3e}")
        self.assertLess(rel_mix, 1e-10)

    @pytest.mark.skipif(not HAS_GPU_LU, reason="CUDA GPU or libdmsgpu.so not available")
    def test_03b_cu001_s_gpu_lu(self):
        case_dir = MSSPEC_CASES / "cu001_s"
        if not case_dir.exists():
            self.skipTest(f"MsSpec case not found: {case_dir}")
        s, _ = load_case(case_dir, exact=True)
        m_dbl = make_solver(s, solver="lu", mixed=False)
        m_gpu = make_solver(s, solver="gpu_lu", n_refine=1)
        I_dbl = m_dbl.forward()
        I_gpu = m_gpu.forward()
        rel_gpu = float(np.max(np.abs(I_gpu - I_dbl)) / np.max(np.abs(I_dbl)))
        print(f"[test_03b_cu001_s_gpu_lu] n={m_dbl.n} gpu_lu_rel={rel_gpu:.3e}")
        self.assertLess(rel_gpu, 1e-10)

    def test_04_phd_model_smoke(self):
        setup, tl, k, _kdir, _eps, z_top = _make_uniform_cluster(lmax=2, li=0)
        scans = [(0.0, 0.0), (20.0, 45.0)]
        phd = PhDModel(
            n_atoms=len(setup.pos),
            iem=0,
            lmax=2,
            scans=scans,
            beam_deg=-55.0,
            z_surf=z_top,
            clip_depth=True,
            tol=1e-10,
            restart=40,
            maxiter=15,
        )
        tl_E = jnp.stack([jnp.asarray(tl), jnp.asarray(tl * 0.95)], axis=0)
        k_E = jnp.asarray([k, k + 0.15])
        I = np.asarray(phd.intensity(jnp.asarray(setup.pos), tl_E, k_E))
        self.assertEqual(I.shape, (len(scans), len(k_E)))
        self.assertTrue(np.all(np.isfinite(I)))
        self.assertTrue(np.all(I > 0.0))
        print(f"[test_04_phd_model_smoke] shape={I.shape} min={I.min():.3e} max={I.max():.3e}")

    def test_05_layer_fit_lm_smoke(self):
        setup, tl, k, kdir, eps_sets, z_top = _make_uniform_cluster(lmax=2, li=0)
        m = PEDModel(
            n_atoms=len(setup.pos),
            iem=0,
            lmax=2,
            kdir=kdir,
            eps_sets=eps_sets,
            li=0,
            radial={1: 1.0},
            damping="msspec",
            tol=1e-10,
            restart=40,
            maxiter=15,
            z_surf=z_top,
        )
        top_mask = np.array([False, True, True, True, True])
        deep_mask = np.array([False, False, False, False, False])
        fit = LayerFit([m], setup.pos, tl, k, top_mask, deep_mask)
        p_true = np.array([0.05, 0.0, 0.0])
        y = np.asarray(fit.curves(jnp.asarray(p_true)))
        sig = np.full_like(y, 1e-3)
        p_opt, cov, chi2_red, hist = levenberg_marquardt(
            lambda p1: fit.curves(jnp.array([p1[0], 0.0, 0.0])),
            np.array([0.0]),
            y,
            sig,
            max_iter=6,
            log=lambda *_: None,
        )
        self.assertLess(abs(float(p_opt[0] - 0.05)), 1e-4)
        self.assertTrue(np.all(np.isfinite(cov)))
        print(
            f"[test_05_layer_fit_lm_smoke] dz_top={p_opt[0]:.6f} (true 0.050000) "
            f"iters={len(hist) - 1} chi2_red={chi2_red:.3e}"
        )

    @pytest.mark.skipif(not HAS_GPU_LU, reason="libdmsgpu.so / CUDA not available")
    def test_gpu_lu_forward_no_handle_leak(self):
        """Repeated forward-only gpu_lu calls free cuSOLVER handles immediately; VJP still matches lu."""
        from jaxspec.algorithms import lu_gpu

        setup, *_ = _make_uniform_cluster(lmax=3, li=1)
        m_gpu = UnifiedPED(setup, solver="gpu_lu", damping="complex", n_refine=2)
        m_cpu = UnifiedPED(setup, solver="lu", damping="complex")
        p = m_gpu.params()
        lu_gpu.free_all()
        before = int(lu_gpu.alive())
        for shift in (0.0, 0.02, -0.02, 0.05, -0.05):
            ps = dict(p, pos=p["pos"].at[1, 2].add(shift))
            I_g = m_gpu.forward(ps)
            self.assertTrue(np.all(np.isfinite(I_g)) and np.all(I_g > 0.0))
        after = int(lu_gpu.alive())
        self.assertEqual(after, before, f"gpu_lu leaked handles on forward(): before={before}, after={after}")

        # Ensure VJP still keeps handle alive through bwd and frees cleanly afterwards
        loss = lambda I, _p: jnp.sum(I**2)
        v_g, g_g = m_gpu.value_and_grad(loss, argnames=("pos",))(p)
        v_c, g_c = m_cpu.value_and_grad(loss, argnames=("pos",))(m_cpu.params())
        self.assertEqual(int(lu_gpu.alive()), before)
        rel_v = abs(float(v_g) - float(v_c)) / max(abs(float(v_c)), 1e-30)
        rel_g = float(
            np.max(np.abs(np.asarray(g_g["pos"]) - np.asarray(g_c["pos"])))
            / np.max(np.abs(np.asarray(g_c["pos"])))
        )
        self.assertLess(rel_v, 1e-11)
        self.assertLess(rel_g, 1e-9)
        print(
            f"[test_gpu_lu_forward_no_handle_leak] alive={before}->{after}, rel_v={rel_v:.2e}, rel_g={rel_g:.2e}"
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
