"""Smoke tests and gradient checks for JAXspec (JaxPED dense LU + RtrPED RTR/GMRES)."""

import os
import unittest
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import jax
import jax.numpy as jnp
import numpy as np

from jaxspec import (
    JaxPED,
    PEDModel,
    PEDSetup,
    RtrPED,
    chi,
    load_case,
    r_factor,
)
from jaxspec.observables.geometry import theta_scan_eps_sets

jax.config.update("jax_enable_x64", True)

MSSPEC_CASES = Path(os.environ.get("JAXSPEC_MSSPEC_CASES", str(Path(__file__).resolve().parents[1] / "cases")))
CASE_NAME = "cu001_s"


def _make_small_cluster(lmax=3):
    """Small 5-atom Cu-like cluster with uniform lmax for fast dual-backend checks."""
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
    tl += 0.002 * (rng.normal(size=tl.shape) + 1j * rng.normal(size=tl.shape)) * (
        0.5 ** np.arange(lmax + 1)[None, :]
    )
    k = 2.5 + 0.12j
    theta_deg = np.array([-30.0, -10.0, 0.0, 15.0, 35.0])
    kdir, eps_sets = theta_scan_eps_sets(theta_deg, phi_deg=12.0, th_light_deg=-55.0)
    li = 1
    rad_tuple = (0.7, 1.3)
    rad_dict = {li - 1: rad_tuple[0], li + 1: rad_tuple[1]}
    z_surf = float(np.max(pos[:, 2])) + 0.5
    return pos, tl, k, kdir, eps_sets, li, rad_tuple, rad_dict, z_surf


def _central_fd_richardson(fn, x, idx, h):
    """Richardson-extrapolated central finite difference along a single coordinate."""
    vals = []
    for hh in (h, h / 2.0):
        xp = np.array(x, dtype=np.float64)
        xm = np.array(x, dtype=np.float64)
        xp[idx] += hh
        xm[idx] -= hh
        vals.append((float(fn(jnp.asarray(xp))) - float(fn(jnp.asarray(xm)))) / (2.0 * hh))
    return (4.0 * vals[1] - vals[0]) / 3.0


class TestJAXspec(unittest.TestCase):
    def test_01_jaxped_forward_vs_msspec(self):
        case_dir = MSSPEC_CASES / CASE_NAME
        if not case_dir.exists():
            self.skipTest(f"MsSpec case not found: {case_dir}")
        s, _ = load_case(case_dir, exact=True)
        sc = np.load(case_dir / "scan.npz")
        I_ref = np.asarray(sc["cross_section"], dtype=np.float64)
        Id_ref = np.asarray(sc["direct_signal"], dtype=np.float64)

        jm = JaxPED(s, mode="adjoint", damping="msspec")
        I_got, Id_got = jm.forward()

        r1 = I_ref / I_got
        r2 = Id_ref / Id_got
        cross_maxdev = float(np.max(np.abs(r1 / r1.mean() - 1.0)))
        direct_maxdev = float(np.max(np.abs(r2 / r2.mean() - 1.0)))
        scale_ratio = float(r1.mean() / r2.mean())
        chi_ref = I_ref / Id_ref - 1.0
        chi_got = I_got / Id_got - 1.0
        max_abs_chi = float(np.max(np.abs(chi_got - chi_ref)))

        print(
            f"[test_01_jaxped_forward_vs_msspec] case={CASE_NAME} n={jm.n} "
            f"cross_maxdev={cross_maxdev:.3e} direct_maxdev={direct_maxdev:.3e} "
            f"scale_ratio={scale_ratio:.6f} max_abs_chi={max_abs_chi:.3e}"
        )
        self.assertLess(cross_maxdev, 1e-4)
        self.assertLess(direct_maxdev, 1e-4)
        self.assertLess(max_abs_chi, 1e-4)

    def test_02_jaxped_adjoint_vs_ad_and_fd(self):
        case_dir = MSSPEC_CASES / CASE_NAME
        if not case_dir.exists():
            self.skipTest(f"MsSpec case not found: {case_dir}")
        s, _ = load_case(case_dir, exact=False)
        N = len(s.pos)
        s.U = np.full(N, 0.012)
        s.U[0] = 0.0

        jm_adj = JaxPED(s, mode="adjoint", damping="msspec")
        jm_ad = JaxPED(s, mode="ad", damping="msspec")
        p = jm_adj.params()
        rng = np.random.default_rng(11)
        pt = dict(
            p,
            pos=p["pos"] + jnp.asarray(np.vstack([np.zeros(3), 0.05 * rng.normal(size=(N - 1, 3))])),
        )
        It, Idt = jm_adj.forward(pt)
        chi_e = jnp.asarray(It / Idt - 1.0)

        def loss(I, Id, _p):
            return r_factor(chi(I, Id), chi_e)

        names = ("pos", "q", "kappa", "t_re")
        L_adj, g_adj = jm_adj.value_and_grad(loss, argnames=names)(p)
        L_ad, g_ad = jm_ad.value_and_grad(loss, argnames=names)(p)
        jax.block_until_ready((g_adj, g_ad))

        self.assertLess(abs(float(L_adj - L_ad)), 1e-13)
        ad_errs = {}
        for k in names:
            ga = np.asarray(g_adj[k])
            gb = np.asarray(g_ad[k])
            rel = np.max(np.abs(ga - gb)) / np.max(np.abs(gb))
            ad_errs[k] = rel
            self.assertLess(rel, 1e-12, f"adjoint vs ad mismatch for {k}: {rel:.3e}")

        fd_checks = {
            "pos": ([(0, 2), (1, 0), (2, 1), (4, 2)], 1e-4),
            "q": ([()], 1e-5),
            "kappa": ([()], 1e-5),
            "t_re": ([(0, 0), (0, 2), (4, 1)], 1e-6),
        }
        fd_errs = {}
        for k, (idxs, h) in fd_checks.items():
            f_single = jax.jit(lambda x, _k=k: loss(*jm_adj.intensities(dict(p, **{_k: x})), p))
            ga = np.asarray(g_adj[k])
            fds = np.array([_central_fd_richardson(f_single, p[k], idx, h) for idx in idxs])
            ads = np.array([ga[idx] for idx in idxs])
            rel = np.max(np.abs(fds - ads)) / np.max(np.abs(ga))
            fd_errs[k] = rel
            self.assertLess(rel, 1e-8, f"adjoint vs FD mismatch for {k}: {rel:.3e}")

        print(
            "[test_02_jaxped_adjoint_vs_ad_and_fd] "
            f"R={float(L_adj):.6f} "
            + " ".join(f"adj_vs_ad[{k}]={ad_errs[k]:.2e}" for k in names)
            + " "
            + " ".join(f"adj_vs_fd[{k}]={fd_errs[k]:.2e}" for k in names)
        )

    def test_03_rtrped_forward_and_gradcheck(self):
        self.assertIs(RtrPED, PEDModel)
        pos, tl, k, kdir, eps_sets, li, _rad_t, rad_d, z_surf = _make_small_cluster(lmax=3)
        model = RtrPED(
            n_atoms=len(pos),
            iem=0,
            lmax=3,
            kdir=kdir,
            eps_sets=eps_sets,
            li=li,
            radial=rad_d,
            damping="msspec",
            tol=1e-12,
            restart=60,
            maxiter=20,
            z_surf=z_surf,
        )
        pos_j = jnp.asarray(pos)
        tl_j = jnp.asarray(tl)
        k_j = jnp.asarray(k)

        I = np.asarray(model.intensity(pos_j, tl_j, k_j))
        self.assertTrue(np.all(np.isfinite(I)))
        self.assertTrue(np.all(I > 0.0))

        I_tgt = jnp.asarray(I * (1.0 + 0.05 * np.linspace(-1.0, 1.0, len(I))))

        @jax.jit
        def loss_fn(p):
            pred = model.intensity(p, tl_j, k_j)
            return jnp.sum((pred - I_tgt) ** 2)

        L, g_pos = jax.value_and_grad(loss_fn)(pos_j)
        g_pos_np = np.asarray(g_pos)
        idxs = [(0, 2), (1, 0), (1, 2), (2, 1), (3, 0), (4, 2)]
        fds = np.array([_central_fd_richardson(loss_fn, pos_j, idx, 1e-4) for idx in idxs])
        ads = np.array([g_pos_np[idx] for idx in idxs])
        rel = np.max(np.abs(fds - ads)) / np.max(np.abs(g_pos_np))
        print(
            f"[test_03_rtrped_forward_and_gradcheck] "
            f"I_range=[{I.min():.4e}, {I.max():.4e}] L={float(L):.4e} pos_ad_vs_fd={rel:.2e}"
        )
        self.assertLess(rel, 1e-8)

    def test_04_cross_check_rtrped_vs_jaxped(self):
        lmax = 3
        pos, tl, k, kdir, eps_sets, li, rad_t, rad_d, z_surf = _make_small_cluster(lmax=lmax)

        rtr = RtrPED(
            n_atoms=len(pos),
            iem=0,
            lmax=lmax,
            kdir=kdir,
            eps_sets=eps_sets,
            li=li,
            radial=rad_d,
            damping="msspec",
            tol=1e-13,
            restart=80,
            maxiter=20,
            z_surf=z_surf,
        )
        I_rtr = np.asarray(rtr.intensity(jnp.asarray(pos), jnp.asarray(tl), jnp.asarray(k)))

        s = PEDSetup(
            pos=pos,
            lmax=np.full(len(pos), lmax, dtype=int),
            t=[tl[j] for j in range(len(pos))],
            k=k,
            li=li,
            rad=rad_t,
            dirs=kdir,
            pols=eps_sets,
            gamma=float(np.imag(k)),
            z_top=z_surf,
            U=None,
            initl=2,
        )
        jm = JaxPED(s, mode="adjoint", damping="msspec")
        I_jax, _ = jm.forward()

        rel = np.max(np.abs(I_jax - I_rtr)) / np.max(np.abs(I_jax))
        ratio_spread = np.max(np.abs(I_jax / I_rtr - 1.0))
        print(
            f"[test_04_cross_check_rtrped_vs_jaxped] "
            f"rel_err={rel:.3e} ratio_spread={ratio_spread:.3e}"
        )
        self.assertLess(rel, 1e-12)

    def test_05_physics_imports(self):
        from jaxspec.physics import angular, atoms, phases, potential, propagator, thermal, xc

        for mod in (angular, atoms, phases, potential, propagator, thermal, xc):
            self.assertTrue(hasattr(mod, "__file__"))
        print("[test_05_physics_imports] OK: 7 physics modules imported cleanly")


if __name__ == "__main__":
    unittest.main(verbosity=2)
