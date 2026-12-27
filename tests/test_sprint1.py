"""Core package unit tests: 6-module layout, check_env, from_ase, R_(li±1), geometry, UQ, I/O."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from ase.build import bulk

import jaxspec
from jaxspec import check_env, from_ase
from jaxspec.inverse import cramer_rao_bounds, minimize_lbfgs
from jaxspec.io import load_result_json, load_result_npz, save_result_json, save_result_npz
from jaxspec.observables import average_domains, average_emitters, c3v_ops, c4v_ops, c6v_ops
from jaxspec.physics.phases import radial_dipole_integral


class TestSprint1Freeze(unittest.TestCase):
    def test_01_six_module_imports(self):
        for pkg in ("physics", "algorithms", "observables", "inverse", "io", "viz"):
            self.assertTrue(hasattr(jaxspec, pkg), f"missing top-level namespace {pkg}")
        for sym in (
            "UnifiedPED",
            "JaxPED",
            "RtrPED",
            "PEDModel",
            "PhDModel",
            "LayerFit",
            "load_case",
            "from_ase",
            "make_solver",
            "SOLVERS",
            "check_env",
            "chi",
            "r_factor",
            "poisson_nll",
            "levenberg_marquardt",
        ):
            self.assertTrue(hasattr(jaxspec, sym), f"missing top-level export {sym}")

    def test_02_check_env(self):
        info = check_env(verbose=False)
        for key in (
            "python",
            "jax_version",
            "devices",
            "libdmsgpu_exists",
            "OPENBLAS_NUM_THREADS",
            "OMP_NUM_THREADS",
            "XLA_PYTHON_CLIENT_PREALLOCATE",
        ):
            self.assertIn(key, info)

    def test_03_from_ase(self):
        from ase.build import fcc100

        # Bulk sphere mode
        atoms = bulk("Cu", "fcc", a=3.6149, cubic=True).repeat((3, 3, 3))
        cl = from_ase(atoms, emitter=13, radius=3.0, shape="sphere")
        self.assertEqual(cl["pos"].shape[1], 3)
        self.assertTrue(np.allclose(cl["pos"][0], 0.0))
        self.assertGreater(len(cl["pos"]), 1)
        setup = from_ase(atoms, emitter=13, radius=3.0, shape="sphere", lmax=3, return_setup=True)
        self.assertEqual(len(setup.pos), len(cl["pos"]))
        self.assertEqual(setup.lmax.shape, (len(cl["pos"]),))

        # Default flat-top surface hemisphere mode
        slab = fcc100("Cu", size=(7, 7, 6), a=3.615, vacuum=8.0)
        z_vals = np.unique(np.round(slab.get_positions()[:, 2], 4))
        layer2 = np.where(np.isclose(slab.get_positions()[:, 2], z_vals[-2], atol=0.05))[0]
        mid_xy = slab.get_positions()[layer2, :2].mean(axis=0)
        i_em = int(layer2[np.argmin(np.linalg.norm(slab.get_positions()[layer2, :2] - mid_xy, axis=1))])
        hemi = from_ase(slab, emitter=i_em, radius=5.6)
        pos = hemi["pos"]
        z_top = hemi["z_top"]
        self.assertTrue(np.allclose(pos[0], 0.0))
        self.assertLessEqual(float(np.max(pos[:, 2])), z_top + 1e-9)
        top_mask = np.isclose(pos[:, 2], z_top, atol=0.05)
        bot_mask = np.isclose(pos[:, 2], float(np.min(pos[:, 2])), atol=0.05)
        # Flat top surface plane must be strictly wider and hold more atoms than bottom bowl cap
        self.assertGreater(int(top_mask.sum()), int(bot_mask.sum()))
        self.assertGreater(
            float(np.max(np.linalg.norm(pos[top_mask, :2], axis=1))),
            float(np.max(np.linalg.norm(pos[bot_mask, :2], axis=1))),
        )
        # All atoms lie inside the hemisphere centered on (0, 0, z_top)
        rad_from_surf = np.linalg.norm(pos - np.array([0.0, 0.0, z_top]), axis=1)
        self.assertLessEqual(float(np.max(rad_from_surf)), 5.6 + 1e-8)

        # Explicit z_surf override excludes higher atoms (except emitter if forced)
        z_cut = float(z_vals[-2])
        hemi_cut = from_ase(slab, emitter=i_em, radius=5.6, z_surf=z_cut)
        self.assertLessEqual(
            float(np.max(hemi_cut["pos"][:, 2] + slab.get_positions()[i_em, 2])), z_cut + 1e-8
        )

        # Validation guards
        with self.assertRaises(ValueError):
            from_ase(slab, emitter=i_em, radius=5.0, shape="cube")
        with self.assertRaises(ValueError):
            from_ase(slab, emitter=i_em, radius=-1.0)
        with self.assertRaises(IndexError):
            from_ase(slab, emitter=-1, radius=5.0)
        with self.assertRaises(IndexError):
            from_ase(slab, emitter=len(slab), radius=5.0)

    def test_04_radial_dipole_integral_analytic(self):
        k = 2.0
        r = np.geomspace(1e-5, 25.0, 4000)
        P1s = 2.0 * r * np.exp(-r)
        val, delta = radial_dipole_integral(r, P1s, lambda _x: 0.0, 25.0, k**2, k, 1, 0.0, energy_norm=False)
        exact = 16.0 * k / (1.0 + k**2) ** 3
        self.assertLess(abs(val - exact) / exact, 1e-5)
        self.assertLess(abs(delta), 1e-9)

    def test_05_symmetry_ops_and_averaging(self):
        self.assertEqual(c3v_ops().shape, (6, 3, 3))
        self.assertEqual(c4v_ops().shape, (8, 3, 3))
        self.assertEqual(c6v_ops().shape, (12, 3, 3))
        avg_d = average_domains(np.array([[1.0, 2.0], [3.0, 4.0]]))
        self.assertTrue(np.allclose(avg_d, [2.0, 3.0]))
        avg_e = average_emitters(
            np.array([[1.0, 1.0], [2.0, 2.0]]),
            depths=np.array([0.0, 5.0]),
            mfp=5.0,
            cos_theta=np.array([1.0, 0.5]),
        )
        self.assertEqual(avg_e.shape, (2,))
        self.assertTrue(avg_e[0] > avg_e[1])  # deeper emitter more attenuated at grazing cos_theta

    def test_06_inverse_optimizers_and_uq(self):
        res = minimize_lbfgs(lambda x: (float(np.sum((x - 1.5) ** 2)), 2.0 * (x - 1.5)), np.array([0.0, 3.0]))
        self.assertTrue(np.allclose(res.x, [1.5, 1.5], atol=1e-7))
        J = np.eye(4, 2)
        sd, cov, cond = cramer_rao_bounds(J, sigma=0.5)
        self.assertTrue(np.allclose(sd, [0.5, 0.5]))
        self.assertAlmostEqual(cond, 1.0)
        self.assertEqual(cov.shape, (2, 2))

    def test_07_io_export_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            p_npz = Path(tmp) / "out.npz"
            save_result_npz(p_npz, a=np.arange(4.0))
            self.assertTrue(np.allclose(load_result_npz(p_npz)["a"], np.arange(4.0)))
            p_json = Path(tmp) / "out.json"
            save_result_json(p_json, {"x": np.float64(1.25), "arr": np.array([1, 2])})
            loaded = load_result_json(p_json)
            self.assertEqual(loaded["x"], 1.25)
            self.assertEqual(loaded["arr"], [1, 2])


if __name__ == "__main__":
    unittest.main(verbosity=2)
