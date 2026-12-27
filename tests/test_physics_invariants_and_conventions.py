"""Physics-invariant, symmetry, coordinate-chirality, refraction, DW, and limit tests."""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from jaxspec import PED, JaxPED, PEDSetup, UnifiedPED
from jaxspec.algorithms.registry import get_cpu_device
from jaxspec.observables.geometry import theta_scan_eps_sets, theta_scan_geometry
from jaxspec.physics.phases import tl_from_delta

jax.config.update("jax_enable_x64", True)


def _base_cluster(gamma: float = 0.0, z_top: float = 2.0, U=None, li: int = 1, lmax: int = 3):
    pos = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.7, -0.5, 1.8],
            [-1.4, 1.3, 1.9],
            [0.3, 1.8, -1.6],
        ],
        dtype=float,
    )
    t0 = tl_from_delta(np.array([0.4, -0.8, 0.55, 0.19])[: lmax + 1])
    t1 = tl_from_delta(np.array([-0.2, 0.6, 0.95, 0.25])[: lmax + 1])
    dirs, pols = theta_scan_eps_sets([12.0, 38.0, 62.0], phi_deg=25.0, th_light_deg=-55.0)
    rad = (0.0, 1.0) if li == 0 else (0.3, 1.0)
    return PEDSetup(
        pos=pos,
        lmax=np.full(len(pos), lmax, dtype=int),
        t=[t0, t1, t1, t1],
        k=6.5 + 0.09j,
        li=li,
        rad=rad,
        dirs=dirs,
        pols=pols,
        gamma=gamma,
        z_top=z_top,
        U=U,
        rad_convention="exact",
    )


def test_rigid_body_translation_invariance():
    """Rigid shift of all atoms (and z_top when gamma > 0) leaves intensity invariant to < 1e-12."""
    shift = np.array([3.7, -2.4, 5.1])
    for gamma in (0.0, 0.07):
        s0 = _base_cluster(gamma=gamma, z_top=2.2)
        s1 = PEDSetup(
            pos=s0.pos + shift,
            lmax=s0.lmax,
            t=s0.t,
            k=s0.k,
            li=s0.li,
            rad=s0.rad,
            dirs=s0.dirs,
            pols=s0.pols,
            gamma=gamma,
            z_top=s0.z_top + shift[2],
            rad_convention=s0.rad_convention,
        )
        I0 = UnifiedPED(s0, solver="lu", damping="complex").forward()
        I1 = UnifiedPED(s1, solver="lu", damping="complex").forward()
        assert np.max(np.abs(I1 - I0)) / np.max(I0) < 1e-12


def test_so3_global_rotation_covariance():
    """Rotating (pos, dirs, pols) by arbitrary Q in SO(3) (gamma=0) leaves I invariant to < 1e-12."""
    Q = Rotation.from_euler("ZYX", [37.0, 52.0, -118.0], degrees=True).as_matrix()
    s0 = _base_cluster(gamma=0.0, li=2, lmax=4)
    s1 = PEDSetup(
        pos=s0.pos @ Q.T,
        lmax=s0.lmax,
        t=s0.t,
        k=s0.k,
        li=s0.li,
        rad=s0.rad,
        dirs=s0.dirs @ Q.T,
        pols=np.einsum("ij,dej->dei", Q, s0.pols),
        gamma=0.0,
        z_top=0.0,
        rad_convention=s0.rad_convention,
    )
    I0 = UnifiedPED(s0, solver="lu", damping="complex").forward()
    I1 = UnifiedPED(s1, solver="lu", damping="complex").forward()
    assert np.max(np.abs(I1 - I0)) / np.max(I0) < 1e-12


@pytest.mark.parametrize(
    "fold,angles_deg",
    [
        (4, [0.0, 90.0, 180.0, 270.0]),
        (3, [0.0, 120.0, 240.0]),
    ],
)
def test_crystal_point_group_symmetry_c4v_c3v(fold, angles_deg):
    """C4v and C3v clusters produce exact rotational and mirror-plane symmetry (< 1e-11)."""
    r_xy = 2.0
    pos = [(0.0, 0.0, 0.0)]
    for k in range(fold):
        a = 2.0 * np.pi * k / fold
        pos.append((r_xy * np.cos(a), r_xy * np.sin(a), 1.8))
    pos = np.array(pos, dtype=float)
    t0 = tl_from_delta(np.array([0.3, -0.7, 0.5, 0.15]))
    t1 = tl_from_delta(np.array([-0.2, 0.65, 0.85, 0.22]))

    def eval_phi(phi_deg: float) -> np.ndarray:
        dirs, pols = theta_scan_eps_sets([15.0, 40.0, 60.0], phi_deg=phi_deg, th_light_deg=-55.0)
        s = PEDSetup(
            pos=pos,
            lmax=np.full(len(pos), 3, int),
            t=[t0] + [t1] * fold,
            k=6.8 + 0.08j,
            li=1,
            rad=(0.3, 1.0),
            dirs=dirs,
            pols=pols,
            gamma=0.05,
            z_top=2.0,
            rad_convention="exact",
        )
        return UnifiedPED(s, solver="lu", damping="complex").forward()

    I_ref = eval_phi(angles_deg[0])
    for ph in angles_deg[1:]:
        I_ph = eval_phi(ph)
        assert np.max(np.abs(I_ph - I_ref)) / np.max(I_ref) < 1e-11
    # Mirror symmetry across x-z plane (phi = 17 deg vs -17 deg)
    Ip = eval_phi(17.0)
    Im = eval_phi(-17.0)
    assert np.max(np.abs(Ip - Im)) / np.max(Ip) < 1e-11


def test_species_swap_sensitivity_and_forward_focusing():
    """Swapping Au/Sn scatterer t_l changes intensity clearly; collinear scatterer focuses along +z."""
    pos = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 2.5],  # on-axis forward scatterer
            [2.6, 0.0, 2.1],
        ],
        dtype=float,
    )
    t_sn = tl_from_delta(np.array([0.46, -1.52, -0.76, -0.24, 1.20]))
    t_au = tl_from_delta(np.array([-0.32, 0.78, 1.41, 1.50, 1.46]))
    dirs, pols = theta_scan_eps_sets([0.0, 20.0, 45.0, 65.0], phi_deg=0.0, th_light_deg=-55.0)
    s_a = PEDSetup(
        pos=pos,
        lmax=np.full(3, 4, int),
        t=[t_sn, t_au, t_sn],
        k=7.7 + 0.07j,
        li=2,
        rad=(0.3, 1.0),
        dirs=dirs,
        pols=pols,
        rad_convention="exact",
    )
    s_b = PEDSetup(
        pos=pos,
        lmax=np.full(3, 4, int),
        t=[t_sn, t_sn, t_au],
        k=7.7 + 0.07j,
        li=2,
        rad=(0.3, 1.0),
        dirs=dirs,
        pols=pols,
        rad_convention="exact",
    )
    Ia = UnifiedPED(s_a, solver="lu", damping="complex").forward()
    Ib = UnifiedPED(s_b, solver="lu", damping="complex").forward()
    rel = np.max(np.abs(Ia - Ib)) / np.max(Ia)
    assert rel > 0.15, f"Species swap produced unexpectedly small change: rel={rel:.3e}"
    # Strong forward scattering along +z (theta=0) vs theta=45 deg
    assert Ia[0] > Ia[2]


def test_snell_refraction_and_grazing_attenuation():
    """V0 > 0 refracts theta_int < theta_ext; grazing angles 70-85 deg keep att in (0, 1]."""
    for th_ext in (15.0, 45.0, 70.0, 80.0, 85.0):
        d0, _ = theta_scan_geometry(th_ext, 0.0, thlum_deg=-55.0, vint=0.0, ekin=211.7)
        d1, _ = theta_scan_geometry(th_ext, 0.0, thlum_deg=-55.0, vint=15.7, ekin=211.7)
        th0 = np.degrees(np.arccos(np.clip(d0[2], -1.0, 1.0)))
        th1 = np.degrees(np.arccos(np.clip(d1[2], -1.0, 1.0)))
        assert th1 < th0
        # Exact Snell law check
        assert (
            abs(np.sin(np.radians(th1)) / np.sin(np.radians(th0)) - np.sqrt(211.7 / (211.7 + 15.7))) < 1e-12
        )

    # Grazing attenuation bounded in (0, 1] for atoms at/below z_top
    s = _base_cluster(gamma=0.08, z_top=2.0)
    dirs, pols = theta_scan_eps_sets([70.0, 80.0, 85.0], phi_deg=10.0, th_light_deg=-55.0)
    sg = PEDSetup(
        pos=s.pos,
        lmax=s.lmax,
        t=s.t,
        k=s.k,
        li=s.li,
        rad=s.rad,
        dirs=dirs,
        pols=pols,
        gamma=0.08,
        z_top=2.0,
        rad_convention="exact",
    )
    att = np.exp(-(sg.z_top - sg.pos[None, :, 2]) * sg.gamma / sg.dirs[:, 2:3])
    assert np.all(np.isfinite(att))
    assert np.all(att <= 1.0 + 1e-14) and np.all(att > 0.0)
    I = UnifiedPED(sg, solver="lu", damping="complex").forward()
    assert np.all(np.isfinite(I)) and np.all(I > 0.0)


def test_debye_waller_identity_monotonicity_and_zero_recoil_grad():
    """U=0 matches U=None to < 1e-13; increasing U damps modulation; emitter recoil grad has no 0/0 NaN."""
    s_none = _base_cluster(gamma=0.05, z_top=2.2, U=None)
    s_zero = _base_cluster(gamma=0.05, z_top=2.2, U=np.zeros(4))
    I_none = UnifiedPED(s_none, solver="lu", damping="complex").forward()
    I_zero = UnifiedPED(s_zero, solver="lu", damping="complex").forward()
    assert np.max(np.abs(I_zero - I_none)) / np.max(I_none) < 1e-13

    # Increasing U damps scattering modulation |I - Idir|
    _, Id_none = PED(s_none, damping="complex").forward()
    mods = []
    for uval in (0.0, 0.02, 0.06):
        su = _base_cluster(gamma=0.05, z_top=2.2, U=np.full(4, uval))
        Iu = UnifiedPED(su, solver="lu", damping="complex").forward()
        mods.append(float(np.linalg.norm(Iu - Id_none)))
    assert mods[0] > mods[1] > mods[2]

    # Emitter (atom 0) has rho=0 in DW recoil formula -> gradient wrt pos[0] and U[0] MUST be finite!
    su = _base_cluster(gamma=0.05, z_top=2.2, U=np.array([0.015, 0.012, 0.012, 0.012]))
    with jax.default_device(get_cpu_device()):
        m = JaxPED(su, mode="adjoint", damping="complex")
        p = m.params()
        val, grads = m.value_and_grad(lambda I, Id, _: jnp.sum(I**2), argnames=("pos", "U"))(p)
    assert np.isfinite(float(val))
    assert np.all(np.isfinite(np.asarray(grads["pos"])))
    assert np.all(np.isfinite(np.asarray(grads["U"])))


def test_polar_axis_collinear_z_dimer_regularity():
    """theta=0 deg collinear z-dimer has no 1/sin(theta) pole in forward or AD vs FD gradients."""
    pos = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 2.35]], dtype=float)
    t0 = tl_from_delta(np.array([0.35, -0.82, 0.44, 0.12]))
    t1 = tl_from_delta(np.array([-0.22, 0.71, 0.90, 0.20]))
    dirs, pols = theta_scan_eps_sets([0.0, 0.01, 25.0], phi_deg=0.0, th_light_deg=-55.0)
    s = PEDSetup(
        pos=pos,
        lmax=np.array([3, 3]),
        t=[t0, t1],
        k=6.4 + 0.08j,
        li=1,
        rad=(0.25, 1.0),
        dirs=dirs,
        pols=pols,
        gamma=0.05,
        z_top=2.5,
        rad_convention="exact",
    )
    with jax.default_device(get_cpu_device()):
        m = JaxPED(s, mode="adjoint", damping="complex")
        p = m.params()
        loss = lambda I, Id, _: jnp.sum(I**2)
        val, g = m.value_and_grad(loss, argnames=("pos",))(p)
        gp = np.asarray(g["pos"])
        assert np.isfinite(float(val)) and np.all(np.isfinite(gp))
        # Central FD on z and x (collinear axis!)
        h = 1e-6
        pos_np = np.asarray(p["pos"])
        for j in (0, 1):
            for a in (0, 2):
                pp, pm = pos_np.copy(), pos_np.copy()
                pp[j, a] += h
                pm[j, a] -= h
                fp = float(loss(*m.intensities(dict(p, pos=jnp.asarray(pp))), p))
                fm = float(loss(*m.intensities(dict(p, pos=jnp.asarray(pm))), p))
                fd = (fp - fm) / (2.0 * h)
                assert abs(gp[j, a] - fd) <= 1e-8 * max(1.0, abs(fd))


def test_zero_scatterer_direct_limit_and_kappa_zero_continuity():
    """t_l = 0 for scatterers gives I == I_direct to < 1e-13; kappa -> 0+ unifies complex & msspec damping."""
    s = _base_cluster(gamma=0.0, li=2, lmax=4)
    z_t = np.zeros_like(s.t[1])
    s_dir = PEDSetup(
        pos=s.pos,
        lmax=s.lmax,
        t=[s.t[0], z_t, z_t, z_t],
        k=s.k,
        li=s.li,
        rad=s.rad,
        dirs=s.dirs,
        pols=s.pols,
        rad_convention="exact",
    )
    I, Id = JaxPED(s_dir, mode="adjoint", damping="complex").forward()
    assert np.max(np.abs(I - Id)) / np.max(Id) < 1e-13

    # kappa = 0: damping="complex" and damping="msspec" are mathematically identical!
    s_k0 = PEDSetup(
        pos=s.pos,
        lmax=s.lmax,
        t=s.t,
        k=6.5 + 0.0j,
        li=s.li,
        rad=s.rad,
        dirs=s.dirs,
        pols=s.pols,
        rad_convention="exact",
    )
    Ic = UnifiedPED(s_k0, solver="lu", damping="complex").forward()
    Im = UnifiedPED(s_k0, solver="lu", damping="msspec").forward()
    assert np.max(np.abs(Ic - Im)) / np.max(Ic) < 1e-12


def test_vbh_xc_negativity_and_monotonicity():
    """Static von Barth-Hedin XC potential is strictly negative and monotonically increasing with rs."""
    import pytest

    from jaxspec.physics.xc import vbh_xc

    rs = np.geomspace(0.05, 10.0, 64)
    vals = vbh_xc(rs)
    assert vals.shape == rs.shape
    assert np.all(np.isfinite(vals))
    assert np.all(vals < 0.0)
    # Higher density (smaller rs) -> deeper (more negative) XC potential
    assert np.all(np.diff(vals) > 0.0)
    assert vbh_xc(0.0) == 0.0

    with pytest.raises(ValueError, match="Unknown xc"):
        from jaxspec.physics.potential import interstitial_energy

        interstitial_energy(None, 4.0, xc="invalid")


def test_movable_cluster_geometry_invariants():
    """Verify orthonormality, constant analyzer-beam projection, and refraction Jacobian."""
    from jaxspec.observables.geometry import movable_cluster_geometry

    th = np.array([0.0, 25.0, 45.0, 80.0])
    ph = np.array([0.0, 33.0, 127.0, 215.0])
    beta = 55.0
    dirs0, pols0, tr0 = movable_cluster_geometry(th, ph, beta_deg=beta, v0_ev=0.0, e_kin_ev=840.0)
    e1, e2 = pols0[:, 0, :], pols0[:, 1, :]
    assert np.allclose(np.linalg.norm(e1, axis=1), 1.0, atol=1e-14)
    assert np.allclose(np.linalg.norm(e2, axis=1), 1.0, atol=1e-14)
    assert np.allclose(np.sum(e1 * e2, axis=1), 0.0, atol=1e-14)
    assert np.allclose(np.sum(dirs0 * e1, axis=1), np.sin(np.radians(beta)), atol=1e-14)
    assert np.allclose(np.sum(dirs0 * e2, axis=1), 0.0, atol=1e-14)
    assert np.allclose(tr0, 1.0, atol=1e-14)

    _, _, tr12 = movable_cluster_geometry(
        np.array([80.0]), np.array([15.0]), beta_deg=beta, v0_ev=12.0, e_kin_ev=840.0
    )
    th_out = np.radians(80.0)
    th_int = np.arcsin(np.sin(th_out) * np.sqrt(840.0 / 852.0))
    expected_tr = (np.cos(th_out) / np.cos(th_int)) / (1.0 + 12.0 / 840.0)
    assert abs(tr12[0] - expected_tr) < 1e-14
    assert abs(tr12[0] - 0.8179) < 1e-3


def test_potential_vbh_ag_delta3_at_56eV():
    """xc='vbh' shifts Ag f-wave phase shift into [60, 80] deg (mod 180) at E_int = 56 eV."""
    from scipy.interpolate import CubicSpline

    from jaxspec.physics.phases import phase_shifts
    from jaxspec.physics.potential import BOHR, atomic_functions, build_cluster, interstitial_energy

    RY = 13.605693122994
    a0 = 4.0853
    d_nn = a0 / np.sqrt(2.0)
    # Minimal 13-atom fcc Ag first-shell cluster around central Ag
    vecs = np.array(
        [[0, 0, 0]]
        + [[sx, sy, 0] for sx in (-1, 1) for sy in (-1, 1)]
        + [[sx, 0, sz] for sx in (-1, 1) for sz in (-1, 1)]
        + [[0, sy, sz] for sy in (-1, 1) for sz in (-1, 1)],
        dtype=float,
    ) * (a0 / 2.0)
    assert np.isclose(np.linalg.norm(vecs[1]), d_nn)
    af = atomic_functions(47, "1s2 2s2 2p6 3s2 3p6 3d10 4s2 4p6 4d10 5s1")
    cl = build_cluster(vecs / BOHR, np.full(len(vecs), 47.0), [af] * len(vecs), n_mc=40_000, seed=0)
    E_ry = 56.0 / RY
    _, vcon = interstitial_energy(cl, E_ry, xc="vbh")
    assert np.isfinite(vcon)
    R_mt = float(cl.r_mt[0])
    rq = np.geomspace(1e-6, R_mt * 1.001, 260)
    v_arr = cl.potential(0, rq, E_ry, sigma=None, xalpha=0.0, xc="vbh")
    v_end = float(v_arr[-1])
    sp = CubicSpline(np.log(rq), rq * (v_arr - v_end))
    lo, hi = np.log(rq[0]), np.log(rq[-1])
    rv = lambda r: float(sp(float(np.clip(np.log(r), lo, hi))))
    d_ag = phase_shifts(rv, R_mt, E_ry, float(np.sqrt(E_ry)), 5, 47.0)
    d3_deg = float(np.degrees(d_ag[3]))
    # Unwrap modulo 180 deg into [0, 180)
    d3_mod180 = d3_deg % 180.0
    assert 60.0 <= d3_mod180 <= 80.0, f"Expected Ag delta_3 in [60, 80] deg, got {d3_mod180:.2f} deg"


def test_mt_zero_continuous_boundary_and_validation():
    """mt_zero='continuous' enforces |V(R_mt)| < 1e-12 and raises ValueError for unknown mt_zero."""
    import pytest

    from jaxspec.physics.potential import BOHR, atomic_functions, build_cluster, interstitial_energy
    from jaxspec.physics.xc import SigmaTable

    RY = 13.605693122994
    d_cc = 2.46 / np.sqrt(3.0)
    pos = np.array([[0.0, 0.0, 0.0], [0.0, d_cc, 0.0], [1.23, 0.5 * d_cc, 0.0], [-1.23, 0.5 * d_cc, 0.0]])
    af = atomic_functions(6, "1s2 2s2 2p2")
    cl = build_cluster(pos / BOHR, np.full(len(pos), 6.0), [af] * len(pos), n_mc=20_000, seed=0)
    E_ry = 342.6 / RY
    ef, _ = interstitial_energy(cl, E_ry, xc="hl")
    sig = SigmaTable(E_ry, ef, n=120)
    r_mt = float(cl.r_mt[0])
    v_hl_end = float(cl.potential(0, np.array([r_mt]), E_ry, sigma=sig, xc="hl", mt_zero="continuous")[0])
    v_vbh_end = float(cl.potential(0, np.array([r_mt]), E_ry, sigma=None, xc="vbh", mt_zero="continuous")[0])
    assert abs(v_hl_end) < 1e-12
    assert abs(v_vbh_end) < 1e-12

    with pytest.raises(ValueError, match="Unknown mt_zero"):
        cl.potential(0, np.array([r_mt]), E_ry, sigma=sig, xc="hl", mt_zero="bad")


def test_mt_zero_continuous_carbon_hl_matches_vbh_at_342p6eV():
    """With mt_zero='continuous', carbon HL and vBH delta_1 agree to < 1.0 deg at 342.6 eV."""
    from scipy.interpolate import CubicSpline

    from jaxspec.physics.phases import phase_shifts
    from jaxspec.physics.potential import BOHR, atomic_functions, build_cluster, interstitial_energy
    from jaxspec.physics.xc import SigmaTable

    RY = 13.605693122994
    a_gr = 2.46
    d_cc = a_gr / np.sqrt(3.0)
    a1 = np.array([a_gr, 0.0, 0.0])
    a2 = np.array([0.5 * a_gr, 0.5 * a_gr * np.sqrt(3.0), 0.0])
    b = np.array([0.0, d_cc, 0.0])
    pts = [i * a1 + j * a2 + sh for i in range(-2, 3) for j in range(-2, 3) for sh in (np.zeros(3), b)]
    pos = np.asarray([p for p in pts if np.linalg.norm(p) <= 3.0], float)
    # Put emitter at origin first
    i0 = int(np.argmin(np.linalg.norm(pos, axis=1)))
    order = [i0] + [i for i in range(len(pos)) if i != i0]
    pos = pos[order]
    af = atomic_functions(6, "1s2 2s2 2p2")
    cl = build_cluster(pos / BOHR, np.full(len(pos), 6.0), [af] * len(pos), n_mc=30_000, seed=0)
    E_ry = 342.6 / RY
    ef, _ = interstitial_energy(cl, E_ry, xc="hl")
    sig = SigmaTable(E_ry, ef, n=140)
    r_mt = float(cl.r_mt[0])
    rq = np.geomspace(1e-6, r_mt * 1.001, 240)
    kb = float(np.sqrt(E_ry))

    deltas = {}
    for xc_name, sig_use in (("hl", sig), ("vbh", None)):
        v = cl.potential(0, rq, E_ry, sigma=sig_use, xalpha=0.0, xc=xc_name, mt_zero="continuous")
        sp = CubicSpline(np.log(rq), rq * v)
        lo, hi = np.log(rq[0]), np.log(rq[-1])
        rv = lambda r, sp=sp, lo=lo, hi=hi: float(sp(float(np.clip(np.log(r), lo, hi))))
        deltas[xc_name] = np.degrees(phase_shifts(rv, r_mt, E_ry, kb, 3, 6.0))

    diff_d1 = abs(float(deltas["hl"][1] - deltas["vbh"][1]))
    assert diff_d1 < 1.0, (
        f"Expected |d1(HL) - d1(vBH)| < 1.0 deg with continuous MT zero, got {diff_d1:.3f} deg"
    )
