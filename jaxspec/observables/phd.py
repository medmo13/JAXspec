"""Energy-scanned photoelectron diffraction (PhD) for an s core level."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from .geometry import c4v_ops, snell_refract_jax, theta_scan_eps_sets
from .ped import PEDModel

HB2M = 3.80998212  # hbar^2 / 2m in eV A^2


def linear_geometry(polar_deg, azim_deg: float, beam_deg: float):
    """Analyser at (polar, azim); beam at polar + beam_deg; linear polarization in that plane."""
    kd, ep = theta_scan_eps_sets(np.atleast_1d(polar_deg), azim_deg, beam_deg)
    return kd, ep[:, 0, :]


def poly_projector(x, keep, deg: int = 3):
    """Matrix Pm with I0 = Pm @ I: least-squares polynomial through the kept points."""
    xs = (x - x.mean()) / (x.max() - x.min())
    V = np.vander(xs, deg + 1)
    C = np.linalg.pinv(V[keep])
    Pm = np.zeros((len(x), len(x)))
    Pm[:, np.where(keep)[0]] = V @ C
    return Pm


class PhDModel:
    """I[scan, E] for one emitter site averaged over symmetry domains."""

    def __init__(
        self,
        n_atoms: int,
        iem: int,
        lmax: int,
        scans,
        beam_deg: float,
        ops=None,
        z_surf=None,
        clip_depth: bool = True,
        **kw,
    ):
        ops = c4v_ops() if ops is None else ops
        kd, ep = [], []
        for pol, az in scans:
            k1, e1 = linear_geometry(pol, az, beam_deg)
            kd.append(np.einsum("gij,j->gi", ops, k1[0]))
            ep.append(np.einsum("gij,j->gi", ops, e1[0]))
        self.ns, self.ng = len(scans), len(ops)
        kd = np.concatenate(kd)
        ep = np.concatenate(ep)[:, None, :]
        self.kd0 = jnp.asarray(kd)
        self.m = PEDModel(
            n_atoms,
            iem,
            lmax,
            kd,
            ep,
            0,
            {1: 1.0},
            damping="msspec",
            z_surf=z_surf,
            clip_depth=clip_depth,
            **kw,
        )

    def intensity(self, pos, tl_E, k_E, z_surf=None, ke_out=None, U=None, surface=None, rsj: float = 1.2):
        """tl_E [nE, N, L+1], k_E [nE] complex -> I [ns, nE]."""

        def one(a):
            k, tl, ke = a
            if ke_out is None:
                return self.m.intensity(pos, tl, k, z_surf=z_surf, U=U, surface=surface, rsj=rsj)
            f = jnp.sqrt(jnp.maximum(ke / jnp.maximum(HB2M * jnp.real(k) ** 2, 1e-12), 0.0))
            kp = self.kd0[:, :2] * f
            kz = jnp.sqrt(jnp.maximum(1.0 - jnp.sum(kp**2, 1, keepdims=True), 1e-12))
            kd = jnp.concatenate([kp, kz], 1)
            return self.m.intensity(pos, tl, k, z_surf=z_surf, kdir=kd, U=U, surface=surface, rsj=rsj)

        ke = jnp.zeros(len(k_E)) if ke_out is None else jnp.asarray(ke_out)
        I = jax.lax.map(one, (k_E, tl_E, ke))
        return I.reshape(-1, self.ns, self.ng).sum(-1).T


class UnifiedPhD:
    """Differentiable multi-energy 2D/1D PhD wrapper around ``UnifiedPED``.

    Evaluates ``chi(E, dir) = I / I0 - 1`` across ``ke_ev[nE]`` and arbitrary detector
    directions ``dirs[nD, 3]`` using ANY registered solver (``lu``, ``gpu_lu``, ``gmres``,
    ``gmres_gpu``), supporting exact reverse-mode gradients with respect to positions,
    inner potential ``V0`` (including optional differentiable Snell refraction when
    ``th_out_deg`` and ``ph_out_deg`` are provided), ``IMFP`` scale (updating both bulk
    ``kappa`` and surface escape ``gamma``), and Debye-Waller ``U``.
    """

    E2K2 = HB2M

    def __init__(
        self,
        setup,
        k0_arr,
        tl_arr,
        solver: str = "gpu_lu",
        damping: str = "complex",
        imfp_base: float = 8.0,
        imfp_arr=None,
        th_out_deg=None,
        ph_out_deg=None,
        **solver_kw,
    ):
        from ..algorithms.registry import UnifiedPED

        self.model = UnifiedPED(setup, solver=solver, damping=damping, **solver_kw)
        self.k0_arr = np.asarray(k0_arr, dtype=np.float64)
        self.tl_arr = np.asarray(tl_arr, dtype=np.complex128)
        self.imfp_base = float(imfp_base)
        self.imfp_arr = None if imfp_arr is None else np.asarray(imfp_arr, dtype=np.float64)
        self.th_out_rad = (
            None if th_out_deg is None else jnp.asarray(np.radians(np.asarray(th_out_deg, float)))
        )
        self.ph_out_rad = (
            None if ph_out_deg is None else jnp.asarray(np.radians(np.asarray(ph_out_deg, float)))
        )
        self.n_atoms = len(setup.pos)
        self.em_mask = jnp.asarray(np.r_[0.0, np.ones(self.n_atoms - 1)], dtype=jnp.float64)
        self._one_fwd = None
        self._one_vjp = None

    def _compile(self):
        if self._one_fwd is not None:
            return
        em_mask = self.em_mask
        m = self.model
        use_snell = self.th_out_rad is not None and self.ph_out_rad is not None
        th_out, ph_out = self.th_out_rad, self.ph_out_rad
        e2k2 = self.E2K2

        def one_chi(pos, v0, imfp_sc, u_val, k0_i, imfp_i, tr_i, ti_i):
            e_kin_i = jnp.maximum(e2k2 * k0_i**2, 1e-6)
            q_v = jnp.sqrt(jnp.maximum(k0_i**2 + v0 / e2k2, 1.0))
            kap_v = 1.0 / jnp.maximum(2.0 * imfp_i * imfp_sc, 1e-6)
            p_in = dict(pos=pos, q=q_v, kappa=kap_v, gamma=kap_v, t_re=tr_i, t_im=ti_i, U=u_val * em_mask)
            if use_snell:
                dirs_i, _ = snell_refract_jax(th_out, ph_out, v0, e_kin_i)
                p_in["dirs"] = dirs_i
            I, I0 = m.intensity_and_direct(p_in)
            return I / jnp.maximum(I0, 1e-300) - 1.0

        with jax.default_device(m.device):
            self._one_fwd = jax.jit(one_chi)
            self._one_vjp = jax.jit(
                lambda pos, v0, imfp_sc, u_val, k0_i, imfp_i, tr_i, ti_i, ct: jax.grad(
                    lambda p, v, s, u: jnp.dot(one_chi(p, v, s, u, k0_i, imfp_i, tr_i, ti_i), ct),
                    argnums=(0, 1, 2, 3),
                )(pos, v0, imfp_sc, u_val)
            )

    def _imfp_i(self, ie: int) -> float:
        return self.imfp_base if self.imfp_arr is None else float(self.imfp_arr[ie])

    def chi(self, pos, v0: float, imfp_scale: float, u_val: float) -> np.ndarray:
        """Forward modulation ``chi[nE, nD]``."""
        self._compile()
        assert self._one_fwd is not None
        pj, vj, sj, uj = [jnp.asarray(z, dtype=jnp.float64) for z in (pos, v0, imfp_scale, u_val)]
        out = []
        with jax.default_device(self.model.device):
            for ie in range(len(self.k0_arr)):
                out.append(
                    np.asarray(
                        self._one_fwd(
                            pj,
                            vj,
                            sj,
                            uj,
                            self.k0_arr[ie],
                            self._imfp_i(ie),
                            self.tl_arr[ie].real,
                            self.tl_arr[ie].imag,
                        ),
                        float,
                    )
                )
        return np.stack(out, axis=0)

    def pullback(self, pos, v0: float, imfp_scale: float, u_val: float, cotangent_chi: np.ndarray):
        """Exact reverse-mode pullback ``(g_pos, g_v0, g_imfp_scale, g_u)`` for ``dL/dchi``."""
        self._compile()
        assert self._one_vjp is not None
        pj, vj, sj, uj = [jnp.asarray(z, dtype=jnp.float64) for z in (pos, v0, imfp_scale, u_val)]
        gp = np.zeros_like(np.asarray(pos, float))
        gv = gs = gu = 0.0
        with jax.default_device(self.model.device):
            for ie in range(len(self.k0_arr)):
                ct_j = jnp.asarray(cotangent_chi[ie], dtype=jnp.float64)
                p_g, v_g, s_g, u_g = self._one_vjp(
                    pj,
                    vj,
                    sj,
                    uj,
                    self.k0_arr[ie],
                    self._imfp_i(ie),
                    self.tl_arr[ie].real,
                    self.tl_arr[ie].imag,
                    ct_j,
                )
                jax.block_until_ready((p_g, v_g, s_g, u_g))
                gp += np.asarray(p_g, float)
                gv += float(v_g)
                gs += float(s_g)
                gu += float(u_g)
        return gp, gv, gs, gu


__all__ = ["PhDModel", "UnifiedPhD", "c4v_ops", "linear_geometry", "poly_projector"]
