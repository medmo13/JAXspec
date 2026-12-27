"""Photoelectron diffraction (PED/XPD) observable: NumPy reference + RTR-GMRES model.

Contains:
- ``PEDSetup`` / ``PED``: MsSpec-convention dense NumPy reference with hand-derived adjoint.
- ``final_channels`` / ``source_weights`` / ``amplitudes_to_intensity``: dipole matrix elements
  (with exact 4*pi/3 factor matching MsSpec / ``JaxPED`` 1:1).
- ``PEDModel`` (aliased as ``RtrPED``): matrix-free Rehr-Albers RTR + GMRES differentiable
  model with Debye-Waller (``U``, ``surface``, ``rsj``), ``x0`` warm-start, ``M`` preconditioner
  hook, and GMRES convergence diagnostics (``solve_with_info`` / ``last_info``).
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import scipy.linalg as sla

from ..algorithms.dense_op import Basis, apply_dA_atom, assemble, contract_pairs
from ..algorithms.gmres import solve as gmres_solve
from ..algorithms.gmres import solve_with_info as gmres_solve_with_info
from ..algorithms.rtr_op import RTROperator, pair_list
from ..physics.angular import gaunt, gaunt_table, lm_index, ylm
from ..physics.propagator import ylm_jax
from ..physics.thermal import dw_factor_jax

jax.config.update("jax_enable_x64", True)


# ---------------------------------------------------------------------------
# Dense NumPy reference (MsSpec conventions + hand-derived adjoint)
# ---------------------------------------------------------------------------


VALID_RAD_CONVENTIONS = ("phagen", "exact")


def _validate_rad_convention(rad_convention: str) -> str:
    if rad_convention not in VALID_RAD_CONVENTIONS:
        raise ValueError(
            f"Unknown rad_convention={rad_convention!r}; expected one of {VALID_RAD_CONVENTIONS}."
        )
    return rad_convention


def _emitter_factor_np(t_l, rad_convention: str):
    """Emitter-side phase factor multiplying ``rad[lf]``.

    - ``"phagen"``: ``t_l = sin(delta_l) exp(i delta_l)`` (cancels ``1/sin(delta_l)`` in Phagen ``tmatrix.rad``).
    - ``"exact"``:  ``exp(i delta_l) = sqrt(1 + 2i t_l)`` (pole-free at Ramsauer nodes ``delta_l = 0``).
      Assumes ``Re(exp(i delta_l)) >= 0``, i.e. ``delta_l in (-pi/2, pi/2)`` (branch cut on negative real axis).
    """
    _validate_rad_convention(rad_convention)
    t = np.asarray(t_l, dtype=complex)
    if rad_convention == "phagen":
        return t
    return np.sqrt(1.0 + 2j * t)


def _emitter_factor_jax(t_l, rad_convention: str):
    """JAX counterpart of :func:`_emitter_factor_np` (pole-free and differentiable at ``t_l = 0``)."""
    _validate_rad_convention(rad_convention)
    if rad_convention == "phagen":
        return t_l
    return jnp.sqrt(1.0 + 2j * t_l)


@dataclass
class PEDSetup:
    pos: np.ndarray  # (N, 3) Angstrom, atom 0 = absorber
    lmax: np.ndarray  # (N,) lmax per atom
    t: list  # per atom: complex t_l (operator convention, TL)
    k: complex  # VK (Re k = q, Im k = kappa), 1/Angstrom
    li: int  # initial-state l
    rad: tuple  # (R(li -> li-1), R(li -> li+1))
    dirs: np.ndarray  # (D, 3) internal detector directions (unit)
    pols: np.ndarray  # (D, E, 3) real polarization vectors
    gamma: float = 0.0  # surface attenuation 1/(2 lambda); 0 disables
    z_top: float = 0.0  # z of the top plane (VAL(1))
    U: np.ndarray | None = None  # (N,) MSD in DW factor (Angstrom^2); None disables
    surface: np.ndarray | None = None  # (N,) bool, atoms in the surface (anisotropic DW)
    rsj: float = 1.2
    initl: int = 2  # 2: both l_i -/+ 1 channels
    rad_convention: str = "phagen"  # "phagen" (R/sin d) or "exact" (raw R, pole-free)

    def __post_init__(self):
        _validate_rad_convention(self.rad_convention)
        lmax_arr = np.asarray(self.lmax, dtype=int)
        if lmax_arr.ndim != 1 or len(lmax_arr) == 0:
            raise ValueError(f"lmax must be a non-empty 1D array, got shape {lmax_arr.shape}.")
        if self.li + 1 > int(lmax_arr[0]):
            raise ValueError(
                f"Emitter lmax[0]={int(lmax_arr[0])} is smaller than required final channel li+1={self.li + 1}."
            )
        pos_arr = np.asarray(self.pos, dtype=float)
        if pos_arr.ndim != 2 or pos_arr.shape[1] != 3:
            raise ValueError(f"pos must have shape (N, 3), got {pos_arr.shape}.")
        if len(pos_arr) != len(lmax_arr):
            raise ValueError(f"pos has {len(pos_arr)} atoms but lmax has {len(lmax_arr)}.")
        if len(pos_arr) > 1:
            diff = pos_arr[:, None, :] - pos_arr[None, :, :]
            dist = np.linalg.norm(diff, axis=-1)
            np.fill_diagonal(dist, np.inf)
            dmin = float(np.min(dist))
            if dmin < 1e-9:
                i, j = np.unravel_index(int(np.argmin(dist)), dist.shape)
                raise ValueError(f"Overlapping atoms detected: |r_{i} - r_{j}| = {dmin:.3e} A < 1e-9 A.")


class PED:
    """Differentiable PED NumPy reference model for one kinetic energy."""

    def __init__(self, s: PEDSetup, damping: str = "complex"):
        if damping not in ("complex", "msspec"):
            raise ValueError(f"Unknown damping={damping!r}; expected 'complex' or 'msspec'.")
        self.s = s
        self.damping = damping
        self.rad_convention = _validate_rad_convention(getattr(s, "rad_convention", "phagen"))
        self.N = len(s.pos)
        self.basis = Basis(s.lmax)
        la = int(s.lmax[0])
        lc = [l for l in (s.li - 1, s.li + 1) if l >= 0 and (s.initl == 2 or l == s.li + 1)]
        self.cols = np.array([lm_index(l, m) for l in lc for m in range(-l, l + 1)])
        self.lcol = np.array([l for l in lc for m in range(-l, l + 1)])
        self.mcol = np.array([m for l in lc for m in range(-l, l + 1)])
        if int(self.lcol.max()) > la:
            raise ValueError(f"Final channel l={int(self.lcol.max())} exceeds emitter lmax[0]={la}.")
        self.t_abs = _emitter_factor_np(np.asarray(s.t[0])[self.lcol], self.rad_convention)
        self._dipole()
        self._ylm()

    def _dipole(self):
        s = self.s
        gt = gaunt_table(s.li, int(self.lcol.max()), 1)[:, :, 1]
        li = s.li
        mi = np.arange(-li, li + 1)
        ia = lm_index(li, mi) - li * li
        Rr = np.array([s.rad[0] if l == li - 1 else s.rad[1] for l in self.lcol])
        pref = (4 * np.pi / 3) * (1j**self.lcol) * Rr
        Gm = gt[li * li + ia][:, self.cols]
        Mq = self.mcol[None, :] - mi[:, None]
        Y1 = ylm(1, s.pols)
        ok = np.abs(Mq) <= 1
        Y1c = np.conj(Y1[..., 2 + np.clip(Mq, -1, 1)])
        self.Mdip = pref * Gm * ok * Y1c

    def _ylm(self):
        self.Yd = ylm(self.basis.lmax, self.s.dirs)

    def _weights(self, pos, want_grad: bool = False):
        s = self.s
        d = s.dirs
        k = s.k
        D = len(d)
        dz = d[:, 2]
        att = np.ones((D, self.N))
        if s.gamma:
            att = np.exp(-(s.z_top - pos[None, :, 2]) * s.gamma / dz[:, None])
        rel = pos - pos[0]
        rho = np.linalg.norm(rel, axis=1)
        rho[0] = 1.0
        u = rel / rho[:, None]
        drel = d @ rel.T
        phase = np.exp(-1j * k * drel)
        k2 = abs(k * k)
        sf = np.zeros(self.N) if s.surface is None else s.surface.astype(float)
        if s.U is not None:
            c = d @ u.T
            quad = (1 - c) + sf[None, :] * (s.rsj - 1) * 0.5 * (dz[:, None] - u[None, :, 2]) ** 2
            dw = np.exp(-k2 * s.U[None, :] * quad)
        else:
            dw = np.ones((D, self.N))
            quad = np.zeros((D, self.N))
        w = att * dw * phase
        w[:, 0] = att[:, 0]
        if not want_grad:
            return w
        dlog = np.broadcast_to(-1j * k * d[:, None, :], (D, self.N, 3)).copy()
        if s.U is not None:
            dquad_du = -d[:, None, :] - (
                sf[None, :, None]
                * (s.rsj - 1)
                * (dz[:, None] - u[None, :, 2])[..., None]
                * np.array([0, 0, 1.0])
            )
            P = (np.eye(3)[None] - u[:, :, None] * u[:, None, :]) / rho[:, None, None]
            dlog += -k2 * s.U[None, :, None] * np.einsum("dni,nij->dnj", dquad_du, P)
            dw_dU = w * (-k2 * quad)
        else:
            dw_dU = np.zeros_like(w)
        dWr = w[..., None] * dlog
        dWr[:, 0, :] = 0.0
        dWz = w * (s.gamma / dz[:, None]) if s.gamma else np.zeros_like(w)
        dwq = w * (-1j * drel)
        dwk = w * drel
        if s.U is not None:
            dwq = dwq + w * (-2 * k.real * s.U[None, :] * quad)
            dwk = dwk + w * (-2 * k.imag * s.U[None, :] * quad)
        dwq[:, 0] = 0.0
        dwk[:, 0] = 0.0
        dw_dU[:, 0] = 0.0
        return w, dWr, dWz, dw_dU, dwq, dwk

    def _pos_grad_from_weights(self, rho):
        _, dWr, dWz, _, _, _ = self._wgrad
        g = np.einsum("dk,dka->ka", rho, dWr)
        g[0] -= np.sum(rho[:, 1:, None] * dWr[:, 1:, :], axis=(0, 1))
        g[:, 2] += np.sum(rho * dWz, axis=0)
        return g

    def _Dmatrix(self, w):
        b = self.basis
        Dmat = np.empty((len(self.s.dirs), b.n), complex)
        for j in range(self.N):
            Dmat[:, b.atom_slice(j)] = w[:, j : j + 1] * self.Yd[:, : b.nb[j]]
        return Dmat

    def forward(self, pos=None, cache: bool = True, A=None):
        s = self.s
        pos = s.pos if pos is None else np.asarray(pos, float)
        b = self.basis
        if A is None:
            A = assemble(b, pos, s.k, s.t, damping=self.damping)
        lu = sla.lu_factor(A)
        B = np.zeros((b.n, len(self.cols)), complex)
        B[self.cols, np.arange(len(self.cols))] = 1.0
        X = sla.lu_solve(lu, B)
        wgrad = self._weights(pos, want_grad=True)
        w = wgrad[0]
        Dmat = self._Dmatrix(w)
        Acoef = (Dmat @ X) * self.t_abs[None, :]
        f = np.einsum("demc,dc->dem", self.Mdip, Acoef)
        I = np.sum(np.abs(f) ** 2, axis=(1, 2))
        Adir = self.Yd[:, self.cols] * w[:, :1] * self.t_abs[None, :]
        fdir = np.einsum("demc,dc->dem", self.Mdip, Adir)
        Idir = np.sum(np.abs(fdir) ** 2, axis=(1, 2))
        if cache:
            self._cache = (pos, lu, X, Dmat, wgrad, f, fdir, I, Idir)
        return I, Idir

    def _amplitude_adjoint(self, gI, gIdir):
        pos, lu, X, Dmat, wgrad, f, fdir, _, _ = self._cache
        b = self.basis
        gf = gI[:, None, None] * np.conj(f)
        gA = np.einsum("dem,demc->dc", gf, self.Mdip)
        gX = Dmat.T @ (gA * self.t_abs[None, :])
        Lam = sla.lu_solve(lu, gX, trans=1)
        DX = np.empty((len(self.s.dirs), self.N, len(self.cols)), complex)
        for j in range(self.N):
            DX[:, j, :] = self.Yd[:, : b.nb[j]] @ X[b.atom_slice(j)]
        rho = np.einsum("dc,c,djc->dj", gA, self.t_abs, DX)
        if gIdir is not None:
            gfd = gIdir[:, None, None] * np.conj(fdir)
            gAd = np.einsum("dem,demc->dc", gfd, self.Mdip)
            rho[:, 0] += np.einsum("dc,c,dc->d", gAd, self.t_abs, self.Yd[:, self.cols])
        return Lam, rho

    def gradient(self, gI, gIdir=None, want_k: bool = True, want_U: bool = True):
        pos, lu, X, Dmat, wgrad, f, fdir, _, _ = self._cache
        self._wgrad = wgrad
        Lam, rho = self._amplitude_adjoint(gI, gIdir)
        gp_w = self._pos_grad_from_weights(rho)
        if want_k:
            gp_A, (gq_A, gk_A) = contract_pairs(
                self.basis, pos, self.s.k, self.s.t, Lam, X, want_k=True, damping=self.damping
            )
            gq = 2 * np.real(np.sum(rho * wgrad[4]) - gq_A)
            gk = 2 * np.real(np.sum(rho * wgrad[5]) - gk_A)
        else:
            gp_A = contract_pairs(self.basis, pos, self.s.k, self.s.t, Lam, X, damping=self.damping)
            gq = gk = None
        gpos = 2 * np.real(gp_w - gp_A)
        out = dict(pos=gpos, q=gq, kappa=gk)
        if want_U:
            out["U"] = 2 * np.real(np.sum(rho * wgrad[3], axis=0))
        return out

    def tangent_atom(self, j: int):
        pos, lu, X, Dmat, wgrad, f, fdir, _, _ = self._cache
        _, dWr, dWz, _, _, _ = wgrad
        b = self.basis
        dAX = apply_dA_atom(b, pos, self.s.k, self.s.t, X, j)
        J = np.zeros((len(self.s.dirs), 3))
        Jd = np.zeros((len(self.s.dirs), 3))
        for a in range(3):
            dX = sla.lu_solve(lu, -dAX[a])
            dw = np.zeros((len(self.s.dirs), self.N), complex)
            if j == 0:
                dw[:, 1:] = -dWr[:, 1:, a]
            else:
                dw[:, j] = dWr[:, j, a]
            if a == 2:
                dw[:, j] += dWz[:, j]
            dD = self._Dmatrix(dw)
            df = np.einsum("demc,dc->dem", self.Mdip, ((dD @ X) + (Dmat @ dX)) * self.t_abs[None, :])
            J[:, a] = 2 * np.real(np.sum(np.conj(f) * df, axis=(1, 2)))
            dfd = np.einsum(
                "demc,dc->dem", self.Mdip, self.Yd[:, self.cols] * dw[:, :1] * self.t_abs[None, :]
            )
            Jd[:, a] = 2 * np.real(np.sum(np.conj(fdir) * dfd, axis=(1, 2)))
        return J, Jd


# ---------------------------------------------------------------------------
# Dipole helpers (exact 4*pi/3 parity with JaxPED / MsSpec)
# ---------------------------------------------------------------------------


def final_channels(li: int, lmax: int):
    """Emitter final-state channels LF = (lf, mf), lf = li +/- 1."""
    ch = []
    for lf in (li - 1, li + 1):
        if 0 <= lf <= lmax:
            ch += [(lf, mf) for mf in range(-lf, lf + 1)]
    return ch


def source_weights(li: int, channels, eps, radial):
    """S[n, mi, c] for real polarization vectors eps[n, 3] (includes exact 4*pi/3 factor)."""
    eps = np.atleast_2d(eps)
    Y1 = ylm(1, eps)[:, 1:4]
    S = np.zeros((len(eps), 2 * li + 1, len(channels)), dtype=complex)
    for imi, mi in enumerate(range(-li, li + 1)):
        for c, (lf, mf) in enumerate(channels):
            M = mf - mi
            if abs(M) > 1:
                continue
            g = (-1) ** mf * gaunt(lf, -mf, 1, M, li, mi)
            S[:, imi, c] = (4.0 * np.pi / 3.0) * (1j) ** lf * radial[lf] * g * np.conj(Y1[:, M + 1])
    return S


def amplitudes_to_intensity(
    X,
    pos,
    iem: int,
    t0,
    k: complex,
    lmax: int,
    li: int,
    kdir,
    eps_sets,
    radial,
    depth,
    gamma: float,
    channels=None,
    U=None,
    surface=None,
    rsj: float = 1.2,
    rad_convention: str = "phagen",
):
    """Convert scattering solution X[N*nL, nch] to (I_total[nd], I_direct[nd])."""
    N = len(pos)
    nL = (lmax + 1) ** 2
    if channels is None:
        channels = final_channels(li, lmax)
    lf_arr = np.array([c[0] for c in channels])
    LF_idx = np.array([lf * lf + lf + mf for lf, mf in channels])
    t0_eff = _emitter_factor_np(np.asarray(t0)[lf_arr], rad_convention)
    Xr = X.reshape(N, nL, len(channels)) * t0_eff[None, None, :]
    Yk = ylm(lmax, kdir)
    cos_t = kdir[:, 2]
    att = np.exp(-gamma * depth[None, :] / cos_t[:, None])
    Rj = pos - pos[iem]
    w = att * np.exp(-1j * k * (kdir @ Rj.T))
    if U is not None:
        k2 = float(np.real(k) ** 2 + np.imag(k) ** 2)
        dw = np.asarray(
            dw_factor_jax(
                jnp.asarray(kdir), jnp.asarray(pos), iem, k2, jnp.asarray(U), surface=surface, rsj=rsj
            )
        )
        w = w * dw
    D = np.einsum("dj,dl,jlc->dc", w, Yk, Xr)
    Ddir = att[:, iem, None] * Yk[:, LF_idx] * t0_eff[None, :]
    I = np.zeros(len(kdir))
    Id = np.zeros(len(kdir))
    for ie in range(eps_sets.shape[1]):
        S = source_weights(li, channels, eps_sets[:, ie, :], radial)
        I += np.sum(np.abs(np.einsum("dmc,dc->dm", S, D)) ** 2, axis=1)
        Id += np.sum(np.abs(np.einsum("dmc,dc->dm", S, Ddir)) ** 2, axis=1)
    return I, Id


# ---------------------------------------------------------------------------
# Matrix-free Rehr-Albers RTR + GMRES differentiable model
# ---------------------------------------------------------------------------


class PEDModel:
    """Differentiable matrix-free RTR-GMRES PED model (aliased as ``RtrPED``).

    Supports:
    - Debye-Waller damping (``U``, ``surface``, ``rsj``) matching ``JaxPED``.
    - ``x0`` warm-start and optional left preconditioner ``M`` in ``solve_X`` / ``intensity``.
    - GMRES convergence diagnostics via ``solve_X_with_info`` (stores ``last_info``).
    """

    def __init__(
        self,
        n_atoms: int,
        iem: int,
        lmax: int,
        kdir,
        eps_sets,
        li: int,
        radial,
        damping: str = "complex",
        tol: float = 1e-10,
        restart: int = 60,
        maxiter: int = 20,
        rc=None,
        z_surf=None,
        clip_depth: bool = False,
        rad_convention: str = "phagen",
        chunk_size: int | None = None,
    ):
        if damping not in ("complex", "msspec"):
            raise ValueError(f"Unknown damping={damping!r}; expected 'complex' or 'msspec'.")
        if li + 1 > lmax:
            raise ValueError(f"lmax={lmax} is smaller than required final channel li+1={li + 1}.")
        self.rad_convention = _validate_rad_convention(rad_convention)
        self.N, self.iem, self.lmax, self.li = n_atoms, iem, lmax, li
        self.nL = (lmax + 1) ** 2
        if chunk_size is None:
            est_bytes = n_atoms * max(n_atoms - 1, 0) * (lmax + 1) ** 3 * 16
            chunk_size = 8192 if est_bytes > 400_000_000 else None
        self.op = RTROperator(lmax, damping, rc=rc, chunk_size=chunk_size)
        self.pairs = pair_list(n_atoms)
        self.ch = final_channels(li, lmax)
        self.lf = np.array([c[0] for c in self.ch])
        self.LF = np.array([lf * lf + lf + mf for lf, mf in self.ch])
        self.kdir = jnp.asarray(kdir)
        self.Yk = jnp.asarray(ylm(lmax, kdir))
        S = np.stack(
            [source_weights(li, self.ch, eps_sets[:, e, :], radial) for e in range(eps_sets.shape[1])], 1
        )
        self.S = jnp.asarray(S)
        B = np.zeros((n_atoms * self.nL, len(self.ch)), complex)
        for c, L in enumerate(self.LF):
            B[iem * self.nL + L, c] = 1.0
        self.B = jnp.asarray(B)
        self.tol, self.restart, self.maxiter = tol, restart, maxiter
        self.z_surf = z_surf
        self.clip_depth = clip_depth
        self.last_info: dict | None = None

    def _matvec_fn(self, pos, tl, k):
        op, N = self.op, self.N
        geo = op.geometry(pos, k, self.pairs)
        return lambda v: op.from_pad(op.apply_A(op.to_pad(v, N), tl, geo, self.pairs, N))

    def solve_X(self, pos, tl, k, x0=None, M=None):
        mv = self._matvec_fn(pos, tl, k)
        return gmres_solve(mv, self.B, tol=self.tol, restart=self.restart, maxiter=self.maxiter, M=M, x0=x0)

    def solve_X_with_info(self, pos, tl, k, x0=None, M=None):
        """Solve A X = B and return ``(X, info)`` with iteration count and true rel residual."""
        mv = self._matvec_fn(pos, tl, k)
        X, info = gmres_solve_with_info(
            mv, self.B, tol=self.tol, restart=self.restart, maxiter=self.maxiter, M=M, x0=x0
        )
        self.last_info = info
        return X, info

    def intensity(
        self,
        pos,
        tl,
        k,
        X=None,
        z_surf=None,
        kdir=None,
        gamma=None,
        U=None,
        surface=None,
        rsj: float = 1.2,
        x0=None,
        M=None,
        return_direct: bool = False,
    ):
        """I[nd] (or ``(I, I0)`` if ``return_direct=True``) for pos[N,3], t_l[N, lmax+1], complex k.
        Optional Debye-Waller: ``U`` [N], ``surface`` [N], ``rsj`` (scalar).
        Optional GMRES controls: ``x0`` warm-start, ``M`` left preconditioner."""
        Yk = self.Yk if kdir is None else ylm_jax(self.lmax, kdir)
        kdir = self.kdir if kdir is None else kdir
        if X is None:
            X = self.solve_X(pos, tl, k, x0=x0, M=M)
        N, nL = self.N, self.nL
        t0 = _emitter_factor_jax(tl[self.iem][self.lf], self.rad_convention)
        Xr = X.reshape(N, nL, -1) * t0[None, None, :]
        gam = jnp.imag(k) if gamma is None else gamma
        zs = z_surf if z_surf is not None else (jnp.max(pos[:, 2]) if self.z_surf is None else self.z_surf)
        depth = zs - pos[:, 2]
        if self.clip_depth:
            depth = jnp.maximum(depth, 0.0)
        dz = jnp.maximum(kdir[:, 2:3], 1e-6)
        att = jnp.exp(-gam * depth[None, :] / dz)
        Rj = pos - pos[self.iem]
        w = att * jnp.exp(-1j * k * (kdir @ Rj.T))
        if U is not None:
            k2 = jnp.real(k) ** 2 + jnp.imag(k) ** 2
            w = w * dw_factor_jax(kdir, pos, self.iem, k2, jnp.asarray(U), surface=surface, rsj=rsj)
        w = w.at[:, self.iem].set(att[:, self.iem])
        D = jnp.einsum("dj,dl,jlc->dc", w, Yk, Xr)
        f = jnp.einsum("demc,dc->dem", self.S, D)
        I = jnp.sum(jnp.abs(f) ** 2, axis=(1, 2))
        if not return_direct:
            return I
        Ddir = att[:, self.iem : self.iem + 1] * Yk[:, self.LF] * t0[None, :]
        fdir = jnp.einsum("demc,dc->dem", self.S, Ddir)
        I0 = jnp.sum(jnp.abs(fdir) ** 2, axis=(1, 2))
        return I, I0


RtrPED = PEDModel
