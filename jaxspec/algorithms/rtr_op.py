"""Matrix-free action of A = I - T G with Rehr-Albers rotate-translate-rotate (RTR, JAX).

Layout of a vector: x[atom, l, m + lmax], zero for |m| > l.
Cost per pair: O(lmax^3) instead of O(lmax^4).
"""
from __future__ import annotations

from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np

from ..physics.angular import gaunt, lm_arrays, wigner_quad
from ..physics.propagator import hankel1_jax

jax.config.update("jax_enable_x64", True)


def rot_x(t: float) -> np.ndarray:
    c, s = np.cos(t), np.sin(t)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_z(t: float) -> np.ndarray:
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


@lru_cache(maxsize=None)
def w0_matrix(lmax: int) -> np.ndarray:
    """W(R_x(-pi/2)) per l, padded."""
    return wigner_quad(lmax, rot_x(-np.pi / 2))


# Fixed generic frame so lattice bonds never lie on its poles (smooth alpha, beta gradients).
FRAME_Q = rot_z(0.4123) @ rot_x(0.7311) @ rot_z(1.1291)


@lru_cache(maxsize=None)
def frame_matrix(lmax: int) -> np.ndarray:
    return wigner_quad(lmax, FRAME_Q)


@lru_cache(maxsize=None)
def axial_table(lmax: int) -> np.ndarray:
    """C[m+lmax, l, l', l''] so that A^m_{l l'}(r) = sum_l'' C h_l''(k r)."""
    C = np.zeros((2 * lmax + 1, lmax + 1, lmax + 1, 2 * lmax + 1), complex)
    for m in range(-lmax, lmax + 1):
        for l in range(abs(m), lmax + 1):
            for lp in range(abs(m), lmax + 1):
                for lpp in range(abs(l - lp), l + lp + 1, 2):
                    g = (-1) ** m * gaunt(lp, m, l, -m, lpp, 0)
                    if g == 0.0:
                        continue
                    y0 = np.sqrt((2 * lpp + 1) / (4 * np.pi))
                    C[m + lmax, l, lp, lpp] = 4 * np.pi * 1j * (1j) ** lpp * y0 * g
    return C


def taper(r, rc, width):
    """C^2 smooth switch: 1 for r < rc - width, 0 for r > rc."""
    if rc is None:
        return jnp.ones_like(r)
    s = jnp.clip((rc - r) / width, 0.0, 1.0)
    return s**3 * (10 - 15 * s + 6 * s**2)


def _rot(W, z):
    """y[p, l, a] = sum_b W[l, a, b] z[p, l, b] (fused multiply-reduce)."""
    return jnp.sum(W[None] * z[:, :, None, :], axis=-1)


def pair_list(n_atoms: int):
    i, j = np.where(~np.eye(n_atoms, dtype=bool))
    return i, j


class RTROperator:
    """Matrix-free action y = A x with A = I - T G (all inputs JAX arrays).

    When ``chunk_size`` is set (e.g. ``8192``), ``geometry`` stores only lightweight
    per-pair ``(r, ea, eb, k)`` arrays and ``apply_G`` streams the axial propagator
    ``A`` in ``jax.lax.scan`` chunks (with ``jax.checkpoint`` for low-memory VJP).
    """

    def __init__(self, lmax: int, damping: str = "complex", rc=None, width: float = 1.0,
                 chunk_size: int | None = None):
        self.lmax = lmax
        self.damping = damping
        self.rc = rc
        self.width = width
        self.chunk_size = None if (chunk_size is None or chunk_size <= 0) else int(chunk_size)
        self.W0 = jnp.asarray(w0_matrix(lmax))
        self.W0h = jnp.conj(self.W0).transpose(0, 2, 1)
        self.Q = jnp.asarray(FRAME_Q)
        self.WQ = jnp.asarray(frame_matrix(lmax))
        self.WQh = jnp.conj(self.WQ).transpose(0, 2, 1)
        self.C = jnp.asarray(axial_table(lmax))
        self.mvec = jnp.arange(-lmax, lmax + 1)
        ls, ms = lm_arrays(lmax)
        self.ls, self.ms = ls, ms
        mask = np.zeros((lmax + 1, 2 * lmax + 1), bool)
        for l in range(lmax + 1):
            mask[l, lmax - l : lmax + l + 1] = True
        self.mask = jnp.asarray(mask)

    def _axial_A(self, r, k):
        if self.damping == "complex":
            h = hankel1_jax(2 * self.lmax, k * r)
        else:
            h = hankel1_jax(2 * self.lmax, jnp.real(k) * r) * jnp.exp(-jnp.imag(k) * r)[:, None]
        A = jnp.einsum("mabn,pn->pmab", self.C[self.lmax :], h)
        return A * taper(r, self.rc, self.width)[:, None, None, None]

    def geometry(self, pos, k, pairs):
        i, j = pairs
        R = (pos[i] - pos[j]) @ self.Q.T
        r = jnp.linalg.norm(R, axis=1)
        rho = jnp.sqrt(R[:, 0] ** 2 + R[:, 1] ** 2 + 1e-30)
        beta = jnp.arctan2(rho, R[:, 2])
        alpha = jnp.arctan2(R[:, 1], R[:, 0])
        ea = jnp.exp(-1j * self.mvec[None, :] * alpha[:, None])
        eb = jnp.exp(-1j * self.mvec[None, :] * beta[:, None])
        if self.chunk_size is not None:
            return dict(r=r, k=k, ea=ea, eb=eb)
        return dict(A=self._axial_A(r, k), ea=ea, eb=eb)

    def _apply_G_pairs(self, xQ, i, j, A, ea, eb, n_atoms: int):
        xj = xQ[j]
        z = xj * jnp.conj(ea)[:, None, :]
        z = _rot(self.W0h, z)
        z = z * jnp.conj(eb)[:, None, :]
        z = _rot(self.W0, z)
        L = self.lmax
        zs = jnp.stack([z[:, :, L:], z[:, :, L::-1]], axis=1).transpose(0, 1, 3, 2)
        zs = jnp.sum(A[:, None] * zs[:, :, :, None, :], axis=-1)
        zs = zs.transpose(0, 1, 3, 2)
        z = jnp.concatenate([zs[:, 1, :, :0:-1], zs[:, 0]], axis=-1)
        z = _rot(self.W0h, z)
        z = z * eb[:, None, :]
        z = _rot(self.W0, z)
        z = z * ea[:, None, :]
        return jax.ops.segment_sum(z, i, num_segments=n_atoms)

    def apply_G(self, x, geo, pairs, n_atoms: int):
        i, j = pairs
        xQ = _rot(self.WQ, x)
        if self.chunk_size is None:
            out = self._apply_G_pairs(xQ, i, j, geo["A"], geo["ea"], geo["eb"], n_atoms)
            return _rot(self.WQh, out)
        P = int(np.asarray(i).shape[0])
        if P == 0:
            return jnp.zeros_like(x)
        cs = min(self.chunk_size, P)
        n_chunks = (P + cs - 1) // cs
        pad = n_chunks * cs - P
        i_a = jnp.asarray(i)
        j_a = jnp.asarray(j)
        r_a, ea_a, eb_a, k = geo["r"], geo["ea"], geo["eb"], geo["k"]
        valid = jnp.ones((P,), dtype=r_a.dtype)
        if pad > 0:
            i_a = jnp.pad(i_a, (0, pad), constant_values=0)
            j_a = jnp.pad(j_a, (0, pad), constant_values=0)
            r_a = jnp.pad(r_a, (0, pad), constant_values=1.0)
            ea_a = jnp.pad(ea_a, ((0, pad), (0, 0)), constant_values=0.0)
            eb_a = jnp.pad(eb_a, ((0, pad), (0, 0)), constant_values=0.0)
            valid = jnp.pad(valid, (0, pad), constant_values=0.0)
        chunks = (
            i_a.reshape(n_chunks, cs),
            j_a.reshape(n_chunks, cs),
            r_a.reshape(n_chunks, cs),
            ea_a.reshape(n_chunks, cs, -1),
            eb_a.reshape(n_chunks, cs, -1),
            valid.reshape(n_chunks, cs),
        )

        @jax.checkpoint
        def step(acc, ch):
            ic, jc, rc, eac, ebc, vc = ch
            Ac = self._axial_A(rc, k) * vc[:, None, None, None]
            return acc + self._apply_G_pairs(xQ, ic, jc, Ac, eac, ebc, n_atoms), None

        out, _ = jax.lax.scan(step, jnp.zeros_like(xQ), chunks)
        return _rot(self.WQh, out)

    def apply_A(self, x, tl_pad, geo, pairs, n_atoms: int):
        return x - tl_pad[:, :, None] * self.apply_G(x, geo, pairs, n_atoms)

    def to_pad(self, v, n_atoms: int):
        v = v.reshape(n_atoms, -1)
        out = jnp.zeros((n_atoms, self.lmax + 1, 2 * self.lmax + 1), v.dtype)
        return out.at[:, self.ls, self.ms + self.lmax].set(v, unique_indices=True)

    def from_pad(self, x):
        return x[:, self.ls, self.ms + self.lmax].reshape(-1)
