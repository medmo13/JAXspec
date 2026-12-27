"""Dense-LU multiple-scattering PED engine in JAX (``JaxPED``).

Supports:
- ``mode='adjoint'`` (default): custom VJP using stored LU factors + pair-block
  contraction of ``Lambda X^T`` (never materializes an ``n x n`` cotangent).
- ``mode='ad'``: pure JAX automatic differentiation (also used for forward-mode JVPs).
- ``precision='double'`` (complex128 CPU LU), ``'mixed'`` (complex64 CPU LU +
  complex128 matrix-free iterative refinement), or ``'gpu'`` (CUDA cuSOLVER
  complex64 LU in ``jaxspec/algorithms/lu_gpu.py`` + complex128 refinement).

RSS optimization (Sprint 1): for ``precision='gpu'``, matrix assembly runs inside
the ``io_callback`` directly into a single contiguous ``complex64`` NumPy buffer
that is freed immediately after ``cudaMemcpy`` — eliminating XLA's multi-copy
scatter buffers (which previously inflated host RSS to ~11x one complex64 matrix,
e.g. 18.2 GB at n=15,939).
"""

from __future__ import annotations

import os
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from ..physics.angular import gaunt_table, lm_arrays, lm_index
from ..physics.propagator import hankel_jax, ylm_jax
from ..physics.thermal import dw_factor_jax

jax.config.update("jax_enable_x64", True)


class JaxPED:
    def __init__(
        self,
        s,
        mode: str = "adjoint",
        pair_chunk: int = 128,
        precision: str | None = None,
        n_refine: int = 1,
        damping: str = "complex",
    ):
        from ..observables.ped import PED

        if damping not in ("complex", "msspec"):
            raise ValueError(f"Unknown damping={damping!r}; expected 'complex' or 'msspec'")
        self.s = s
        self.mode = mode
        self.damping = damping
        self.rad_convention = getattr(s, "rad_convention", "phagen")
        self.precision = precision or os.environ.get("DMS_PRECISION", "double")
        self.n_refine = n_refine
        self.pair_chunk = pair_chunk
        ref = PED(s, damping=damping)
        b = ref.basis
        self.ref = ref
        self.N = N = len(s.pos)
        self.nbm = nbm = b.nbm
        self.Lc = b.Lc
        self.lmax_g = b.lmax
        self._coupling_blocks()
        K, J = np.nonzero(~np.eye(N, dtype=bool))
        self.K, self.J = jnp.asarray(K), jnp.asarray(J)
        valid = np.concatenate([j * nbm + np.arange(b.nb[j]) for j in range(N)])
        self.valid = jnp.asarray(valid)
        self.n = b.n
        groups = {}
        for i, (k_, j_) in enumerate(zip(K, J, strict=True)):
            groups.setdefault((int(b.nb[k_]), int(b.nb[j_])), []).append(i)
        self.pair_groups = []
        self._pair_groups_np = []
        for (nk, nj), idx in groups.items():
            for c0 in range(0, len(idx), self.pair_chunk):
                ic = np.array(idx[c0 : c0 + self.pair_chunk])
                rows = b.off[K[ic]][:, None] + np.arange(nk)[None, :]
                cols = b.off[J[ic]][:, None] + np.arange(nj)[None, :]
                self.pair_groups.append((jnp.asarray(ic), jnp.asarray(rows), jnp.asarray(cols)))
                self._pair_groups_np.append((ic, rows, cols))
        lrow = np.concatenate([np.repeat(np.arange(L + 1), 2 * np.arange(L + 1) + 1) for L in s.lmax])
        self.atom_row = jnp.asarray(np.repeat(np.arange(N), b.nb))
        self.l_row = jnp.asarray(lrow)
        self.cols = jnp.asarray(ref.cols)
        self.lcol = jnp.asarray(ref.lcol)
        self.Mdip = jnp.asarray(ref.Mdip)
        Yd = np.zeros((len(s.dirs), nbm), complex)
        Yd[:, : ref.Yd.shape[1]] = ref.Yd
        self.Yd = jnp.asarray(Yd)
        self.dirs = jnp.asarray(s.dirs)
        self.surface = jnp.asarray(np.zeros(N) if s.surface is None else s.surface.astype(float))
        self.use_dw = s.U is not None
        self.B = jnp.zeros((self.n, len(ref.cols)), complex).at[self.cols, jnp.arange(len(ref.cols))].set(1.0)
        self._ms_solve = self._make_ms_solve()
        self._ms_solve_nofree = (
            self._make_ms_solve(auto_free_gpu=False) if self.precision == "gpu" else self._ms_solve
        )
        self._intens = jax.jit(self.intensities)

    def params(self):
        s = self.s
        tp = np.zeros((self.N, self.lmax_g + 1), dtype=np.complex128)
        for j in range(self.N):
            tp[j, : len(s.t[j])] = s.t[j]
        p = dict(
            pos=jnp.asarray(s.pos),
            q=jnp.asarray(s.k.real),
            kappa=jnp.asarray(s.k.imag),
            t_re=jnp.asarray(tp.real),
            t_im=jnp.asarray(tp.imag),
        )
        p["U"] = jnp.asarray(s.U if s.U is not None else np.zeros(self.N))
        return p

    def operator(self, p=None):
        p = self.params() if p is None else p
        return np.asarray(self._operator(p))

    def _fields(self, pos, q, kappa):
        R = pos[self.K] - pos[self.J]
        r = jnp.sqrt(jnp.sum(R * R, axis=-1))
        if self.damping == "complex":
            kt = q + 1j * kappa
            return hankel_jax(self.Lc, kt * r)[:, self._Lof()] * ylm_jax(self.Lc, R)
        return jnp.exp(-kappa * r)[:, None] * hankel_jax(self.Lc, q * r)[:, self._Lof()] * ylm_jax(self.Lc, R)

    def _operator(self, p):
        return self._assemble(
            self._fields(p["pos"], p["q"], p["kappa"]),
            (p["t_re"] + 1j * p["t_im"])[self.atom_row, self.l_row],
        )

    def _blocks(self, Phi, t, sel, rows, cols):
        Ph = Phi[sel]
        Gc = jnp.concatenate([Ph[:, c] @ C for c, C, _ in self.blocks], axis=1)
        Gc = Gc[:, self.unperm].reshape(-1, self.nbm, self.nbm)
        return Gc[:, : rows.shape[1], : cols.shape[1]] * (-t[rows])[:, :, None]

    def _assemble(self, Phi, t, dtype: Any = complex):
        A = jnp.zeros((self.n, self.n), dtype)
        for sel, rows, cols in self.pair_groups:
            A = A.at[rows[:, :, None], cols[:, None, :]].set(
                self._blocks(Phi, t, sel, rows, cols).astype(dtype)
            )
        return A.at[jnp.arange(self.n), jnp.arange(self.n)].add(1.0)

    def _factor_gpu_from_fields(self, Phi, t):
        """Assemble A directly into a single contiguous complex64 NumPy buffer, factor on GPU, and drop A."""
        from . import lu_gpu

        Phi_np = np.asarray(Phi)
        t_np = np.asarray(t)
        A = np.zeros((self.n, self.n), dtype=np.complex64)
        nbm = self.nbm
        for sel, rows, cols in self._pair_groups_np:
            Ph = Phi_np[sel]
            Gc = np.concatenate([Ph[:, c] @ C for c, C, _ in self._blocks_np], axis=1)
            Gc = Gc[:, self._unperm_np].reshape(-1, nbm, nbm)
            blk = Gc[:, : rows.shape[1], : cols.shape[1]] * (-t_np[rows])[:, :, None]
            A[rows[:, :, None], cols[:, None, :]] = blk.astype(np.complex64)
        np.fill_diagonal(A, A.diagonal() + np.complex64(1.0))
        h = lu_gpu.factor(A)
        del A
        return h

    def _apply(self, Phi, t, X, trans=False):
        Y = X
        for sel, rows, cols in self.pair_groups:
            blk = self._blocks(Phi, t, sel, rows, cols)
            if trans:
                Y = Y.at[cols].add(jnp.einsum("pab,pac->pbc", blk, X[rows]))
            else:
                Y = Y.at[rows].add(jnp.einsum("pab,pbc->pac", blk, X[cols]))
        return Y

    def _pad(self, M):
        out = jnp.zeros((self.N * self.nbm, M.shape[1]), M.dtype).at[self.valid].set(M)
        return out.reshape(self.N, self.nbm, M.shape[1])

    def _apply_G(self, Phi, X):
        """Compute G X without multiplying by t (used for exact dL/dt at Ramsauer zeros t_k = 0)."""
        Y = jnp.zeros_like(X)
        ones = jnp.ones((self.n,), dtype=X.dtype)
        for sel, rows, cols in self.pair_groups:
            blk = -self._blocks(Phi, ones, sel, rows, cols)
            Y = Y.at[rows].add(jnp.einsum("pab,pbc->pac", blk, X[cols]))
        return Y

    def _make_ms_solve(self, auto_free_gpu: bool = True):
        K, J = np.asarray(self.K), np.asarray(self.J)
        chunks = [
            (K[i : i + self.pair_chunk], J[i : i + self.pair_chunk])
            for i in range(0, len(K), self.pair_chunk)
        ]

        mixed = self.precision in ("mixed", "gpu")
        on_gpu = self.precision == "gpu"
        if on_gpu:
            from jax.experimental import io_callback

            from . import lu_gpu

            h_shape = jax.ShapeDtypeStruct((), jnp.int64)

        def refined_solve(lu, Phi, t, rhs, trans):
            if on_gpu:

                def lo(Z):
                    X32 = jax.pure_callback(
                        lambda h, z: lu_gpu.solve(h, z, trans),
                        jax.ShapeDtypeStruct(Z.shape, jnp.complex64),
                        lu,
                        Z.astype(jnp.complex64),
                    )
                    return X32.astype(complex)

            else:
                lo = lambda Z: jax.scipy.linalg.lu_solve(lu, Z.astype(jnp.complex64), trans=trans).astype(
                    complex
                )
            X = lo(rhs)
            body = lambda _, Z: Z + lo(rhs - self._apply(Phi, t, Z, trans))
            return jax.lax.fori_loop(0, self.n_refine, body, X)

        def solve_fwd(pos, q, kappa, t):
            Phi = self._fields(pos, q, kappa)
            if on_gpu:
                # Assemble in-place outside XLA so no multi-copy n^2 buffer enters the JIT graph
                lu = io_callback(self._factor_gpu_from_fields, h_shape, Phi, t, ordered=True)
                X = refined_solve(lu, Phi, t, self.B, 0)
            elif mixed:
                lu = jax.scipy.linalg.lu_factor(self._assemble(Phi, t, jnp.complex64))
                X = refined_solve(lu, Phi, t, self.B, 0)
            else:
                lu = jax.scipy.linalg.lu_factor(self._assemble(Phi, t))
                X = jax.scipy.linalg.lu_solve(lu, self.B)
            return X, (lu, X, pos, q, kappa, t)

        @jax.custom_vjp
        def ms_solve(pos, q, kappa, t):
            if on_gpu:
                Phi = self._fields(pos, q, kappa)
                lu = io_callback(self._factor_gpu_from_fields, h_shape, Phi, t, ordered=True)
                X = refined_solve(lu, Phi, t, self.B, 0)
                if auto_free_gpu:
                    io_callback(lambda h, _x: lu_gpu.free(h), None, lu, X, ordered=True)
                return X
            return solve_fwd(pos, q, kappa, t)[0]

        def bwd(res, Xbar):
            lu, X, pos, q, kappa, t = res
            Phi = self._fields(pos, q, kappa)
            if mixed:
                Lam = refined_solve(lu, Phi, t, Xbar, 1)
                if on_gpu and auto_free_gpu:
                    io_callback(lambda h, _lam: lu_gpu.free(h), None, lu, Lam, ordered=True)
            else:
                Lam = jax.scipy.linalg.lu_solve(lu, Xbar, trans=1)
            # Exact dL/dt_k = sum_c Lam_{kc} (GX)_{kc} avoids 0/0 singularity at Ramsauer zeros t_k = 0
            GX = self._apply_G(Phi, X)
            tbar = jnp.sum(Lam * GX, axis=1)
            LamP = self._pad(t[:, None] * Lam)
            XP = self._pad(X)
            Phibar = []
            for k_, j_ in chunks:
                Gb = jnp.einsum("pac,pbc->pab", LamP[k_], XP[j_]).reshape(len(k_), -1)
                Pb = jnp.zeros((len(k_), (self.Lc + 1) ** 2), complex)
                for cols, C, ab in self.blocks:
                    Pb = Pb.at[:, cols].add(Gb[:, ab] @ C.T)
                Phibar.append(Pb)
            Phibar = jnp.concatenate(Phibar, axis=0)
            _, vjp_fields = jax.vjp(self._fields, pos, q, kappa)
            pos_bar, q_bar, k_bar = vjp_fields(Phibar)
            return pos_bar, q_bar, k_bar, tbar

        ms_solve.defvjp(solve_fwd, bwd)
        return ms_solve

    def _coupling_blocks(self):
        lmax, Lc = self.lmax_g, self.Lc
        c = gaunt_table(lmax, lmax, Lc)
        _, m = lm_arrays(lmax)
        Mab = (m[None, :] - m[:, None]).ravel()
        ia, ib = np.divmod(np.arange(self.nbm * self.nbm), self.nbm)
        self.blocks, self._blocks_np, perm = [], [], []
        for M in range(-2 * lmax, 2 * lmax + 1):
            ab = np.nonzero(Mab == M)[0]
            Ls = np.arange(abs(M), Lc + 1)
            C = (4 * np.pi * 1j * (1j**Ls))[:, None] * c[ia[ab], ib[ab]][:, Ls].T
            keep = np.any(C != 0, axis=1)
            c_idx = lm_index(Ls[keep], M)
            C_keep = C[keep]
            self.blocks.append((jnp.asarray(c_idx), jnp.asarray(C_keep), jnp.asarray(ab)))
            self._blocks_np.append((c_idx, C_keep, ab))
            perm.append(ab)
        self._unperm_np = np.argsort(np.concatenate(perm))
        self.unperm = jnp.asarray(self._unperm_np)

    def _Lof(self):
        L = np.concatenate([np.full(2 * l + 1, l) for l in range(self.Lc + 1)])
        return jnp.asarray(L)

    def _weights(self, p):
        s = self.s
        pos = p["pos"]
        d = p.get("dirs", self.dirs)
        dz = jnp.maximum(d[:, 2], 1e-6)
        k = p["q"] + 1j * p["kappa"]
        n_dir = d.shape[0]
        gamma = p.get("gamma", s.gamma)
        att = jnp.where(
            gamma != 0.0,
            jnp.exp(-(s.z_top - pos[None, :, 2]) * gamma / dz[:, None]),
            jnp.ones((n_dir, self.N), dtype=pos.dtype),
        )
        rel = pos - pos[0]
        phase = jnp.exp(-1j * k * (d @ rel.T))
        w = att * phase
        if self.use_dw or ("U" in p):
            k2 = p["q"] ** 2 + p["kappa"] ** 2
            w = w * dw_factor_jax(d, pos, 0, k2, p["U"], surface=self.surface, rsj=s.rsj)
        return w.at[:, 0].set(att[:, 0])

    def amplitudes(self, p, mode=None):
        mode = self.mode if mode is None else mode
        t = (p["t_re"] + 1j * p["t_im"])[self.atom_row, self.l_row]
        if mode == "adjoint":
            X = self._ms_solve(p["pos"], p["q"], p["kappa"], t)
        elif mode == "adjoint_nofree":
            X = self._ms_solve_nofree(p["pos"], p["q"], p["kappa"], t)
        else:
            X = jnp.linalg.solve(self._operator(p), self.B)
        w = self._weights(p)
        Yd = self.Yd
        if "dirs" in p:
            Yd = ylm_jax(self.lmax_g, p["dirs"])
        n_dir = Yd.shape[0]
        Dv = (w[:, :, None] * Yd[:, None, :]).reshape(n_dir, -1)[:, self.valid]
        from ..observables.ped import _emitter_factor_jax

        t_abs = _emitter_factor_jax((p["t_re"][0] + 1j * p["t_im"][0])[self.lcol], self.rad_convention)
        Acoef = (Dv @ X) * t_abs[None, :]
        Mdip = p.get("Mdip", self.Mdip)
        f = jnp.einsum("demc,dc->dem", Mdip, Acoef)
        Adir = Yd[:, self.cols] * w[:, :1] * t_abs[None, :]
        fdir = jnp.einsum("demc,dc->dem", Mdip, Adir)
        return f, fdir

    def intensities(self, p, mode=None):
        f, fdir = self.amplitudes(p, mode)
        return jnp.sum(jnp.abs(f) ** 2, axis=(1, 2)), jnp.sum(jnp.abs(fdir) ** 2, axis=(1, 2))

    def forward(self, p=None):
        p = self.params() if p is None else p
        I, Id = self._intens(p)
        return np.asarray(I), np.asarray(Id)

    def value_and_grad(self, loss, argnames=("pos", "q", "kappa", "U"), mode=None):
        def f(sub, rest):
            p = dict(rest, **sub)
            I, Id = self.intensities(p, mode)
            return loss(I, Id, p)

        vg = jax.jit(jax.value_and_grad(f))

        def run(p):
            sub = {k: p[k] for k in argnames}
            rest = {k: v for k, v in p.items() if k not in argnames}
            return vg(sub, rest)

        return run

    def jacobian(self, wrt="pos", chunk=8, which=0):
        use_mode = "adjoint_nofree" if self.precision == "gpu" else "adjoint"

        def fI(x, rest):
            return self.intensities(dict(rest, **{wrt: x}), use_mode)[which]

        @jax.jit
        def rows(x, rest, cot):
            _, vjp = jax.vjp(lambda y: fI(y, rest), x)
            return jax.vmap(lambda c: vjp(c)[0])(cot)

        def run(p):
            x = p[wrt]
            rest = {k: v for k, v in p.items() if k != wrt}
            D = int(p["dirs"].shape[0]) if "dirs" in p else len(self.s.dirs)
            out = []
            eye = jnp.eye(D)
            try:
                for s0 in range(0, D, chunk):
                    cot = eye[s0 : s0 + chunk]
                    if cot.shape[0] < chunk:
                        cot = jnp.concatenate([cot, jnp.zeros((chunk - cot.shape[0], D))])
                    out.append(np.asarray(rows(x, rest, cot))[: min(chunk, D - s0)])
            finally:
                if self.precision == "gpu":
                    from . import lu_gpu

                    lu_gpu.free_all()
            return np.concatenate(out)

        return run

    def jacobian_fwd(self, wrt="pos", chunk=6, which=(0, 1)):
        def run(p):
            x = p[wrt]
            rest = {k: v for k, v in p.items() if k != wrt}
            _, lin = jax.linearize(lambda y: self.intensities(dict(rest, **{wrt: y}), "ad"), x)
            lin_v = jax.jit(jax.vmap(lin))
            npar = int(np.prod(x.shape))
            basis = np.eye(npar).reshape((npar,) + tuple(x.shape))
            outs = [[] for _ in which]
            for s0 in range(0, npar, chunk):
                tv = jnp.asarray(basis[s0 : s0 + chunk])
                if tv.shape[0] < chunk:
                    tv = jnp.concatenate([tv, jnp.zeros((chunk - tv.shape[0],) + tuple(x.shape))])
                res = lin_v(tv)
                for i, w in enumerate(which):
                    outs[i].append(np.asarray(res[w])[: min(chunk, npar - s0)])
            return [np.concatenate(o).T.reshape((-1,) + tuple(x.shape)) for o in outs]

        return run
