"""Dense multiple-scattering operator A = I - T G (NumPy reference) and exact pair contractions."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from ..physics.angular import gaunt_table, lm_arrays, lm_index, nbasis
from ..physics.propagator import fields


class Basis:
    """Atom offsets of the matrix and the coupling matrix W for the largest lmax."""

    def __init__(self, lmax_atoms):
        self.lmax_atoms = np.asarray(lmax_atoms, int)
        self.nb = (self.lmax_atoms + 1) ** 2
        self.off = np.concatenate([[0], np.cumsum(self.nb)])
        self.n = int(self.off[-1])
        self.lmax = int(self.lmax_atoms.max())
        self.Lc = 2 * self.lmax
        nbm = nbasis(self.lmax)
        c = gaunt_table(self.lmax, self.lmax, self.Lc)
        l, m = lm_arrays(self.lmax)
        ia, ib, iL = np.argwhere(c).T
        M = m[ib] - m[ia]
        col = lm_index(iL, M)
        val = 4 * np.pi * 1j * (1j**iL) * c[ia, ib, iL]
        self.W = sp.csr_matrix((val, (ia * nbm + ib, col)), shape=(nbm * nbm, nbasis(self.Lc)))
        self.WT = self.W.T.tocsr()
        self.nbm = nbm

    def atom_slice(self, j: int) -> slice:
        return slice(self.off[j], self.off[j + 1])


def pair_list(N: int):
    K, J = np.nonzero(~np.eye(N, dtype=bool))
    return K, J


def t_rows(basis: Basis, t_atoms):
    """Diagonal of T over the whole basis: t_l(atom) on every (atom, l, m) row."""
    out = np.empty(basis.n, complex)
    for j, lm in enumerate(basis.lmax_atoms):
        l, _ = lm_arrays(lm)
        out[basis.atom_slice(j)] = np.asarray(t_atoms[j])[l]
    return out


def assemble(
    basis: Basis, pos, k: complex, t_atoms, chunk: int = 256, pair_vectors=None, damping: str = "complex"
):
    """A = I - T G (dense, complex128). pos (N, 3) Angstrom, k complex."""
    N = len(basis.lmax_atoms)
    n = basis.n
    A = np.zeros((n, n), complex)
    tr = t_rows(basis, t_atoms)
    K, J = pair_list(N)
    nbm = basis.nbm
    for s in range(0, len(K), chunk):
        k_, j_ = K[s : s + chunk], J[s : s + chunk]
        R = pos[k_] - pos[j_] if pair_vectors is None else pair_vectors(k_, j_)
        Phi = np.asarray(fields(basis.Lc, R, k.real, k.imag, damping=damping))
        Gb = np.asarray(basis.W @ Phi.T).T.reshape(-1, nbm, nbm)
        for p in range(len(k_)):
            a, b = k_[p], j_[p]
            sa, sb = basis.atom_slice(a), basis.atom_slice(b)
            A[sa, sb] = Gb[p, : basis.nb[a], : basis.nb[b]]
    A *= -tr[:, None]
    A[np.diag_indices(n)] += 1.0
    return A


def _padded(basis: Basis, M):
    N = len(basis.lmax_atoms)
    out = np.zeros((N, basis.nbm, M.shape[1]), M.dtype)
    for j in range(N):
        out[j, : basis.nb[j]] = M[basis.atom_slice(j)]
    return out


def contract_pairs(
    basis: Basis,
    pos,
    k: complex,
    t_atoms,
    Lam,
    X,
    chunk: int = 256,
    want_k: bool = False,
    damping: str = "complex",
):
    """Adjoint contraction of dA with rank-c S = Lam X^T (never materialized)."""
    N = len(basis.lmax_atoms)
    tr = t_rows(basis, t_atoms)
    LamP = _padded(basis, -tr[:, None] * Lam)
    XP = _padded(basis, X)
    K, J = pair_list(N)
    g = np.zeros((N, 3), complex)
    gq = gk = 0.0
    for s in range(0, len(K), chunk):
        k_, j_ = K[s : s + chunk], J[s : s + chunk]
        P = len(k_)
        Sp = np.einsum("pac,pbc->pab", LamP[k_], XP[j_])
        Z = (basis.WT @ Sp.reshape(P, -1).T).T
        R = pos[k_] - pos[j_]
        if want_k:
            _Phi, dPhi, (dq, dkap) = fields(basis.Lc, R, k.real, k.imag, grad=True, dk=True, damping=damping)
            gq += np.sum(Z * dq)
            gk += np.sum(Z * dkap)
        else:
            _Phi, dPhi = fields(basis.Lc, R, k.real, k.imag, grad=True, damping=damping)
        gp = np.einsum("pl,apl->pa", Z, dPhi)
        np.add.at(g, k_, gp)
        np.add.at(g, j_, -gp)
    return (g, (gq, gk)) if want_k else g


def apply_dA_atom(basis: Basis, pos, k: complex, t_atoms, X, j: int):
    """Tangent products (dA/dR_{j,alpha}) X for alpha = x, y, z."""
    N = len(basis.lmax_atoms)
    tr = t_rows(basis, t_atoms)
    nbm = basis.nbm
    others = np.array([i for i in range(N) if i != j])
    out = np.zeros((3,) + X.shape, complex)
    R = pos[j][None, :] - pos[others]
    _, dPhi = fields(basis.Lc, R, k.real, k.imag, grad=True)
    sj = basis.atom_slice(j)
    for a in range(3):
        dG = (basis.W @ dPhi[a].T).T.reshape(-1, nbm, nbm)
        for p, J in enumerate(others):
            out[a, sj] += dG[p, : basis.nb[j], : basis.nb[J]] @ X[basis.atom_slice(J)]
    R = pos[others] - pos[j][None, :]
    _, dPhi = fields(basis.Lc, R, k.real, k.imag, grad=True)
    for a in range(3):
        dG = (basis.W @ dPhi[a].T).T.reshape(-1, nbm, nbm)
        for p, K in enumerate(others):
            out[a, basis.atom_slice(K)] -= dG[p, : basis.nb[K], : basis.nb[j]] @ X[sj]
    out *= -tr[None, :, None]
    return out
