# Physics & Formalism

JAXspec solves the finite-cluster full multiple-scattering problem in the complex angular-momentum basis $L = (\ell, m)$ with Condon–Shortley spherical harmonics $Y_L(\hat{\mathbf{r}})$.

## Multiple-Scattering Linear System

For $N_{\mathrm{at}}$ atoms at positions $\mathbf{R}_j$ (absorber at $j = 0$) with single-site scattering matrices $\mathbf{T}_j = \mathrm{diag}(t_{j,\ell})$ and free-electron propagator $\mathbf{G}_0(\tilde{k})$ at complex wave number $\tilde{k} = q + \mathrm{i}\kappa$:

\[
(\mathbf{I} - \mathbf{T}\mathbf{G}_0)\mathbf{X} = \mathbf{B},
\]

where $\mathbf{B}$ collects the dipole-allowed outgoing photoelectron final-state channels $c = (\ell_c, m_c)$ at the emitter. Photoemission intensities across all detector directions $\hat{\mathbf{k}}$, light polarizations, and initial core-state magnetic quantum numbers factor linearly through the $n_c$ absorber columns of $\mathbf{X}$.

## Exact Reverse-Mode Adjoints & Reciprocity

For any real scalar objective $\mathcal{L}(I(\theta))$, differentiating $(\mathbf{I} - \mathbf{T}\mathbf{G}_0)\mathbf{X} = \mathbf{B}$ yields the adjoint equation:

\[
(\mathbf{I} - \mathbf{T}\mathbf{G}_0)^{\mathsf{T}} \bm{\Lambda} = \mathbf{Q},
\]

where $\mathbf{Q}$ weights the intensity residuals across all detector directions and channels. Thus exact reverse-mode Wirtinger gradients with respect to all coordinates $\mathbf{R}_j$, wave-number components $(q, \kappa)$, mean-square thermal displacements $\langle u_j^2 \rangle$, and single-site elements $t_{j,\ell}$ require one adjoint solve with $n_c$ right-hand sides reusing the forward factorization.

Using the exact complex-argument outgoing spherical Hankel propagator $h_\ell^{(+)}(\tilde{k}r)$ together with the Cartesian ladder gradient identity eliminates the polar-axis ($1/\sin\theta$) derivative singularity along crystal bonds aligned with $\hat{\mathbf{z}}$.

## Muffin-Tin Potential & Radial Phases

- **Potential construction:** Self-consistent atomic LDA densities (`atomic_functions`) combined via the overlapping-atom Mattheiss prescription (`build_cluster`) with Norman sphere radii.
- **Exchange–correlation:** Excited-state Hedin–Lundqvist optical self-energy (`xc="hl"`) and static von Barth–Hedin exchange–correlation (`xc="vbh"`).
- **Muffin-tin zero:** Interstitial averaging (`interstitial_energy`) with continuous zero alignment (`mt_zero="continuous"`) and boundary-step diagnostics (`check_mt_step`).
- **Radial phase shifts:** Schrödinger (`relativistic=False`) and Koelling–Harmon scalar-relativistic (`relativistic=True`) integrators (`phase_shifts`).
- **Dipole elements:** Pole-free principal-branch emitter factor $\exp(\mathrm{i}\delta_{\ell_c}) = \sqrt{1 + 2\mathrm{i}t_{\ell_c}}$ (`rad_convention="exact"`) avoiding division by $\sin\delta_{\ell_c}$ near Ramsauer–Townsend nodes.

## Observables, Geometry & Regularization

- **Surface cluster cut:** `from_ase(..., shape="hemisphere", z_surf=...)` extracts a flat-top surface hemisphere ($z \le z_{\mathrm{surf}}$, $\|\mathbf{r} - (x_e, y_e, z_{\mathrm{surf}})\| \le R$) centered under the emitter axis, with `shape="sphere"` available for bulk-centered cuts.
- **Snell refraction:** Differentiable surface refraction and transmission Jacobian (`snell_refract_jax`).
- **Angular broadening:** Flux-preserving great-circle Gaussian convolution (`gaussian_angular_broaden`).
- **Symmetry averaging:** Point-group operators for $C_{3v}$, $C_{4v}$, and $C_{6v}$ (`c3v_ops`, `c4v_ops`, `c6v_ops`, `sym_c3v_jax`, `sym_c4v_jax`).
- **Steric prior:** Translation- and $\mathrm{SO}(3)$-invariant harmonic bond-length plus per-atom repulsive clash penalty (`pair_distance_prior`).
- **Uncertainty quantification:** Fisher information matrix $\mathbf{F} = \mathbf{J}^{\mathsf{T}}\mathbf{W}\mathbf{J}$, Gauss–Newton covariance, Cramér–Rao bounds (`cramer_rao_bounds`), and eigenspectrum analysis (`fisher_eigenspectrum`).
