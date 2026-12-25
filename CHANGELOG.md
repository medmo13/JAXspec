# Changelog

All notable technical changes to **JAXspec** are documented in this file.

## [0.4.4] - 2026-12-25

### Added
- Exact absorber-block reverse-mode Wirtinger adjoint across atomic coordinates, complex wave-number components $(q, \kappa)$, mean-square thermal displacements, and single-site scattering elements.
- Pole-free Cartesian ladder recurrence for spherical Hankel propagator gradients, eliminating the spherical-polar $1/\sin\theta$ singularity along surface-normal axes.
- Standalone muffin-tin potential and radial scattering engine: atomic LDA, Mattheiss superposition with Norman radii, Hedin–Lundqvist optical self-energy (`xc="hl"`), static von Barth–Hedin potential (`xc="vbh"`), continuous muffin-tin zero (`mt_zero="continuous"`), Koelling–Harmon scalar-relativistic radial integrator (`relativistic=True`), and pole-free principal-branch radial dipole elements.
- Unified four-solver architecture (`lu`, `gpu_lu`, `gmres`, `gmres_gpu`) with chunked Rehr–Albers separable pair streaming and gradient checkpointing up to matrix dimension $n = 49{,}005$.
- Differentiable Snell surface refraction (`snell_refract_jax`), great-circle Gaussian analyzer angular broadening (`gaussian_angular_broaden`), crystallographic $C_{3v}$ / $C_{4v}$ domain symmetrization, $\mathrm{SO}(3)$-invariant pair-distance regularization (`pair_distance_prior`), and Poisson Fisher eigenspectrum analysis (`fisher_eigenspectrum`).
- Multi-energy photoelectron diffraction interface (`UnifiedPhD`, `PhDModel`), runnable `examples/01..04`, and 74-test automated CPU/GPU verification suite.
