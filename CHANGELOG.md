# Changelog

All notable technical changes to **JAXspec** are documented in this file.

## [0.4.6] - 2026-12-25

### Fixed
- `jaxspec.io.from_ase` now defaults to `shape="hemisphere"`, centering the hemispherical cut on the surface plane directly above the emitter (`z <= z_surf`, `||r - (x_e, y_e, z_surf)|| <= R`) so surface PED/XPD/PhD clusters always present a wide flat crystal surface facing the detector over a curved substrate bowl (`shape="sphere"` retained for bulk).
- Updated `tests/test_sprint1.py` with automated flat-top hemisphere invariant assertions.
- Rebuilt `notebooks/01_jaxspec_complete_guide.ipynb`, `docs/assets/example_forward_inverse.png`, `examples/01_forward_4solvers.py`, `examples/02_inverse_ad_fit.py`, `docs/quickstart.md`, and `README.md` with the 42-atom flat-top `Cu(001)` hemisphere (`16 -> 13 -> 12 -> 1` atoms).

## [0.4.5] - 2026-12-25

### Added
- Built-in pure-NumPy studio ray-tracer (`jaxspec.viz.structure`: `plot_cluster_3d`, `raytrace_cluster`, `ELEMENT_MATERIALS`) with Blinn–Phong metallic/satin shading, two-tone split-cylinder bonds, ambient occlusion, soft studio drop shadows, 3D cone arrows, ghost wireframe spheres, and crystallographic `a/b/c` triads.
- Executed, beginner-friendly Jupyter tutorial (`notebooks/01_jaxspec_complete_guide.ipynb`) with plain-language theory notes, symbol guides, 3D cluster visuals, step-by-step plots, and PEP 508 Google Colab auto-installation.
- MkDocs Material + MathJax documentation site deployed via GitHub Pages (`https://medmo13.github.io/JAXspec/`) including a reproducible `Benchmarks` page with 4-solver parity and scaling results.
- Repository community templates (`.github/ISSUE_TEMPLATE/`, `.github/PULL_REQUEST_TEMPLATE.md`), `ROADMAP.md`, animated hero banner, and front-page inverse-design Cu(001) frown-to-smile-to-wink animation.
- Automated unit tests for 3D cluster visualization (`tests/test_viz_structure.py`).

### Changed
- Standardized Google Colab and pip installation instructions to PEP 508 direct URL syntax (`jaxspec[ase,plot] @ git+https://github.com/medmo13/JAXspec.git`).
- Added `pillow>=10.0` to the optional `plot` dependency group in `pyproject.toml`.

## [0.4.4] - 2026-12-25

### Added
- Exact absorber-block reverse-mode Wirtinger adjoint across atomic coordinates, complex wave-number components $(q, \kappa)$, mean-square thermal displacements, and single-site scattering elements.
- Pole-free Cartesian ladder recurrence for spherical Hankel propagator gradients, eliminating the spherical-polar $1/\sin\theta$ singularity along surface-normal axes.
- Standalone muffin-tin potential and radial scattering engine: atomic LDA, Mattheiss superposition with Norman radii, Hedin–Lundqvist optical self-energy (`xc="hl"`), static von Barth–Hedin potential (`xc="vbh"`), continuous muffin-tin zero (`mt_zero="continuous"`), Koelling–Harmon scalar-relativistic radial integrator (`relativistic=True`), and pole-free principal-branch radial dipole elements.
- Unified four-solver architecture (`lu`, `gpu_lu`, `gmres`, `gmres_gpu`) with chunked Rehr–Albers separable pair streaming and gradient checkpointing up to matrix dimension $n = 49{,}005$.
- Differentiable Snell surface refraction (`snell_refract_jax`), great-circle Gaussian analyzer angular broadening (`gaussian_angular_broaden`), crystallographic $C_{3v}$ / $C_{4v}$ domain symmetrization, $\mathrm{SO}(3)$-invariant pair-distance regularization (`pair_distance_prior`), and Poisson Fisher eigenspectrum analysis (`fisher_eigenspectrum`).
- Multi-energy photoelectron diffraction interface (`UnifiedPhD`, `PhDModel`), runnable `examples/01..04`, and automated CPU/GPU verification suite.
