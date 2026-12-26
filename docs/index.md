<p align="center">
  <img src="assets/jaxspec_banner.gif" alt="JAXspec Animated Banner" width="100%"/>
</p>

# JAXspec

**JAXspec** is an open-source Python/JAX framework for forward simulation, pre-experiment statistical design, and gradient-based three-dimensional structural inversion in angle-scanned photoelectron diffraction (PED/XPD) and energy-scanned photoelectron diffraction (PhD).

<p align="center">
  <img src="assets/jaxspec_smiley_wink.gif" alt="Inverse-designed 3D Cu cluster morphing from frown to smile to wink in full multiple-scattering PED" width="90%"/>
</p>

<p align="center">
  <em>Inverse-designed 3D Cu cluster sculpted by exact reverse-mode multiple-scattering gradients: the hemispherical Cu 1s photoelectron diffraction pattern morphs continuously from frown to smile to wink as the atomic coordinates move.</em>
</p>

## Visual Overview: Forward & Reverse Workflow

![Forward stereogram, adjoint sensitivity, and reverse-mode structural inversion](assets/example_forward_inverse.png)

*(a) Forward hemispherical stereogram for a subsurface Cu(001) emitter at 200 eV ($r = \tan(\theta/2)$). (b) Exact reverse-mode sensitivity $\partial(I/I_{\max})/\partial z_{\mathrm{top}}$ with respect to top-layer spacing. (c) L-BFGS-B structural recovery of a displaced spacing using exact adjoint gradients and a Cramér–Rao $\pm 1\sigma$ interval.*

## Six-Module Architecture

| Module | Role |
| :--- | :--- |
| `jaxspec.physics` | Self-consistent atomic LDA, Mattheiss overlapping-atom potentials, Norman radii, Hedin–Lundqvist / von Barth–Hedin XC, Schrödinger & Koelling–Harmon scalar-relativistic phases, pole-free dipoles, complex-argument propagator, Debye–Waller damping. |
| `jaxspec.algorithms` | Unified `UnifiedPED` interface over CPU LU (`lu`), CUDA cuSOLVER LU (`gpu_lu`), and matrix-free Rehr–Albers GMRES on CPU (`gmres`) and GPU (`gmres_gpu`). |
| `jaxspec.observables` | `PEDSetup`, `PEDModel`, `PhDModel`, `UnifiedPhD`, differentiable Snell refraction, point-group averaging ($C_{3v}, C_{4v}, C_{6v}$), and great-circle Gaussian angular broadening. |
| `jaxspec.inverse` | Modulation and $R$-factor losses, Poisson NLL, $\mathrm{SO}(3)$-invariant pair-distance/steric regularization, L-BFGS-B, Levenberg–Marquardt, Gauss–Newton covariance, Cramér–Rao bounds, and `fisher_eigenspectrum`. |
| `jaxspec.io` | ASE integration (`from_ase` with flat-top surface hemisphere default), external reference readers/exporters (`MsSpec`, `EDAC`), and NPZ/JSON export. |
| `jaxspec.viz` | Stereographic projection maps, signed residual maps, polar/azimuthal scan plots, and ray-traced 3D cluster rendering (`plot_cluster_3d`, `raytrace_cluster`, `ELEMENT_MATERIALS`). |

## Where to Start

- **New to JAXspec?** Open the interactive [Beginner Jupyter Notebook](https://colab.research.google.com/github/medmo13/JAXspec/blob/main/notebooks/01_jaxspec_complete_guide.ipynb) in Google Colab or run it locally from `notebooks/01_jaxspec_complete_guide.ipynb`.
- **Installing locally?** See [Installation](installation.md) for CPU and NVIDIA CUDA 12 setup.
- **Ready to code?** Follow [Quickstart](quickstart.md) for minimal forward and reverse-mode examples.
- **Archival citation:** Release `v0.4.6` — Zenodo DOI [`10.5281/zenodo.25639994`](https://doi.org/10.5281/zenodo.25639994) (concept DOI [`10.5281/zenodo.25638943`](https://doi.org/10.5281/zenodo.25638943)).
