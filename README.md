<p align="center">
  <img src="docs/assets/jaxspec_banner.gif" alt="JAXspec Animated Banner" width="100%"/>
</p>

<p align="center">
  <a href="https://github.com/medmo13/JAXspec/actions/workflows/ci.yml"><img src="https://github.com/medmo13/JAXspec/actions/workflows/ci.yml/badge.svg" alt="CI"/></a>
  <a href="https://github.com/medmo13/JAXspec/actions/workflows/docs.yml"><img src="https://img.shields.io/badge/docs-GitHub%20Pages-0ea5e9.svg" alt="Docs"/></a>
  <a href="https://colab.research.google.com/github/medmo13/JAXspec/blob/main/notebooks/01_jaxspec_complete_guide.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a>
  <a href="https://github.com/medmo13/JAXspec/releases/tag/v0.4.6"><img src="https://img.shields.io/badge/release-v0.4.6-0ea5e9.svg" alt="Release v0.4.6"/></a>
  <a href="https://doi.org/10.5281/zenodo.25638943"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.25638943.svg" alt="DOI"/></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-10b981.svg" alt="License: MIT"/></a>
  <img src="https://img.shields.io/badge/python-3.11%2B-3b82f6.svg" alt="Python 3.11+"/>
  <img src="https://img.shields.io/badge/backend-JAX%20%7C%20CUDA%2012-f97316.svg" alt="JAX | CUDA 12"/>
</p>

<p align="center">
  <a href="https://medmo13.github.io/JAXspec/">Documentation</a> ·
  <a href="notebooks/01_jaxspec_complete_guide.ipynb">Beginner Notebook</a> ·
  <a href="#visual-example">Example</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#key-capabilities">Capabilities</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#verification">Verification</a> ·
  <a href="#citation">Citation</a>
</p>

---

<p align="center">
  <img src="docs/assets/jaxspec_smiley_wink.gif" alt="Inverse-designed 3D Cu cluster morphing from frown to smile to wink in full multiple-scattering PED" width="90%"/>
</p>

<p align="center">
  <em>Inverse-designed 3D Cu cluster sculpted by exact reverse-mode multiple-scattering gradients: the hemispherical Cu 1s photoelectron diffraction pattern morphs continuously from frown to smile to wink as the atomic coordinates move.</em>
</p>

---

## Overview

**JAXspec** is an open-source Python/JAX framework for forward simulation, pre-experiment statistical design, and gradient-based three-dimensional structural inversion in angle-scanned core-level photoelectron diffraction (PED/XPD) and energy-scanned photoelectron diffraction (PhD). Because photoemission amplitudes across all detector directions, light polarizations, and initial core-state magnetic quantum numbers factor linearly through the dipole-allowed absorber columns of the inverse multiple-scattering operator $(\mathbf{I} - \mathbf{T}\mathbf{G}_0)^{-1}$, JAXspec evaluates exact reverse-mode Wirtinger derivatives with respect to all atomic positions, complex wave-number components, mean-square thermal displacements, and single-site scattering elements using one adjoint solve reusing the forward factorization.

The library couples a self-contained muffin-tin scattering engine—overlapping-atom Mattheiss potentials, Norman sphere radii, excited-state Hedin–Lundqvist optical self-energies, static von Barth–Hedin exchange–correlation, Schrödinger and Koelling–Harmon scalar-relativistic radial integrators, and pole-free principal-branch radial dipole elements—to four interchangeable CPU and CUDA linear solvers scaling up to matrix dimension $n = 49{,}005$ on a 4 GB GPU.

---

## Visual Example

<p align="center">
  <img src="docs/assets/example_forward_inverse.png" alt="JAXspec Forward and Reverse-Mode Example" width="100%"/>
</p>

*Live output produced by [`notebooks/01_jaxspec_complete_guide.ipynb`](notebooks/01_jaxspec_complete_guide.ipynb) on a subsurface `Cu(001)` cluster at 200 eV: **(a)** forward hemispherical stereogram ($r = \tan(\theta/2)$), **(b)** exact adjoint sensitivity map $\partial(I/I_{\max})/\partial z_{\mathrm{top}}$, and **(c)** reverse-mode L-BFGS-B recovery of a displaced surface interlayer spacing with its Gauss–Newton Cramér–Rao $\pm 1\sigma$ interval.*

---

## Key Capabilities

| Module | Physical & Numerical Features |
| :--- | :--- |
| **`jaxspec.physics`** | Self-consistent atomic LDA; Mattheiss overlapping-atom muffin-tin potential with Norman radii; Hedin–Lundqvist (`xc="hl"`) and von Barth–Hedin (`xc="vbh"`) potentials; continuous muffin-tin zero (`mt_zero="continuous"`) and boundary-step diagnostics; Schrödinger and Koelling–Harmon scalar-relativistic radial solvers (`relativistic=True`); pole-free principal-branch dipole integrals; complex-argument spherical Hankel propagator $h_\ell^{(+)}(\tilde{k}r)$ with pole-free Cartesian ladder gradients; smooth surface-enhanced Debye–Waller damping. |
| **`jaxspec.algorithms`** | Unified `UnifiedPED` / `make_solver` interface over dense double/mixed-precision CPU LU (`lu`), mixed-precision CUDA cuSOLVER LU with on-device factor reuse (`gpu_lu`), and chunked matrix-free Rehr–Albers separable GMRES on CPU (`gmres`) and GPU (`gmres_gpu`) with gradient checkpointing. |
| **`jaxspec.observables`** | Angle-scanned `PEDModel` (including `movable_cluster_geometry` for differentiable coordinate updates) and multi-energy `UnifiedPhD` / `PhDModel`; differentiable Snell surface refraction (`snell_refract_jax`); crystallographic $C_{3v}$ / $C_{4v}$ / $C_{6v}$ domain averaging; great-circle Gaussian analyzer angular broadening (`gaussian_angular_broaden`). |
| **`jaxspec.inverse`** | Quadratic intensity and modulation reliability factors (`r_factor`), Poisson negative log-likelihood (`poisson_nll`), $\mathrm{SO}(3)$-invariant pair-distance and steric regularization (`pair_distance_prior`), L-BFGS-B and Levenberg–Marquardt refinement, Gauss–Newton covariance, Cramér–Rao bounds, and Poisson Fisher eigenspectrum analysis (`fisher_eigenspectrum`). |
| **`jaxspec.io` & `viz`** | ASE structure builder (`from_ase`), external reference-code readers/exporters (`MsSpec`, `EDAC`), stereographic projections ($r = \tan(\theta/2)$), residual maps, and polar/azimuthal scan plots. |

---

## Interactive Beginner Notebook

New users can step through installation, standalone scattering physics, forward simulations, exact adjoint sensitivity maps, reverse-mode structural inversion, Fisher bounds, and `UnifiedPhD` without leaving the browser:

- **Executed notebook:** [`notebooks/01_jaxspec_complete_guide.ipynb`](notebooks/01_jaxspec_complete_guide.ipynb)
- **One-click cloud run:** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/medmo13/JAXspec/blob/main/notebooks/01_jaxspec_complete_guide.ipynb)

---

## Solver Architecture

| Solver | Linear Algebra & Adjoint | Precision | Device | Primary Regime |
| :--- | :--- | :--- | :--- | :--- |
| `lu` | Direct LU + custom Wirtinger VJP | FP64 / mixed FP32+FP64 | CPU | Reference oracle ($n \lesssim 8{,}000$), CI, gradient verification |
| `gpu_lu` | cuSOLVER LU + host FP64 iterative refinement | FP32 factor + FP64 refine | CUDA (`libdmsgpu.so`) | Fast dense forward + adjoint solves ($n \lesssim 18{,}000$) |
| `gmres` | Matrix-free Rehr–Albers RTR–GMRES | FP64 | CPU | Low-memory workstations without CUDA |
| `gmres_gpu` | Chunked matrix-free Rehr–Albers RTR–GMRES | FP64 | CUDA (JAX) | Large clusters ($n > 18{,}000$ up to $n = 49{,}005$ in $\sim 1.5\text{ GiB}$ host RSS) |

---

## Beyond Photoelectron Diffraction: 3D Acoustic Metamaterials

Because airborne sound waves and free photoelectrons obey the exact same Helmholtz equation $(\nabla^2 + k^2)\psi = 0$, swapping atomic phase shifts for analytical Mie coefficients turns **JAXspec** into a differentiable 3D acoustic beamformer and metamaterial designer (`jaxspec.AcousticArray`). See [`docs/acoustic.md`](https://medmo13.github.io/JAXspec/acoustic/) and [`examples/05_acoustic_3dprint_beamformer.py`](examples/05_acoustic_3dprint_beamformer.py) for a 3D-printable 40 kHz PLA beamformer validated against `acoustotreams` (elastic solid PLA, $\text{rel. } L_2 = 5.0 \times 10^{-4}$).

<p align="center">
  <img src="docs/assets/acoustic_3dprint_invdesign.png" alt="12-sphere 3D-printed 40 kHz PLA acoustic beamformer inverse design" width="96%"/>
</p>

### 1-to-1 Quantum `Cu (10 eV)` ↔ `500 kHz` Water-Tank Acoustic Analog

Matching both the dimensionless product $k\mathbf{R}$ and the single-site partial-wave scattering coefficients $t_\ell$ (via `penetrable_sphere_tmatrix`) maps a 32-scatterer `Cu 1s` cluster (`10 eV`, $\theta_{\mathrm{light}} = 75^\circ$, $\lambda_{\mathrm{IMFP}} = 20\text{ \AA}$) directly onto a scaled `500 kHz` water-tank acoustic array (`r = +0.996–+0.997` across all 20 morph frames, `rel. L2 = 4.1–4.8%`; runnable walkthrough in [`examples/06_quantum_acoustic_analog.py`](examples/06_quantum_acoustic_analog.py)).

<p align="center">
  <img src="docs/assets/cu10_vs_acoustic_dipole_fsw.gif" alt="Shared 32-site 3D cluster morphing across Quantum Cu 1s PED (10 eV) and 500 kHz water-tank acoustics" width="96%"/>
</p>

---

## Benchmarks

<p align="center">
  <img src="docs/assets/benchmarks_4solvers.png" alt="JAXspec 4-solver scaling and parity benchmarks" width="96%"/>
</p>

Steady-state post-JIT timings and parity on standalone `Cu(001)` clusters (200 eV, Mattheiss + Hedin–Lundqvist, Koelling–Harmon scalar-relativistic phases, `NVIDIA RTX A500 4 GB` + CPU; full table in [docs/benchmarks.md](https://medmo13.github.io/JAXspec/benchmarks/)):

| Cluster | Matrix $n$ | Fastest Solver | Forward + Adjoint | Max rel. $\Delta I$ vs. `lu` | Max rel. $\Delta \nabla_{\mathbf{R}}\mathcal{L}$ vs. `lu` |
| :--- | :---: | :--- | :---: | :---: | :---: |
| `18 atoms`, $\ell_{\max}=3$ | 288 | `lu` (CPU) | `0.008 s` | `3.15e-15` (`gmres`) | `3.72e-09` (vs. central FD) |
| `46 atoms`, $\ell_{\max}=4$ | 1,150 | `lu` (CPU) / `gpu_lu` | `0.099 s` / `0.120 s` | `1.69e-14` (`gmres_gpu`) | `3.26e-14` (`gmres_gpu`) |
| `70 atoms`, $\ell_{\max}=5$ | 2,520 | `gpu_lu` (CUDA) | **`0.390 s`** | `8.66e-15` (`gmres_gpu`) | `1.32e-14` (`gmres_gpu`) |

---

## Installation

Install directly from GitHub in seconds (CPU default):

```bash
pip install "jaxspec[ase,plot] @ git+https://github.com/medmo13/JAXspec.git"
```

Or clone for local development and CUDA 12 GPU acceleration:

```bash
git clone https://github.com/medmo13/JAXspec.git
cd JAXspec
python3 -m venv .venv

# CPU installation
.venv/bin/pip install -e ".[ase,plot,test]"

# Optional NVIDIA CUDA 12 GPU support + cuSOLVER shared library for solver="gpu_lu"
.venv/bin/pip install "jax[cuda12]"
make gpu-lib
```

On GPUs with limited video memory (e.g., 4 GB VRAM), disable upfront XLA memory preallocation:

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
```

---

## Quickstart

### Forward Calculation

```python
import jax
import jax.numpy as jnp
import numpy as np
from ase.build import fcc100
from jaxspec import PEDSetup, UnifiedPED, from_ase
from jaxspec.observables.geometry import theta_scan_eps_sets
from jaxspec.physics.phases import tl_from_delta

jax.config.update("jax_enable_x64", True)

slab = fcc100("Cu", size=(7, 7, 6), a=3.615, vacuum=8.0)
z_vals = np.unique(np.round(slab.get_positions()[:, 2], 4))
layer2 = np.where(np.isclose(slab.get_positions()[:, 2], z_vals[-2], atol=0.05))[0]
mid_xy = slab.get_positions()[layer2, :2].mean(axis=0)
i_em = int(layer2[np.argmin(np.linalg.norm(slab.get_positions()[layer2, :2] - mid_xy, axis=1))])
# Flat-top surface hemisphere (z <= z_surf, ||r - (x_e, y_e, z_surf)|| <= 5.6 A; 42 atoms)
clu = from_ase(slab, emitter=i_em, radius=5.6, shape="hemisphere")
t_cu = tl_from_delta([0.45, -0.82, 0.55, 0.18])
dirs, pols = theta_scan_eps_sets(np.linspace(0.0, 60.0, 21), phi_deg=0.0, th_light_deg=-55.0)

setup = PEDSetup(
    pos=clu["pos"],
    lmax=[3] * len(clu["pos"]),
    t=[t_cu] * len(clu["pos"]),
    k=7.0 + 0.08j,
    li=0,
    rad=(0.0, 1.0),
    dirs=dirs,
    pols=pols,
    gamma=0.08,
    z_top=clu["z_top"] + 0.5,
    rad_convention="exact",
)
model = UnifiedPED(setup, solver="lu", damping="complex")
intensity = model.forward()
```

### Reverse-Mode Adjoint Gradients & Inversion

```python
from jaxspec import pair_distance_prior

p0 = model.params()
pos_ref = p0["pos"]

def loss_fn(I, p):
    return 0.5 * jnp.sum((I - intensity) ** 2) + 0.05 * pair_distance_prior(p["pos"], pos_ref)

val, grad = model.value_and_grad(loss_fn, argnames=("pos", "q", "kappa"))(p0)
```

Runnable end-to-end demonstrations are provided in [`examples/`](examples/):

```bash
.venv/bin/python examples/01_forward_4solvers.py
.venv/bin/python examples/02_inverse_ad_fit.py
.venv/bin/python examples/03_real_data_blg_demo.py
.venv/bin/python examples/04_v04_features_demo.py
```

---

## Verification

Run the automated verification suite covering solver parity, complex Wirtinger gradients against central finite differences, Ramsauer-node dipole stability, polar-axis ladder regularity, $\mathrm{SO}(3)$ and point-group symmetries, Koelling–Harmon relativistic limits, and Fisher uncertainty spectra:

```bash
# CPU verification suite
make test-cpu

# Full GPU + CPU verification suite
make test-gpu
```

External public synchrotron dataset provenance and download checks are documented in [`benchmarks/data/SOURCES.md`](benchmarks/data/SOURCES.md) and [`benchmarks/fetch_data.py`](benchmarks/fetch_data.py) (`python benchmarks/fetch_data.py --info`).

---

## Documentation

- **Documentation site (MkDocs Material + MathJax):** [medmo13.github.io/JAXspec](https://medmo13.github.io/JAXspec/)
- **Interactive beginner guide:** [`notebooks/01_jaxspec_complete_guide.ipynb`](notebooks/01_jaxspec_complete_guide.ipynb)
- **Contributing & Roadmap:** [`CONTRIBUTING.md`](CONTRIBUTING.md) · [`ROADMAP.md`](ROADMAP.md) · [`CHANGELOG.md`](CHANGELOG.md)

---

## Citation

If you use **JAXspec** in your research, please cite:

```bibtex
@software{benaissa2026jaxspec,
  author       = {Benaissa, Mohammed},
  title        = {{JAXspec: Adjoint Multiple-Scattering Photoelectron Diffraction and Structural Inversion}},
  version      = {0.4.6},
  year         = {2026},
  doi          = {10.5281/zenodo.25639994},
  url          = {https://github.com/medmo13/JAXspec},
  license      = {MIT}
}
```

---

## License

Released under the [MIT License](LICENSE).
