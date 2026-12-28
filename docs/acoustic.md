# Beyond Photoelectron Diffraction: 3D Acoustic Metamaterials

Between atoms, a quantum photoelectron obeys the scalar Helmholtz equation:

$$
(\nabla^2 + k^2)\psi(\mathbf{r}) = 0.
$$

Between solid spheres in air, an acoustic pressure wave obeys the **exact same equation**:

$$
(\nabla^2 + k^2)p(\mathbf{r}) = 0.
$$

Because JAXspec's free-space propagator $\mathbf{G}_0(k\mathbf{R})$ depends only on the dimensionless product $kR$, replacing atomic phase shifts with analytical Mie scattering coefficients $t_\ell$ turns JAXspec directly into a **differentiable 3D acoustic multiple-scattering and metamaterial inverse-design engine**—with no changes to the linear algebra or reverse-mode gradients.

| Quantity | Photoelectron Diffraction (PED) | 3D-Printed Acoustic Array (`40 kHz`) |
| :--- | :--- | :--- |
| **Wave & units** | Electron $\psi(\mathbf{r})$, $\lambda \approx 0.6\text{ \AA}$ | Sound pressure $p(\mathbf{r})$, $\lambda = 8.58\text{ mm}$ |
| **Source at origin** | Core-level emitter ($\ell_i \to \ell_i \pm 1$) | Point monopole transducer ($\ell = 0$) |
| **Scatterer $t_\ell$** | Radial Schrödinger/SR solver in $V(r)$ | Analytical Mie formula `rigid_sphere_tmatrix(ka, lmax)` |
| **Inverse design** | Optimize atomic coordinates $\mathbf{R}_j$ | Optimize 3D-printable sphere positions $\mathbf{R}_j$ |

## Minimal Example

```python
import jax
import jax.numpy as jnp
import numpy as np
from jaxspec.observables.acoustic import (
    AcousticArray,
    rigid_sphere_tmatrix,
    unit_hemisphere_grid,
)

jax.config.update("jax_enable_x64", True)

# Real 40 kHz ultrasound in air with 10 mm solid PLA spheres (radius = 5 mm)
k_mm = 2 * np.pi * 40e3 / 343.0 * 1e-3
t_l = rigid_sphere_tmatrix(ka=k_mm * 5.0, lmax=6)
dirs, _, _ = unit_hemisphere_grid(n_theta=20, n_phi=40)

model = AcousticArray(n_spheres=12, k=k_mm, t_l=t_l, dirs=dirs)

# Differentiable far-field intensity normalized to a bare monopole (1 / 4pi)
def objective(pos_mm):
    I_rel = model.intensity_ratio_jax(pos_mm)
    return -jnp.mean(I_rel)

val_and_grad = model.value_and_grad(objective)
```

Run the full worked beamformer optimization example:

```bash
python examples/05_acoustic_3dprint_beamformer.py
```

## Benchtop Validation Against Elastic-Solid Acoustics

![12-sphere 3D-printed 40 kHz PLA acoustic beamformer inverse design](assets/acoustic_3dprint_invdesign.png)

Using `AcousticArray` to focus an omnidirectional `40 kHz` transducer into an off-axis beam at $(\theta = 35^\circ, \phi = 30^\circ)$ with 12 solid PLA spheres ($\varnothing 10\text{ mm}$, minimum surface gap $2.50\text{ mm}$) raises the target-cone gain from **`+0.41 dB` → `+4.98 dB`** (peak **`+8.06 dB`**, $6.40\times$ bare monopole) in fewer than 15 L-BFGS-B iterations.

Independently simulating the optimized coordinates with **elastic solid-PLA boundary conditions** ($\rho = 1240\text{ kg/m}^3$, $c_L = 2200\text{ m/s}$, $c_T = 1100\text{ m/s}$) in air ($\rho = 1.225\text{ kg/m}^3$, $c = 343\text{ m/s}$) at higher angular order ($\ell_{\max} = 8$) via [`acoustotreams`](https://pypi.org/project/acoustotreams/) matches JAXspec ($\ell_{\max} = 6$) across all 2,664 upper-hemisphere directions to:

- **Correlation:** $1 - r = 5.0 \times 10^{-7}$
- **Relative $L_2$ difference:** $4.99 \times 10^{-4}$ ($0.05\%$)
- **Cone gain:** `+4.98 dB` (both solvers), peak `+8.06 dB`

*(Note: when fabricating a physical prototype with thin printed support pins and mounting rings, the support structure introduces minor additional scattering not modeled in the floating-sphere simulation.)*

## 1-to-1 Quantum `Cu (10 eV)` ↔ `500 kHz` Water-Tank Acoustic Analog

![Shared 32-site 3D cluster morphing across Quantum Cu 1s PED (10 eV) and 500 kHz water-tank acoustics](assets/cu10_vs_acoustic_dipole_fsw.gif)

Because rigid PLA spheres in air are purely repulsive ($s$-wave dominated), mimicking an attractive quantum atomic potential well ($p/d$-wave scattering) uses **penetrable soft spheres in water** (`penetrable_sphere_tmatrix`, `c_s = 1410 m/s`, `rho_s = 613 kg/m^3`, `ka = 2.63`). Keeping the dimensionless product $k\mathbf{R}$ identical (`5 Å` in `Cu` ↔ `3.8 mm` in `500 kHz` water), one single 32-scatterer 3D cluster draws the same **Frown → Smile → Wink** across all 20 morph frames in both `Cu 1s` photoemission (`10 eV`, $\theta_{\mathrm{light}} = 75^\circ$, $\lambda_{\mathrm{IMFP}} = 20\text{ \AA}$) and the attenuated `500 kHz` water tank (`r = +0.9961` to `+0.9969`, `max rel. L2 = 4.83%`). Run the standalone demo with:

```bash
python examples/06_quantum_acoustic_analog.py
```

## API Summary

- `rigid_sphere_tmatrix(ka, lmax)` — Neumann hard-sphere Mie $t_\ell$ in JAXspec MST convention ($\operatorname{Im} t_\ell = |t_\ell|^2$).
- `penetrable_sphere_tmatrix(ka, k_in_a, rho_ratio, lmax)` — Exact fluid-sphere Mie $t_\ell$ for tunable density/sound-speed contrast.
- `unit_hemisphere_grid(n_theta, n_phi, theta_min_deg, theta_max_deg)` — Upper-hemisphere direction grid helper.
- `AcousticArray(n_spheres, k, t_l, dirs, damping="complex")` — JIT-compiled differentiable solver exposing `.intensity()`, `.intensity_ratio()`, `.intensity_jax()`, `.intensity_ratio_jax()`, `.value_and_grad()`, and `.clearances()`.
