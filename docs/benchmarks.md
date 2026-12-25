# Benchmarks

All measurements below are generated directly from standalone `Cu(001)` clusters (200 eV, Mattheiss + Hedin–Lundqvist potential, Koelling–Harmon scalar-relativistic phases, 13 polar directions) with `float64`/`complex128` arithmetic and `OPENBLAS_NUM_THREADS=4`.

## Four-Solver Scaling & Parity

![JAXspec 4-solver scaling and parity benchmarks](assets/benchmarks_4solvers.png)

*(a) Steady-state forward + reverse-mode adjoint wall time (post-JIT warm-up) across matrix dimension $n = N_{\mathrm{at}}(\ell_{\max}+1)^2$. (b) Maximum relative intensity and position-gradient differences relative to the exact CPU LU oracle (`lu`) at $n = 2{,}520$, alongside the central finite-difference gradient check at $n = 288$.*

| Cluster (`R`, $\ell_{\max}$) | Atoms ($N_{\mathrm{at}}$) | Matrix $n$ | Solver | Forward (s) | Forward + Adjoint (s) | Max rel. $\Delta I$ vs. `lu` | Max rel. $\Delta \nabla_{\mathbf{R}}\mathcal{L}$ vs. `lu` |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| `3.7 Å`, $\ell_{\max}=3$ | 18 | 288 | `lu` (CPU) | 0.004 | 0.008 | — | — |
| `3.7 Å`, $\ell_{\max}=3$ | 18 | 288 | `gpu_lu` (CUDA) | 0.011 | 0.022 | `2.14e-13` | `5.88e-13` |
| `3.7 Å`, $\ell_{\max}=3$ | 18 | 288 | `gmres_gpu` (CUDA) | 0.057 | 0.163 | `4.40e-15` | `9.60e-15` |
| `3.7 Å`, $\ell_{\max}=3$ | 18 | 288 | `gmres` (CPU) | 0.232 | 0.660 | `3.15e-15` | `9.60e-15` |
| `5.2 Å`, $\ell_{\max}=4$ | 46 | 1,150 | `lu` (CPU) | 0.041 | 0.099 | — | — |
| `5.2 Å`, $\ell_{\max}=4$ | 46 | 1,150 | `gpu_lu` (CUDA) | 0.048 | 0.120 | `2.68e-13` | `1.10e-12` |
| `5.2 Å`, $\ell_{\max}=4$ | 46 | 1,150 | `gmres_gpu` (CUDA) | 0.471 | 1.527 | `1.69e-14` | `3.26e-14` |
| `5.2 Å`, $\ell_{\max}=4$ | 46 | 1,150 | `gmres` (CPU) | 0.951 | 2.837 | `1.76e-14` | `3.50e-14` |
| `6.4 Å`, $\ell_{\max}=5$ | 70 | 2,520 | `gpu_lu` (CUDA) | 0.164 | **0.390** | `1.79e-13` | `3.38e-12` |
| `6.4 Å`, $\ell_{\max}=5$ | 70 | 2,520 | `lu` (CPU) | 0.275 | 0.565 | — | — |
| `6.4 Å`, $\ell_{\max}=5$ | 70 | 2,520 | `gmres_gpu` (CUDA) | 1.393 | 4.233 | `8.66e-15` | `1.32e-14` |
| `6.4 Å`, $\ell_{\max}=5$ | 70 | 2,520 | `gmres` (CPU) | 3.425 | 9.967 | `8.45e-15` | `1.12e-14` |

- **Adjoint vs. central finite differences (`n = 288`, `eps = 1e-5 Å`):** maximum relative error **`3.72e-09`**.
- **Reference hardware:** Python `3.12.13`, JAX `0.12.1`, Linux x86_64 workstation with NVIDIA RTX A500 Laptop GPU (4 GB VRAM) and cuSOLVER (`libdmsgpu.so`).

## Reproducing Locally

```bash
# Quick 4-solver parity check on Cu(001)
XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 \
  .venv/bin/python examples/01_forward_4solvers.py

# Exact-AD surface relaxation fit + Gauss-Newton uncertainty
.venv/bin/python examples/02_inverse_ad_fit.py

# Bilayer graphene demo & v0.4.x physics feature tour
.venv/bin/python examples/03_real_data_blg_demo.py
.venv/bin/python examples/04_v04_features_demo.py

# Check public synchrotron dataset provenance & DOIs
.venv/bin/python benchmarks/fetch_data.py --info
```
