# Verification

JAXspec includes an automated `pytest` verification suite covering physics invariants, numerical parity, and gradient accuracy.

## Running the Test Suite

```bash
# CPU verification suite (matches GitHub Actions CI)
make test-cpu

# Full CPU + CUDA 12 GPU suite
make test-gpu
```

## What Is Checked

| Test Module | Verification Scope |
| :--- | :--- |
| `tests/test_smoke_and_gradcheck.py` | End-to-end forward simulation and complex Wirtinger gradient vs. central finite differences |
| `tests/test_solvers_all.py` | Parity of intensities and adjoint gradients across `lu`, `gpu_lu`, `gmres`, and `gmres_gpu` |
| `tests/test_dipole_and_node_guards.py` | Stability of pole-free radial dipole factors near Ramsauer–Townsend nodes |
| `tests/test_physics_invariants_and_conventions.py` | $\mathrm{SO}(3)$ rotational invariance, point-group symmetry, polar-axis ladder regularity |
| `tests/test_v07_physics_and_inverse.py` | Koelling–Harmon scalar-relativistic limits, Snell refraction, angular broadening, steric priors, Fisher spectra |
| `tests/test_v041_audit_fixes.py` | MT-zero step diagnostics, `UnifiedPhD` gradients, and regression checks |
| `tests/test_ad_and_solvers_stress.py` | Stress tests across angular momenta, multi-channel emitters, and iterative solver tolerances |

## Public Dataset Provenance

External synchrotron benchmark dataset references, DOIs, and licenses are catalogued in [`benchmarks/data/SOURCES.md`](https://github.com/medmo13/JAXspec/blob/main/benchmarks/data/SOURCES.md) with download metadata in `benchmarks/fetch_data.py` (`python benchmarks/fetch_data.py --info`). Restricted datasets are never redistributed inside this repository.
