# JAXspec Benchmarks Overview

Reproducible forward-calibration, algorithmic-scaling, and experimental synchrotron refinement scripts located in `benchmarks/`.

## 1. Dataset Provenance Check

Run `fetch_data.py` to verify local availability and inspect public repository DOIs for external datasets:

```bash
.venv/bin/python benchmarks/fetch_data.py --info
```

See [`benchmarks/data/SOURCES.md`](data/SOURCES.md) for citations and license terms.

## 2. Benchmark Scripts

| Category | Scripts | Description |
| :--- | :--- | :--- |
| **Solver & Scaling** | `bench_4solvers.py`, `bench_e_cost.py`, `bench_e_opt.py`, `bench_e_ic.py`, `bench_e_conv.py` | Four-solver forward/adjoint parity, wall-time and host-RSS scaling up to $n = 18{,}928$, parameter-count optimizer scaling ($P = 2\text{--}120$), synthetic displaced-cluster validation, and cluster-radius convergence. |
| **Multi-Code Forward Calibration** | `bench_grounding_fresh.py`, `bench_grounding_independent.py`, `bench_grounding_mt.py`, `bench_sbag111_propagator_isolation.py`, `bench_sbag111_potential_and_crossmatrix.py`, `bench_snau111_edac_forensic.py` | Propagator cross-substitution, unwrapped scattering phase-shift comparisons, and nine-crystal polar-scan calibration against independent multiple-scattering packages. |
| **Experimental Synchrotron Refinements** | `bench_e_real1_sbag_ad.py`, `bench_e_real2_blg_ad.py`, `bench_e_real4_bdiamond_ad.py`, `bench_e_highp_fe3o4_tomography.py`, `bench_e_highp_snau111_buckling.py` | Gradient-based structural refinements and symmetry-consistent holdout cross-validation across `Sb/Ag(111)`, `BLG/SiC(0001)`, `Diamond(111)`, `Ni-Fe3O4(001)` ($P = 20, 61$), and `Sn/Au(111)` ($P = 30$). |
