# JAXspec Roadmap

Planned technical capabilities for upcoming minor and patch releases:

- **Full 4-component Dirac scattering phases:** Optional Dirac–Coulomb radial solver alongside the existing Schrödinger and Koelling–Harmon scalar-relativistic integrators for heavy-$Z$ ($Z \gtrsim 70$) absorbers and scatterers.
- **Self-consistent density inputs:** Standardized readers for importing external DFT/KKR radial potentials and self-consistent charge densities directly into `jaxspec.physics`.
- **Warm-started iterative adjoints:** Reuse of Krylov subspaces and previous-step solution vectors across L-BFGS-B and Levenberg–Marquardt iterations in `gmres` and `gmres_gpu`.
- **In-notebook interactive visualization:** Optional interactive widgets for inspecting 3D cluster relaxations, forward-focusing cones, and Fisher eigenmodes.
- **NeXus / HDF5 I/O:** Structured export of experimental grids, converged coordinates, covariance matrices, and provenance metadata for open spectroscopy workflows.
