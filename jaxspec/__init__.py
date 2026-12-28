"""JAXspec: Modular, solver-agnostic differentiable full-MS PED/PhD in pure JAX.

6-module architecture:
- ``jaxspec.physics``:     Solver-agnostic MT physics (LDA, Mattheiss, HL/vBH XC, NR/SR phases, R_(li±1), Gaunt, propagator, DW).
- ``jaxspec.algorithms``:  Numerical linear algebra (``lu``, ``gpu_lu``, ``gmres``, ``gmres_gpu``).
- ``jaxspec.observables``: Spectroscopy observables (PED/XPD, PhD, ``UnifiedPhD``) and symmetry/detector geometry.
- ``jaxspec.inverse``:     Losses, steric priors, optimizers (L-BFGS-B, LM), layer fitting, and Fisher/CRB UQ.
- ``jaxspec.io``:          ASE integration (``from_ase``), MsSpec/Phagen, EDAC, and NPZ/JSON export.
- ``jaxspec.viz``:         House-style stereograms, signed diff maps, theta cuts, and benchmark charts.
"""

from . import algorithms, inverse, io, observables, physics, viz
from .algorithms import (
    SOLVERS,
    JaxPED,
    UnifiedPED,
    check_env,
    get_cpu_device,
    make_rtr_model,
    make_solver,
    require_gpu_device,
)
from .inverse import (
    LayerFit,
    chi,
    cramer_rao_bounds,
    fisher_eigenspectrum,
    fisher_matrix,
    gauss_newton_cov,
    levenberg_marquardt,
    minimize_lbfgs,
    multi_start_lbfgs,
    pair_distance_prior,
    poisson_nll,
    r_factor,
)
from .io import from_ase, load_case
from .observables import (
    PED,
    AcousticArray,
    PEDModel,
    PEDSetup,
    PhDModel,
    RtrPED,
    UnifiedPhD,
    gaussian_angular_broaden,
    penetrable_sphere_tmatrix,
    rigid_sphere_tmatrix,
    snell_refract_jax,
)
from .physics.potential import check_mt_step

__all__ = [
    "AcousticArray",
    "JaxPED",
    "LayerFit",
    "PED",
    "PEDModel",
    "PEDSetup",
    "PhDModel",
    "RtrPED",
    "SOLVERS",
    "UnifiedPED",
    "UnifiedPhD",
    "algorithms",
    "check_env",
    "check_mt_step",
    "chi",
    "cramer_rao_bounds",
    "fisher_eigenspectrum",
    "fisher_matrix",
    "from_ase",
    "gauss_newton_cov",
    "gaussian_angular_broaden",
    "get_cpu_device",
    "inverse",
    "io",
    "levenberg_marquardt",
    "load_case",
    "make_rtr_model",
    "make_solver",
    "minimize_lbfgs",
    "multi_start_lbfgs",
    "observables",
    "pair_distance_prior",
    "penetrable_sphere_tmatrix",
    "physics",
    "poisson_nll",
    "r_factor",
    "require_gpu_device",
    "rigid_sphere_tmatrix",
    "snell_refract_jax",
    "viz",
]

__version__ = "0.4.6"
