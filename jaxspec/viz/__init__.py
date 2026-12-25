"""Publication-style plotting utilities for JAXspec."""

from . import plots
from .plots import (
    DEFAULT_COLORS,
    PALETTE,
    SOLVER_COLORS,
    apply_publication_style,
    finalize_figure,
    plot_4solvers_benchmark,
    plot_signed_diff,
    plot_stereogram,
    plot_theta_cut,
    stereo_axes,
    stereo_xy,
)
from .structure import ELEMENT_MATERIALS, plot_cluster_3d, raytrace_cluster

__all__ = [
    "DEFAULT_COLORS",
    "ELEMENT_MATERIALS",
    "PALETTE",
    "SOLVER_COLORS",
    "apply_publication_style",
    "finalize_figure",
    "plot_4solvers_benchmark",
    "plot_cluster_3d",
    "plot_signed_diff",
    "plot_stereogram",
    "plot_theta_cut",
    "plots",
    "raytrace_cluster",
    "stereo_axes",
    "stereo_xy",
]
