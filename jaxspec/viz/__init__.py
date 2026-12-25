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

__all__ = [
    "DEFAULT_COLORS",
    "PALETTE",
    "SOLVER_COLORS",
    "apply_publication_style",
    "finalize_figure",
    "plot_4solvers_benchmark",
    "plot_signed_diff",
    "plot_stereogram",
    "plot_theta_cut",
    "plots",
    "stereo_axes",
    "stereo_xy",
]
