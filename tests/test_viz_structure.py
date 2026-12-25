"""Tests for the pure-NumPy studio ray-traced 3D cluster renderer."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from jaxspec.viz import ELEMENT_MATERIALS, plot_cluster_3d, raytrace_cluster


def test_raytrace_cluster_outputs_rgb_image():
    pr = np.array([
        [0.0, 0.0, 0.0],
        [1.2, 1.2, 0.5],
        [-1.2, 1.2, -0.5],
    ], dtype=np.float32)
    img = raytrace_cluster(
        pr,
        ["emitter", "Cu", "bulk"],
        width_px=120,
        height_px=100,
        xlim=(-2.8, 2.8),
        ylim=(-2.4, 2.4),
        bond_pairs=[(0, 1), (0, 2)],
        arrows=[(np.array([0.0, 0.0, 0.0], np.float32), np.array([0.9, 0.9, 0.3], np.float32), "#eab308")],
        ghost_pr=np.array([[1.2, 1.6, 0.5]], dtype=np.float32),
        ssaa=1,
    )
    assert isinstance(img, Image.Image)
    assert img.mode == "RGB"
    assert img.size == (120, 100)
    arr = np.asarray(img)
    assert arr.std() > 5.0  # non-blank rendered image


def test_plot_cluster_3d_on_matplotlib_axes():
    assert "emitter" in ELEMENT_MATERIALS and "Cu" in ELEMENT_MATERIALS
    pos = np.array([
        [0.0, 0.0, 0.0],
        [1.28, 1.28, 1.81],
        [-1.28, 1.28, 1.81],
        [1.28, -1.28, 1.81],
        [-1.28, -1.28, 1.81],
    ])
    fig, ax = plt.subplots(figsize=(4.0, 3.6))
    try:
        img = plot_cluster_3d(
            ax,
            pos,
            roles=["emitter", "Cu", "Cu", "Cu", "Cu"],
            elev=20.0,
            azim=-30.0,
            bond_cut=2.8,
            arrows_world=[(np.zeros(3), pos[1] * 0.7, "#eab308")],
            ghost_pos=pos[1:] + np.array([0.0, 0.0, 0.15]),
            show_surface_ring=True,
            show_axes_triad=True,
            width_px=160,
            height_px=140,
            ssaa=1,
            legend_items=[("Emitter", "emitter"), ("Top Cu", "Cu"), ("Initial", "ghost")],
            title="Cu(001) motif",
        )
        assert img.size == (160, 140)
        assert ax.get_title() == "Cu(001) motif"
        assert ax.get_legend() is not None
    finally:
        plt.close(fig)
