"""Tests for the pure-NumPy studio ray-traced 3D cluster renderer."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from jaxspec.viz import ELEMENT_MATERIALS, apply_publication_style, plot_cluster_3d, raytrace_cluster


def test_apply_publication_style():
    old_rc = matplotlib.rcParams.copy()
    try:
        apply_publication_style(font_size=11)
        assert matplotlib.rcParams["font.size"] == 11
    finally:
        matplotlib.rcParams.update(old_rc)


def test_raytrace_cluster_outputs_rgb_image():
    pr = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.2, 1.2, 0.5],
            [-1.2, 1.2, -0.5],
        ],
        dtype=np.float32,
    )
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
    pos = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.28, 1.28, 1.81],
            [-1.28, 1.28, 1.81],
            [1.28, -1.28, 1.81],
            [-1.28, -1.28, 1.81],
        ]
    )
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


def test_plot_cluster_3d_edge_cases():
    import pytest

    pos = np.array([[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    fig, ax = plt.subplots(figsize=(3.0, 3.0))
    try:
        img = plot_cluster_3d(ax, pos, roles=None, bond_cut=0.0, width_px=80, height_px=80, ssaa=1)
        assert img.size == (80, 80)
        with pytest.raises(ValueError):
            plot_cluster_3d(ax, np.empty((0, 3)), width_px=64, height_px=64, ssaa=1)
        with pytest.raises(ValueError):
            plot_cluster_3d(ax, pos, roles=["emitter"], width_px=64, height_px=64, ssaa=1)
    finally:
        plt.close(fig)

    empty_img = raytrace_cluster(
        np.empty((0, 3), dtype=np.float32), [], width_px=40, height_px=40, xlim=(-1, 1), ylim=(-1, 1), ssaa=1
    )
    assert empty_img.size == (40, 40)
    with pytest.raises(ValueError):
        raytrace_cluster(
            pos.astype(np.float32), ["emitter"], width_px=40, height_px=40, xlim=(-1, 1), ylim=(-1, 1), ssaa=1
        )
