"""Fast pure-NumPy studio ray-tracer for scientific 3D atomic structures.

Features:
- Orthographic camera (exact crystallographic planes, zero perspective distortion)
- Analytic ray-sphere, two-tone split-cylinder bond, and 3D cone arrow intersections
- 3-point studio lighting (warm key, cool fill, Fresnel rim) + Blinn-Phong metallic/satin shading
- Analytic sphere-to-sphere ambient occlusion for crevice depth
- Soft studio drop shadows beneath the cluster on a white background
- 2x2 supersampled anti-aliasing (Lanczos downsample)
"""

from __future__ import annotations

import numpy as np
from PIL import Image


def _hex_to_rgb(h: str) -> np.ndarray:
    h = h.lstrip("#")
    return np.array([int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)], dtype=np.float32) / 255.0


# (hex_color, roughness [0..1], metallic [0..1], base_radius_A, opacity [0..1])
ELEMENT_MATERIALS: dict[str, tuple[str, float, float, float, float]] = {
    "emitter": ("#d11a7c", 0.18, 0.22, 0.56, 1.00),
    "dz": ("#059669", 0.20, 0.28, 0.52, 1.00),
    "dx": ("#e07a0b", 0.20, 0.28, 0.52, 1.00),
    "Cu": ("#c96c38", 0.22, 0.62, 0.46, 1.00),
    "Cu_sub": ("#967460", 0.34, 0.32, 0.40, 0.88),
    "C": ("#475161", 0.26, 0.18, 0.38, 1.00),
    "C_top": ("#252d3a", 0.20, 0.25, 0.40, 1.00),
    "Fe": ("#b35327", 0.24, 0.48, 0.48, 1.00),
    "O": ("#d12f2f", 0.20, 0.12, 0.34, 1.00),
    "Au": ("#d4a024", 0.20, 0.78, 0.50, 1.00),
    "Sn": ("#5b7a96", 0.22, 0.62, 0.54, 1.00),
    "B": ("#e06ea0", 0.28, 0.08, 0.35, 1.00),
    "N": ("#2d63b8", 0.24, 0.15, 0.37, 1.00),
    "Ni": ("#1f9454", 0.22, 0.48, 0.46, 1.00),
    "bulk": ("#a3b1c2", 0.38, 0.16, 0.37, 0.82),
}


def _norm(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def _shade_points(
    nx: np.ndarray,
    ny: np.ndarray,
    nz: np.ndarray,
    base_rgb: np.ndarray,
    rough: float,
    metal: float,
    ao: np.ndarray | None = None,
) -> np.ndarray:
    """3-point studio Blinn-Phong + Fresnel rim shading on vectorized pixel arrays."""
    l_key = _norm(np.array([-0.46, 0.62, 0.63], np.float32))
    l_fill = _norm(np.array([0.70, 0.22, 0.68], np.float32))
    l_back = _norm(np.array([0.12, 0.52, -0.84], np.float32))
    c_key = np.array([1.00, 0.98, 0.95], np.float32)
    c_fill = np.array([0.84, 0.90, 1.00], np.float32)
    c_amb = np.array([0.30, 0.32, 0.36], np.float32)

    nd_f = np.clip(nx * l_fill[0] + ny * l_fill[1] + nz * l_fill[2], 0.0, 1.0)
    # Soft wrap diffuse for satin scientific finish
    wrap_k = np.clip((nx * l_key[0] + ny * l_key[1] + nz * l_key[2] + 0.18) / 1.18, 0.0, 1.0)

    # Half vectors (view = (0, 0, 1))
    hk = _norm(l_key + np.array([0.0, 0.0, 1.0], np.float32))
    hf = _norm(l_fill + np.array([0.0, 0.0, 1.0], np.float32))
    nh_k = np.clip(nx * hk[0] + ny * hk[1] + nz * hk[2], 0.0, 1.0)
    nh_f = np.clip(nx * hf[0] + ny * hf[1] + nz * hf[2], 0.0, 1.0)

    shin = float(10.0 + (1.0 - rough) ** 2 * 135.0)
    spec_k = (nh_k**shin) * (0.48 + 0.58 * metal)
    spec_f = (nh_f ** (shin * 0.55)) * (0.14 + 0.22 * metal)

    # Fresnel grazing rim (clean silhouette separation against white paper)
    rim = ((1.0 - np.clip(nz, 0.0, 1.0)) ** 2.6) * (0.24 + 0.22 * metal)
    rim_boost = rim * np.clip(0.45 + 0.55 * (ny * l_back[1] + nx * l_back[0] + 0.5), 0.0, 1.2)

    ao_f = np.ones_like(nx) if ao is None else ao
    diff_scale = 1.0 - 0.34 * metal
    spec_tint = (1.0 - 0.65 * metal) * np.ones(3, np.float32) + (0.65 * metal) * (0.55 + 0.45 * base_rgb)

    rgb = (
        base_rgb[None, :]
        * diff_scale
        * (
            c_amb[None, :] * ao_f[:, None]
            + 0.72 * c_key[None, :] * (wrap_k * ao_f)[:, None]
            + 0.28 * c_fill[None, :] * (nd_f * (0.45 + 0.55 * ao_f))[:, None]
        )
        + spec_tint[None, :] * (c_key[None, :] * spec_k[:, None] + c_fill[None, :] * spec_f[:, None])
        + (0.55 * base_rgb + 0.45)[None, :] * rim_boost[:, None]
    )
    # Subtle micro-bounce at lower hemisphere (bright paper bounce)
    bounce = np.clip(-ny, 0.0, 1.0) * 0.14 * ao_f
    rgb += base_rgb[None, :] * bounce[:, None]
    return np.clip(rgb, 0.0, 1.0)


def _cylinder_hit(px, py, a, b, rad):
    """Orthographic intersection of pixel grid (px, py) with 3D capped cylinder a->b."""
    ab = b - a
    ab_len = float(np.linalg.norm(ab))
    if ab_len < 1e-6:
        return None
    ab_xy = ab[:2]
    d2 = float(np.dot(ab_xy, ab_xy))
    rel_x = px - a[0]
    rel_y = py - a[1]
    if d2 < 1e-9:
        # Cylinder almost parallel to view ray: show end cap facing camera
        r2 = rel_x * rel_x + rel_y * rel_y
        mask = r2 <= rad * rad
        if not np.any(mask):
            return None
        z_hi = max(float(a[2]), float(b[2]))
        t_par = np.full(int(mask.sum()), 1.0 if b[2] >= a[2] else 0.0, np.float32)
        z = np.full(int(mask.sum()), z_hi, np.float32)
        n = np.zeros((int(mask.sum()), 3), np.float32)
        n[:, 2] = 1.0
        return mask, z, n, t_par

    # Solve exact ray-infinite-cylinder quadratic in XY: ray is (px, py, z) with dir (0, 0, -1)
    u = ab / ab_len
    # Perpendicular basis in XY plane relative to projected axis
    px_len = np.sqrt(d2)
    ex, ey = ab_xy[0] / px_len, ab_xy[1] / px_len
    # Decompose rel perpendicular to projected axis
    v_xy = -rel_x * ey + rel_y * ex
    mask_v = np.abs(v_xy) <= rad
    if not np.any(mask_v):
        return None

    # Along-cylinder parameter t when ray passes closest to axis (adjusted for uz foreshortening)
    # Using orthogonal projection onto 3D cylinder: |(p - a) - ((p - a).u) u|^2 = rad^2
    # p = (px, py, z), let z_local = z - a[2]
    # Coefficient of z_local^2: 1 - uz^2 = u_xy^2
    uz = float(u[2])
    u_xy2 = float(u[0] * u[0] + u[1] * u[1])
    if u_xy2 < 1e-8:
        return None
    # B/2 = -uz * (rx*ux + ry*uy)
    dot_xy = rel_x * u[0] + rel_y * u[1]
    C = rel_x * rel_x + rel_y * rel_y - dot_xy * dot_xy - rad * rad
    # Solve u_xy2 * z_loc^2 - 2*uz*dot_xy * z_loc + C = 0
    disc = (uz * dot_xy) ** 2 - u_xy2 * C
    valid = (disc >= 0.0) & mask_v
    if not np.any(valid):
        return None
    z_loc = (uz * dot_xy + np.sqrt(np.maximum(disc, 0.0))) / u_xy2
    t3 = (dot_xy + z_loc * uz) / ab_len
    valid &= (t3 >= 0.0) & (t3 <= 1.0)
    if not np.any(valid):
        return None
    zl = z_loc[valid]
    tv = t3[valid]
    cx = rel_x[valid] - tv * ab[0]
    cy = rel_y[valid] - tv * ab[1]
    cz = zl - tv * ab[2]
    n_len = np.sqrt(cx * cx + cy * cy + cz * cz) + 1e-12
    n = np.stack([cx / n_len, cy / n_len, cz / n_len], axis=-1).astype(np.float32)
    z = (a[2] + zl).astype(np.float32)
    return valid, z, n, tv.astype(np.float32)


def _cone_hit(px, py, base, tip, rad):
    """Approximate sharp 3D cone arrow-head in orthographic space (ray along -Z)."""
    axis = tip - base
    h_len = float(np.linalg.norm(axis))
    if h_len < 1e-6:
        return None
    u = axis / h_len
    # Sample closest projection along axis in XY for fast exact-look cone silhouette
    # Use iterative fixed-point Newton on exact cone implicit eq: r(t) = rad*(1-t)
    t_vals = np.linspace(0.0, 1.0, 28, dtype=np.float32)
    best_z = np.full(px.shape, -1e9, np.float32)
    best_nx = np.zeros(px.shape, np.float32)
    best_ny = np.zeros(px.shape, np.float32)
    best_nz = np.ones(px.shape, np.float32)
    hit = np.zeros(px.shape, dtype=bool)
    # Build cone slope normal adjustment
    slope = rad / h_len
    for t in t_vals:
        rc = rad * (1.0 - float(t))
        if rc <= 1e-4:
            continue
        cx = base[0] + t * axis[0]
        cy = base[1] + t * axis[1]
        cz = base[2] + t * axis[2]
        dx = px - cx
        dy = py - cy
        r2 = dx * dx + dy * dy
        m = r2 <= rc * rc
        if not np.any(m):
            continue
        dz = np.sqrt(np.maximum(rc * rc - r2[m], 0.0))
        z_cand = cz + dz
        upd = z_cand > best_z[m]
        if np.any(upd):
            idx_y, idx_x = np.where(m)
            iy, ix = idx_y[upd], idx_x[upd]
            best_z[iy, ix] = z_cand[upd]
            nnx = dx[iy, ix] / rc
            nny = dy[iy, ix] / rc
            nnz = dz[upd] / rc
            # Tilt normal slightly toward tip direction for sharp conical highlight
            tx = nnx + slope * u[0]
            ty = nny + slope * u[1]
            tz = nnz + slope * u[2]
            tl = np.sqrt(tx * tx + ty * ty + tz * tz) + 1e-12
            best_nx[iy, ix] = tx / tl
            best_ny[iy, ix] = ty / tl
            best_nz[iy, ix] = tz / tl
            hit[iy, ix] = True
    if not np.any(hit):
        return None
    n = np.stack([best_nx[hit], best_ny[hit], best_nz[hit]], axis=-1)
    return hit, best_z[hit], n


def raytrace_cluster(
    pr: np.ndarray,
    roles: list[str],
    *,
    width_px: int = 800,
    height_px: int = 800,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    bond_pairs: list[tuple[int, int]] | None = None,
    arrows: list[tuple[np.ndarray, np.ndarray, str]] | None = None,
    ghost_pr: np.ndarray | None = None,
    surface_ring_pr: np.ndarray | None = None,
    sphere_scale: float = 1.0,
    bg_hex: str = "#ffffff",
    ssaa: int = 2,
    ao_strength: float = 0.58,
    ground_shadow: bool = True,
) -> Image.Image:
    """Render a ray-traced PIL RGB image of the rotated cluster coordinates `pr`."""
    W, H = int(width_px) * ssaa, int(height_px) * ssaa
    bg_rgb = _hex_to_rgb(bg_hex)
    img = np.broadcast_to(bg_rgb[None, None, :], (H, W, 3)).copy()
    zbuf = np.full((H, W), -1e9, dtype=np.float32)

    x0, x1 = float(xlim[0]), float(xlim[1])
    y0, y1 = float(ylim[0]), float(ylim[1])
    dx_px = (x1 - x0) / W
    dy_px = (y1 - y0) / H

    def _to_px_x(x: float) -> float:
        return (x - x0) / dx_px

    def _to_px_y(y: float) -> float:
        return (y1 - y) / dy_px

    xs_world = x0 + (np.arange(W, dtype=np.float32) + 0.5) * dx_px
    ys_world = y1 - (np.arange(H, dtype=np.float32) + 0.5) * dy_px

    n_at = len(pr)
    if n_at == 0:
        out = Image.fromarray(np.clip(img * 255.0 + 0.5, 0, 255).astype(np.uint8), mode="RGB")
        return out.resize((width_px, height_px), Image.Resampling.LANCZOS) if ssaa > 1 else out
    if len(roles) != n_at:
        raise ValueError(f"Expected {n_at} roles to match pr, got {len(roles)}.")
    dens_fac = float(np.clip((26.0 / max(n_at, 14)) ** 0.28, 0.44, 1.12)) * sphere_scale
    radii = np.empty(n_at, dtype=np.float32)
    colors = np.empty((n_at, 3), dtype=np.float32)
    roughs = np.empty(n_at, dtype=np.float32)
    metals = np.empty(n_at, dtype=np.float32)
    opacs = np.empty(n_at, dtype=np.float32)
    for i, role in enumerate(roles):
        hx, rg, mt, r0, op = ELEMENT_MATERIALS.get(role, ELEMENT_MATERIALS["bulk"])
        colors[i] = _hex_to_rgb(hx)
        roughs[i] = rg
        metals[i] = mt
        opacs[i] = op
        boost = 1.18 if role in ("emitter", "dz", "dx") and n_at > 25 else 1.0
        radii[i] = float(r0 * dens_fac * boost)

    # Subtle depth cue factor (rear atoms fade slightly toward white for instant 3D legibility)
    z_min, z_max = float(pr[:, 2].min()), float(pr[:, 2].max())
    z_span = max(z_max - z_min, 1.0)

    # 1. Soft studio drop shadow onto paper (offset slightly away from upper-left key light)
    if ground_shadow and n_at > 0:
        shadow_y_base = float(pr[:, 1].min()) - float(max(float(radii.max()) * 1.45, 0.55))
        span_x = max(x1 - x0, 1.0)
        sx_spread = float(max(radii.max() * 1.85, span_x * 0.055))
        sy_spread = sx_spread * 0.26
        sh_alpha = np.zeros((H, W), dtype=np.float32)
        for i in range(n_at):
            cx_s = float(pr[i, 0]) + 0.28 * float(radii[i])
            cy_s = shadow_y_base + 0.06 * (float(pr[i, 2]) - z_min) / z_span * span_x * 0.14
            if cy_s < y0 - 3 * sy_spread or cy_s > y1 + 3 * sy_spread:
                continue
            ix0 = max(0, int(_to_px_x(cx_s - 2.6 * sx_spread)))
            ix1 = min(W, int(_to_px_x(cx_s + 2.6 * sx_spread)) + 1)
            iy0 = max(0, int(_to_px_y(cy_s + 2.6 * sy_spread)))
            iy1 = min(H, int(_to_px_y(cy_s - 2.6 * sy_spread)) + 1)
            if ix1 <= ix0 or iy1 <= iy0:
                continue
            gx = (xs_world[ix0:ix1] - cx_s) / sx_spread
            gy = (ys_world[iy0:iy1] - cy_s) / sy_spread
            g = np.exp(-0.5 * (gx[None, :] ** 2 + gy[:, None] ** 2))
            w_sh = 0.065 * (0.45 + 0.55 * opacs[i]) * (0.65 + 0.35 * (float(pr[i, 2]) - z_min) / z_span)
            sh_alpha[iy0:iy1, ix0:ix1] += w_sh * g
        sh_alpha = np.clip(sh_alpha, 0.0, 0.20)
        sh_col = np.array([0.16, 0.20, 0.26], np.float32)
        img = img * (1.0 - sh_alpha[:, :, None]) + sh_col[None, None, :] * sh_alpha[:, :, None]

    # 2. Optional faint translucent surface ellipse ring (drawn softly behind foreground)
    if surface_ring_pr is not None and len(surface_ring_pr) > 2:
        pts_x = (surface_ring_pr[:, 0] - x0) / dx_px
        pts_y = (y1 - surface_ring_pr[:, 1]) / dy_px
        from PIL import ImageDraw

        ov = Image.fromarray((img * 255.0).astype(np.uint8), mode="RGB").convert("RGBA")
        ring_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        dr = ImageDraw.Draw(ring_layer)
        poly = [(float(px_), float(py_)) for px_, py_ in zip(pts_x, pts_y, strict=True)]
        dr.polygon(poly, fill=(148, 163, 184, 18), outline=(100, 116, 139, 95))
        # Slightly thicken outline for crispness at 2x SSAA
        dr.line(poly + [poly[0]], fill=(100, 116, 139, 105), width=max(1, ssaa))
        img = np.asarray(Image.alpha_composite(ov, ring_layer).convert("RGB"), dtype=np.float32) / 255.0

    # Helper to compute analytic sphere-to-sphere ambient occlusion on hit points
    # Precompute neighbor list once per atom
    ao_nbrs: list[np.ndarray] = []
    if ao_strength > 0.0 and n_at > 1:
        diff_all = pr[:, None, :] - pr[None, :, :]
        dist_all = np.linalg.norm(diff_all, axis=-1)
        for i in range(n_at):
            mask = (dist_all[i] > 1e-4) & (dist_all[i] < 4.2 * (radii[i] + radii))
            ao_nbrs.append(np.where(mask)[0])
    else:
        ao_nbrs = [np.empty(0, dtype=int) for _ in range(n_at)]

    def _compute_ao(i_atom: int, px_h, py_h, pz_h, nx_h, ny_h, nz_h) -> np.ndarray:
        nbrs = ao_nbrs[i_atom]
        if len(nbrs) == 0:
            return np.ones_like(nx_h)
        occ = np.zeros_like(nx_h)
        for j in nbrs:
            vx = float(pr[j, 0]) - px_h
            vy = float(pr[j, 1]) - py_h
            vz = float(pr[j, 2]) - pz_h
            d2 = vx * vx + vy * vy + vz * vz + 1e-6
            d = np.sqrt(d2)
            dot = np.clip((nx_h * vx + ny_h * vy + nz_h * vz) / d, 0.0, 1.0)
            rj = float(radii[j])
            occ += (rj * rj / (d2 + 0.35 * rj * rj)) * dot
        return np.clip(1.0 - ao_strength * np.tanh(occ * 1.15), 0.32, 1.0)

    # 3. Two-tone cylindrical crystallographic bonds
    if bond_pairs:
        bond_r_base = float(np.clip(radii.mean() * 0.24, 0.055, 0.145))
        bond_c_mix = np.array([0.82, 0.85, 0.89], np.float32)
        for i, j in bond_pairs:
            a, b = pr[i].astype(np.float32), pr[j].astype(np.float32)
            br = bond_r_base * (0.58 if (roles[i] == "bulk" and roles[j] == "bulk") else 0.92)
            bx0 = max(0, int(_to_px_x(min(a[0], b[0]) - br - 0.05)))
            bx1 = min(W, int(_to_px_x(max(a[0], b[0]) + br + 0.05)) + 1)
            by0 = max(0, int(_to_px_y(max(a[1], b[1]) + br + 0.05)))
            by1 = min(H, int(_to_px_y(min(a[1], b[1]) - br - 0.05)) + 1)
            if bx1 <= bx0 or by1 <= by0:
                continue
            gx, gy = np.meshgrid(xs_world[bx0:bx1], ys_world[by0:by1])
            res = _cylinder_hit(gx, gy, a, b, br)
            if res is None:
                continue
            mask, z_h, n_h, t_h = res
            z_sub = zbuf[by0:by1, bx0:bx1]
            vis = z_h > z_sub[mask]
            if not np.any(vis):
                continue
            ys_m, xs_m = np.where(mask)
            iy, ix = ys_m[vis], xs_m[vis]
            zv = z_h[vis]
            nv = n_h[vis]
            tv = t_h[vis]
            z_sub[iy, ix] = zv
            # Two-tone split cylinder tinted subtly toward clean metallic silver-grey
            ci = 0.72 * colors[i] + 0.28 * bond_c_mix
            cj = 0.72 * colors[j] + 0.28 * bond_c_mix
            sh_i = _shade_points(nv[:, 0], nv[:, 1], nv[:, 2], ci, rough=0.30, metal=0.42)
            sh_j = _shade_points(nv[:, 0], nv[:, 1], nv[:, 2], cj, rough=0.30, metal=0.42)
            is_j = tv >= 0.5
            col = np.where(is_j[:, None], sh_j, sh_i)
            # Darken bond slightly near atom surfaces for contact grounding
            end_ao = np.clip(0.55 + 0.45 * np.minimum(tv, 1.0 - tv) / 0.28, 0.55, 1.0)
            col *= end_ao[:, None]
            # Depth fade toward white
            dnorm = np.clip((zv - z_min) / z_span, 0.0, 1.0)
            fog = (1.0 - dnorm) * (0.48 if (roles[i] == "bulk" and roles[j] == "bulk") else 0.14)
            col = col * (1.0 - fog[:, None]) + bg_rgb[None, :] * fog[:, None]
            img[by0 + iy, bx0 + ix] = col

    # 4. Opaque & semi-translucent atoms (spheres, front-to-back compatible via z-buffer)
    # Sort back-to-front so translucent bulk spheres blend cleanly with atoms behind them
    order = np.argsort(pr[:, 2])
    for i in order:
        cx, cy, cz = float(pr[i, 0]), float(pr[i, 1]), float(pr[i, 2])
        r = float(radii[i])
        bx0 = max(0, int(_to_px_x(cx - r - 0.02)))
        bx1 = min(W, int(_to_px_x(cx + r + 0.02)) + 1)
        by0 = max(0, int(_to_px_y(cy + r + 0.02)))
        by1 = min(H, int(_to_px_y(cy - r - 0.02)) + 1)
        if bx1 <= bx0 or by1 <= by0:
            continue
        gx, gy = np.meshgrid(xs_world[bx0:bx1], ys_world[by0:by1])
        lx = gx - cx
        ly = gy - cy
        r2 = lx * lx + ly * ly
        mask = r2 <= r * r
        if not np.any(mask):
            continue
        dz = np.sqrt(np.maximum(r * r - r2[mask], 0.0))
        z_h = cz + dz
        z_sub = zbuf[by0:by1, bx0:bx1]
        vis = z_h > z_sub[mask]
        if not np.any(vis):
            continue
        ys_m, xs_m = np.where(mask)
        iy, ix = ys_m[vis], xs_m[vis]
        zv = z_h[vis]
        lxv = lx[iy, ix]
        lyv = ly[iy, ix]
        dzv = dz[vis]
        nxv, nyv, nzv = lxv / r, lyv / r, dzv / r
        ao = _compute_ao(i, cx + lxv, cy + lyv, zv, nxv, nyv, nzv)
        col = _shade_points(nxv, nyv, nzv, colors[i], float(roughs[i]), float(metals[i]), ao=ao)

        dnorm = float(np.clip((cz - z_min) / z_span, 0.0, 1.0))
        fog = (1.0 - dnorm) * (0.26 if roles[i] == "bulk" else 0.12)
        col = col * (1.0 - fog) + bg_rgb[None, :] * fog

        op = float(opacs[i])
        if op >= 0.999:
            z_sub[iy, ix] = zv
            img[by0 + iy, bx0 + ix] = col
        else:
            # Blend rear translucent bulk sphere softly while keeping z-buffer updated
            prev = img[by0 + iy, bx0 + ix]
            img[by0 + iy, bx0 + ix] = op * col + (1.0 - op) * prev
            z_sub[iy, ix] = zv

    # 5. Subtle ghost wireframe spheres for initial unrelaxed positions (when supplied)
    if ghost_pr is not None and len(ghost_pr) > 0:
        from PIL import ImageDraw

        ov = Image.fromarray((img * 255.0).astype(np.uint8), mode="RGB").convert("RGBA")
        gl = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        dr = ImageDraw.Draw(gl)
        gr = float(np.clip(radii.mean() * 0.80, 0.22, 0.42))
        for gp in ghost_pr:
            px_c = (float(gp[0]) - x0) / dx_px
            py_c = (y1 - float(gp[1])) / dy_px
            rp = gr / dx_px
            dr.ellipse(
                (px_c - rp, py_c - rp, px_c + rp, py_c + rp), outline=(71, 85, 105, 130), width=max(1, ssaa)
            )
        img = np.asarray(Image.alpha_composite(ov, gl).convert("RGB"), dtype=np.float32) / 255.0

    # 6. True 3D displacement arrows (rendered on top with slight z-bias for clarity)
    if arrows:
        shaft_r = float(np.clip(radii.mean() * 0.14, 0.04, 0.095))
        cone_r = shaft_r * 1.95
        for p0, p1, col_hex in arrows:
            a = np.asarray(p0, np.float32)
            b = np.asarray(p1, np.float32)
            vec = b - a
            vlen = float(np.linalg.norm(vec))
            if vlen < 1e-4:
                continue
            head_len = min(vlen * 0.42, cone_r * 2.4)
            mid = b - (vec / vlen) * head_len
            rgb_a = _hex_to_rgb(col_hex)
            # Shaft cylinder
            bx0 = max(0, int(_to_px_x(min(a[0], b[0]) - cone_r - 0.05)))
            bx1 = min(W, int(_to_px_x(max(a[0], b[0]) + cone_r + 0.05)) + 1)
            by0 = max(0, int(_to_px_y(max(a[1], b[1]) + cone_r + 0.05)))
            by1 = min(H, int(_to_px_y(min(a[1], b[1]) - cone_r - 0.05)) + 1)
            if bx1 <= bx0 or by1 <= by0:
                continue
            gx, gy = np.meshgrid(xs_world[bx0:bx1], ys_world[by0:by1])
            s_hit = _cylinder_hit(gx, gy, a, mid, shaft_r)
            if s_hit is not None:
                m, zh, nh, _ = s_hit
                nz = np.where(m)
                ys_m, xs_m = nz[0], nz[1]
                col = _shade_points(nh[:, 0], nh[:, 1], nh[:, 2], rgb_a, rough=0.22, metal=0.25)
                img[by0 + ys_m, bx0 + xs_m] = col
            c_hit = _cone_hit(gx, gy, mid, b, cone_r)
            if c_hit is not None:
                m, zh, nh = c_hit
                pts = np.argwhere(m)
                ys_m, xs_m = pts[:, 0], pts[:, 1]
                col = _shade_points(nh[:, 0], nh[:, 1], nh[:, 2], rgb_a, rough=0.18, metal=0.30)
                img[by0 + ys_m, bx0 + xs_m] = col

    out = Image.fromarray(np.clip(img * 255.0 + 0.5, 0, 255).astype(np.uint8), mode="RGB")
    if ssaa > 1:
        out = out.resize((width_px, height_px), Image.Resampling.LANCZOS)
    return out


def _camera_matrix(elev_deg: float = 20.0, azim_deg: float = -32.0) -> np.ndarray:
    """Right-handed rotation matrix mapping crystal (x, y, z) to camera (right, up, depth).

    ``elev_deg=0, azim_deg=0`` places ``+x`` right, ``+z`` up, and ``-y`` toward the viewer
    (standard crystallographic ``[100]-[001]`` side view).
    """
    th = np.radians(float(elev_deg))
    ph = np.radians(float(azim_deg))
    # Rotate around z by azimuth so crystal y moves toward viewer, then tilt by elevation
    cph, sph = np.cos(ph), np.sin(ph)
    cth, sth = np.cos(th), np.sin(th)
    Rz = np.array([[cph, -sph, 0.0], [sph, cph, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    # Base side view: (x', y', z') -> (x', z', -y')
    B = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]], dtype=np.float64)
    # Tilt camera upward around camera-right axis
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cth, -sth], [0.0, sth, cth]], dtype=np.float64)
    return Rx @ B @ Rz


def plot_cluster_3d(
    ax,
    pos: np.ndarray,
    roles: list[str] | None = None,
    *,
    elev: float = 20.0,
    azim: float = -32.0,
    bond_cut: float = 2.75,
    arrows_world: list[tuple[np.ndarray, np.ndarray, str]] | None = None,
    ghost_pos: np.ndarray | None = None,
    show_surface_ring: bool = False,
    show_axes_triad: bool = True,
    sphere_scale: float = 1.05,
    width_px: int = 720,
    height_px: int = 640,
    ssaa: int = 2,
    ao_strength: float = 0.62,
    ground_shadow: bool = True,
    pad_frac: float = 0.22,
    legend_items: list[tuple[str, str]] | None = None,
    title: str | None = None,
    bg_hex: str = "#ffffff",
) -> Image.Image:
    """Render a VESTA-style ray-traced 3D atomic cluster onto a Matplotlib ``Axes``.

    Uses orthographic Blinn-Phong metallic/satin ray-sphere intersections, two-tone
    split-cylinder bonds, analytic ambient occlusion, soft studio drop shadow,
    optional 3D shaded cone arrows, ghost wireframe spheres, and an ``a/b/c`` triad.
    """
    from matplotlib.lines import Line2D

    pos_arr = np.asarray(pos, dtype=np.float64)
    if pos_arr.ndim != 2 or pos_arr.shape[1] != 3 or len(pos_arr) == 0:
        raise ValueError(f"pos must be a non-empty (N, 3) array, got shape {pos_arr.shape}.")
    n_at = len(pos_arr)
    if roles is None:
        roles = ["emitter"] + ["Cu"] * (n_at - 1)
    elif len(roles) != n_at:
        raise ValueError(f"Expected {n_at} roles to match pos, got {len(roles)}.")

    center = 0.5 * (pos_arr.min(axis=0) + pos_arr.max(axis=0))
    Rm = _camera_matrix(elev, azim)
    pr = (pos_arr - center) @ Rm.T

    # Auto-detect nearest-neighbor bond pairs
    bond_pairs: list[tuple[int, int]] = []
    if bond_cut is not None and bond_cut > 0:
        for i in range(n_at):
            for j in range(i + 1, n_at):
                if float(np.linalg.norm(pos_arr[i] - pos_arr[j])) <= bond_cut:
                    bond_pairs.append((i, j))

    # Transform optional 3D arrows and ghost positions into camera space
    arrows_cam = None
    if arrows_world:
        arrows_cam = [
            ((np.asarray(p0, float) - center) @ Rm.T, (np.asarray(p1, float) - center) @ Rm.T, col)
            for p0, p1, col in arrows_world
        ]
    ghost_cam = None
    if ghost_pos is not None and len(ghost_pos) > 0:
        ghost_cam = (np.asarray(ghost_pos, dtype=np.float64) - center) @ Rm.T

    # Compute exact isotropic viewport bounds across atoms, ghosts, and arrow endpoints
    pts = [pr[:, :2]]
    if ghost_cam is not None:
        pts.append(ghost_cam[:, :2])
    if arrows_cam:
        for a, b, _ in arrows_cam:
            pts.append(np.vstack([a[:2], b[:2]]))
    all_xy = np.vstack(pts)
    x_min, y_min = all_xy.min(axis=0)
    x_max, y_max = all_xy.max(axis=0)
    span_x = max(x_max - x_min, 2.0)
    span_y = max(y_max - y_min, 2.0)
    aspect = float(width_px) / max(float(height_px), 1.0)
    cx = 0.5 * (x_min + x_max)
    cy = 0.5 * (y_min + y_max)
    half_y = 0.5 * span_y * (1.0 + 2.0 * pad_frac)
    half_x = 0.5 * span_x * (1.0 + 2.0 * pad_frac)
    if half_x / half_y > aspect:
        half_y = half_x / aspect
    else:
        half_x = half_y * aspect
    # Reserve gentle extra bottom room when drop shadow is enabled
    y_lo = cy - half_y * (1.10 if ground_shadow else 1.0)
    y_hi = cy + half_y * (0.94 if ground_shadow else 1.0)
    xlim = (cx - half_x, cx + half_x)
    ylim = (y_lo, y_hi)

    ring_cam = None
    if show_surface_ring and n_at > 0:
        z_top = float(pos_arr[:, 2].max())
        r_ring = max(float(np.max(np.linalg.norm(pos_arr[:, :2] - center[:2], axis=1))) * 1.05, 1.5)
        ang = np.linspace(0.0, 2.0 * np.pi, 120)
        ring_w = np.column_stack(
            [
                center[0] + r_ring * np.cos(ang),
                center[1] + r_ring * np.sin(ang),
                np.full_like(ang, z_top),
            ]
        )
        ring_cam = (ring_w - center) @ Rm.T

    img = raytrace_cluster(
        pr.astype(np.float32),
        roles,
        width_px=width_px,
        height_px=height_px,
        xlim=xlim,
        ylim=ylim,
        bond_pairs=bond_pairs,
        arrows=arrows_cam,
        ghost_pr=ghost_cam,
        surface_ring_pr=ring_cam,
        sphere_scale=sphere_scale,
        bg_hex=bg_hex,
        ssaa=ssaa,
        ao_strength=ao_strength,
        ground_shadow=ground_shadow,
    )

    ax.clear()
    ax.imshow(img, extent=(xlim[0], xlim[1], ylim[0], ylim[1]), interpolation="lanczos", origin="upper")
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)

    # Subtle VESTA-style crystallographic axis triad (a, b, c) in bottom-left corner
    if show_axes_triad:
        ox = xlim[0] + 0.11 * (xlim[1] - xlim[0])
        oy = ylim[0] + 0.14 * (ylim[1] - ylim[0])
        L = 0.082 * min(xlim[1] - xlim[0], ylim[1] - ylim[0])
        basis = [
            (np.array([1.0, 0.0, 0.0]), "#dc2626", "a"),
            (np.array([0.0, 1.0, 0.0]), "#16a34a", "b"),
            (np.array([0.0, 0.0, 1.0]), "#2563eb", "c"),
        ]
        for vec, col, lbl in basis:
            v_cam = vec @ Rm.T
            if np.hypot(v_cam[0], v_cam[1]) < 0.08:
                continue
            ex, ey = ox + L * v_cam[0], oy + L * v_cam[1]
            ax.annotate(
                "",
                xy=(ex, ey),
                xytext=(ox, oy),
                arrowprops=dict(arrowstyle="-|>", color=col, lw=1.4, mutation_scale=8, shrinkA=0, shrinkB=0),
            )
            ax.text(
                ox + 1.32 * L * v_cam[0],
                oy + 1.32 * L * v_cam[1],
                lbl,
                color=col,
                fontsize=7.5,
                fontweight="bold",
                ha="center",
                va="center",
            )

    if title:
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=6)

    if legend_items:
        handles = []
        for label, role_or_hex in legend_items:
            if role_or_hex == "ghost":
                handles.append(
                    Line2D(
                        [0],
                        [0],
                        marker="o",
                        color="w",
                        label=label,
                        markerfacecolor="none",
                        markeredgecolor="#475569",
                        markersize=7.5,
                        markeredgewidth=1.2,
                    )
                )
            else:
                hx = (
                    role_or_hex
                    if role_or_hex.startswith("#")
                    else ELEMENT_MATERIALS.get(role_or_hex, ELEMENT_MATERIALS["bulk"])[0]
                )
                handles.append(
                    Line2D(
                        [0],
                        [0],
                        marker="o",
                        color="w",
                        label=label,
                        markerfacecolor=hx,
                        markeredgecolor="#1e293b",
                        markeredgewidth=0.5,
                        markersize=8,
                    )
                )
        ax.legend(
            handles=handles,
            loc="lower center",
            ncol=2,
            frameon=True,
            facecolor="white",
            edgecolor="#e2e8f0",
            fontsize=7.6,
            bbox_to_anchor=(0.5, -0.04),
            handletextpad=0.45,
            columnspacing=1.0,
        )

    return img


__all__ = ["ELEMENT_MATERIALS", "plot_cluster_3d", "raytrace_cluster"]
