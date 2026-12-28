"""Example 05: Inverse-design a 3D-printable 40 kHz PLA acoustic beamformer with JAXspec.

Because airborne sound waves and free photoelectrons obey the exact same Helmholtz
equation ``(nabla^2 + k^2) psi = 0``, swapping atomic phase shifts for analytical
Mie coefficients lets JAXspec optimize physical 3D-printed acoustic meta-clusters
using exact reverse-mode gradients.
"""

from __future__ import annotations

import time

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

from jaxspec.observables.acoustic import AcousticArray, rigid_sphere_tmatrix, unit_hemisphere_grid

jax.config.update("jax_enable_x64", True)


def main():
    t0 = time.perf_counter()
    freq_hz = 40e3
    c_air = 343.0
    k_mm = 2.0 * np.pi * freq_hz / c_air * 1e-3  # 0.7327 mm^-1 (lambda = 8.58 mm)
    sphere_r = 5.0  # 10 mm diameter solid PLA spheres
    n_spheres = 12
    lmax = 5  # fast CPU demo (~5-10 s)

    t_l = rigid_sphere_tmatrix(ka=k_mm * sphere_r, lmax=lmax)
    dirs, _, _ = unit_hemisphere_grid(n_theta=14, n_phi=28, theta_min_deg=4.0, theta_max_deg=78.0)

    # Target off-axis ultrasonic beam direction: (theta = 35 deg, phi = 30 deg)
    th_t, ph_t = np.radians(35.0), np.radians(30.0)
    u_t = np.array([np.sin(th_t) * np.cos(ph_t), np.sin(th_t) * np.sin(ph_t), np.cos(th_t)])
    ang_deg = np.degrees(np.arccos(np.clip(dirs @ u_t, -1.0, 1.0)))
    in_mask = jnp.asarray((ang_deg <= 14.0).astype(np.float64))
    out_mask = jnp.asarray((ang_deg > 14.0).astype(np.float64))
    sw = jnp.asarray(np.sqrt(np.clip(1.0 - dirs[:, 2] ** 2, 0.0, 1.0)))
    sw_in = (sw * in_mask) / jnp.sum(sw * in_mask)
    sw_out = (sw * out_mask) / jnp.sum(sw * out_mask)

    model = AcousticArray(n_spheres=n_spheres, k=k_mm, t_l=t_l, dirs=dirs)

    # Initial staggered ring of 12 spheres around a central 40 kHz transducer
    ang0 = np.linspace(0.0, 2.0 * np.pi, n_spheres, endpoint=False)
    pos0 = np.column_stack(
        [24.0 * np.cos(ang0), 24.0 * np.sin(ang0), np.where(np.arange(n_spheres) % 2 == 0, 10.0, 20.0)]
    )

    def cone_gain_db(I_rel):
        g = float(jnp.sum(sw_in * I_rel) / jnp.sum(sw_out * I_rel))
        return 10.0 * np.log10(max(g, 1e-12))

    def loss(pos_flat):
        p = pos_flat.reshape(n_spheres, 3)
        I_rel = model.intensity_ratio_jax(p)
        I_in = jnp.sum(sw_in * I_rel)
        I_out = jnp.sum(sw_out * I_rel)
        # Keep >= 2.5 mm air gap between 10 mm spheres and >= 13 mm from transducer
        diff = p[:, None, :] - p[None, :, :]
        dist = jnp.sqrt(jnp.sum(diff**2, axis=-1) + 1e-6)
        tri = jnp.triu(jnp.ones((n_spheres, n_spheres), dtype=bool), k=1)
        viol_pair = jnp.where(tri, jnp.maximum(12.5 - dist, 0.0), 0.0)
        dist_e = jnp.sqrt(jnp.sum(p**2, axis=-1) + 1e-6)
        viol_e = jnp.maximum(13.0 - dist_e, 0.0)
        pen = 0.5 * jnp.sum(viol_pair**2) + 0.5 * jnp.sum(viol_e**2)
        return -jnp.log((I_in + 1e-12) / (I_out + 1e-12)) + pen, I_rel

    vg = model.value_and_grad(loss, has_aux=True)

    def obj(x):
        (val, _), gr = vg(jnp.asarray(x, dtype=jnp.float64))
        return float(val), np.asarray(gr, dtype=np.float64)

    gain0_db = cone_gain_db(model.intensity_ratio_jax(jnp.asarray(pos0)))
    bounds = [(-38.0, 38.0), (-38.0, 38.0), (-8.0, 36.0)] * n_spheres
    res = minimize(obj, pos0.ravel(), method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": 25})
    pos_opt = res.x.reshape(n_spheres, 3)
    I_opt = model.intensity_ratio(pos_opt)
    gain_opt_db = cone_gain_db(jnp.asarray(I_opt))
    cl = AcousticArray.clearances(pos_opt, sphere_radius=sphere_r)

    print(f"=== Example 05: 3D-Printed 40 kHz PLA Acoustic Beamformer (N={n_spheres}, a={sphere_r} mm) ===")
    print(f"  Target beam   : theta = 35 deg, phi = 30 deg (lambda = {c_air / freq_hz * 1e3:.2f} mm)")
    print(
        f"  Cone gain     : {gain0_db:+.2f} dB -> {gain_opt_db:+.2f} dB (peak {10 * np.log10(I_opt.max()):+.2f} dB vs monopole)"
    )
    print(f"  Min air gap   : {cl['min_surface_gap']:.2f} mm | max radius: {cl['max_radius']:.1f} mm")
    print(f"  Evaluations   : {res.nfev} ({time.perf_counter() - t0:.2f} s)")


if __name__ == "__main__":
    main()
