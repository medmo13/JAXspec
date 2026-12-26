# API Reference

## Top-Level Exports (`jaxspec`)

- **Models & Solvers:** `PEDSetup`, `UnifiedPED`, `UnifiedPhD`, `PEDModel`, `PhDModel`, `PED`, `RtrPED`, `make_solver`, `make_rtr_model`, `SOLVERS`
- **Environment:** `check_env`, `get_cpu_device`, `require_gpu_device`
- **Physics & Diagnostics:** `check_mt_step` (plus submodules `jaxspec.physics.{atoms,potential,xc,phases,angular,propagator,thermal}`)
- **Geometry & Broadening:** `snell_refract_jax`, `gaussian_angular_broaden` (plus `hemisphere`, `theta_scan_eps_sets`, `movable_cluster_geometry`, `fixed_light`, `c3v_ops`, `c4v_ops`, `c6v_ops`, `average_domains`, `average_emitters`)
- **Inverse & UQ:** `chi`, `r_factor`, `poisson_nll`, `pair_distance_prior`, `minimize_lbfgs`, `multi_start_lbfgs`, `levenberg_marquardt`, `LayerFit`, `fisher_matrix`, `gauss_newton_cov`, `cramer_rao_bounds`, `fisher_eigenspectrum`
- **I/O & Plotting:** `from_ase`, `load_case`, `jaxspec.io.{msspec,edac,export}`, `jaxspec.viz` (`plot_cluster_3d`, `raytrace_cluster`, `ELEMENT_MATERIALS`, `plot_stereogram`, `plot_signed_diff`, `plot_theta_cut`)

## Core Parameter Dictionary (`model.params()`)

| Key | Shape / Type | Description |
| :--- | :--- | :--- |
| `pos` | `(N, 3)` float64 | Atomic coordinates in Ångström (absorber at index `0`) |
| `q` | scalar float64 | Real part of wave number $\tilde{k}$ ($\mathrm{\AA}^{-1}$) |
| `kappa` | scalar float64 | Imaginary attenuation part of $\tilde{k}$ ($\mathrm{\AA}^{-1}$) |
| `t_re`, `t_im` | `(N, lmax+1)` float64 | Real and imaginary parts of single-site $t_\ell$ |
| `U` | `(N,)` float64 | Mean-square thermal displacements $\langle u_j^2 \rangle$ ($\mathrm{\AA}^2$) |

## Key Helper Signatures

```python
UnifiedPED(setup, solver="lu", damping="complex", mixed=False, n_refine=1,
           pair_chunk=128, tol=1e-11, restart=60, maxiter=20, chunk_size=None)

from_ase(atoms, emitter=0, radius=6.0, shape="hemisphere", z_surf=None,
         z_min=None, z_max=None, lmax=6, return_setup=False)

plot_cluster_3d(ax, pos, roles=None, *, elev=20.0, azim=-32.0, bond_cut=2.75,
                arrows_world=None, ghost_pos=None, show_surface_ring=False,
                show_axes_triad=True, sphere_scale=1.05, width_px=720,
                height_px=640, ssaa=2, ao_strength=0.62, ground_shadow=True)

raytrace_cluster(pr, roles, *, width_px=800, height_px=800, xlim, ylim,
                 bond_pairs=None, arrows=None, ghost_pr=None,
                 surface_ring_pr=None, sphere_scale=1.0, bg_hex="#ffffff",
                 ssaa=2, ao_strength=0.58, ground_shadow=True)

pair_distance_prior(pos, pos_ref, r_cut=3.5, r_min_clash=1.2,
                    sigma_bond=0.15, clash_weight=10.0)

fisher_eigenspectrum(J, sigma, r_hat=None, rank_tol=1e-3)

snell_refract_jax(theta_out_rad, phi_rad, v0_ev, e_kin_ev)

gaussian_angular_broaden(I_2d, thetas_deg, phis_deg, fwhm_deg)
```
