# Quickstart

The complete executed walkthrough lives in [`notebooks/01_jaxspec_complete_guide.ipynb`](https://github.com/medmo13/JAXspec/blob/main/notebooks/01_jaxspec_complete_guide.ipynb) (also runnable directly on [Google Colab](https://colab.research.google.com/github/medmo13/JAXspec/blob/main/notebooks/01_jaxspec_complete_guide.ipynb)).

## Forward Simulation

```python
import jax
import numpy as np
from ase.build import fcc100
from jaxspec import PEDSetup, UnifiedPED, from_ase
from jaxspec.observables.geometry import theta_scan_eps_sets
from jaxspec.physics.phases import tl_from_delta

jax.config.update("jax_enable_x64", True)

slab = fcc100("Cu", size=(5, 5, 5), a=3.615, vacuum=8.0)
z_vals = np.unique(np.round(slab.get_positions()[:, 2], 4))
layer2 = np.where(np.isclose(slab.get_positions()[:, 2], z_vals[-2], atol=0.05))[0]
i_em = int(layer2[len(layer2) // 2])
# Flat-top surface hemisphere (z <= z_surf, ||r - (x_e, y_e, z_surf)|| <= 4.8 A)
clu = from_ase(slab, emitter=i_em, radius=4.8, shape="hemisphere")
t_cu = tl_from_delta([0.45, -0.82, 0.55, 0.18])
dirs, pols = theta_scan_eps_sets(np.linspace(0.0, 60.0, 21), phi_deg=0.0, th_light_deg=-55.0)

setup = PEDSetup(
    pos=clu["pos"],
    lmax=[3] * len(clu["pos"]),
    t=[t_cu] * len(clu["pos"]),
    k=7.0 + 0.08j,
    li=0,
    rad=(0.0, 1.0),
    dirs=dirs,
    pols=pols,
    gamma=0.08,
    z_top=clu["z_top"] + 0.5,
    rad_convention="exact",
)

model = UnifiedPED(setup, solver="lu", damping="complex")
I_fwd = model.forward()
```

## Reverse-Mode Adjoint Gradient & Inversion

```python
import jax.numpy as jnp
from jaxspec import pair_distance_prior

p0 = model.params()
pos_ref = p0["pos"]

def loss(I, p):
    return 0.5 * jnp.sum((I - I_fwd) ** 2) + 0.05 * pair_distance_prior(p["pos"], pos_ref)

val, grads = model.value_and_grad(loss, argnames=("pos", "q", "kappa"))(p0)
print("dL/dpos shape:", grads["pos"].shape)
```

Switch solvers by changing one argument: `solver="lu"`, `"gpu_lu"`, `"gmres"`, or `"gmres_gpu"`.

## Standalone Scripts in `examples/`

```bash
.venv/bin/python examples/01_forward_4solvers.py      # 4-solver parity & timing
.venv/bin/python examples/02_inverse_ad_fit.py        # L-BFGS-B fit + Gauss-Newton sigma
.venv/bin/python examples/03_real_data_blg_demo.py    # Bilayer graphene demo
.venv/bin/python examples/04_v04_features_demo.py     # SR phases, MT step, UnifiedPhD, priors
```
