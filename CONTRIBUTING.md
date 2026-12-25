# Contributing to JAXspec

Contributions, bug reports, and feature requests are welcome via GitHub Issues and Pull Requests.

## Development Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[ase,plot,test]"
make test-cpu
```

## Verification Guidelines
- Maintain double-precision (`jax_enable_x64 = True`) numerical accuracy across all scattering and gradient routines.
- Verify any new differentiable physics or observable operator against central finite differences (`< 1e-8` relative error) and physical symmetry invariants ($\mathrm{SO}(3)$ rotation, rigid translation, and point-group operations).
- Ensure `make test-cpu` (and `make test-gpu` when modifying CUDA/GPU code paths) passes with zero warnings before opening a pull request.
