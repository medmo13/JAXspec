# Solvers & GPU Acceleration

All four backends implement the identical `UnifiedPED` interface, consuming the same `PEDSetup` and supporting complex-argument damping, Debye–Waller mean-square displacements, and reverse-mode differentiation.

| Solver | Method | Precision | Device | Typical Regime |
| :--- | :--- | :--- | :--- | :--- |
| `lu` | Direct LU + custom Wirtinger VJP | FP64 / mixed FP32+FP64 | CPU | Reference oracle ($n \lesssim 8{,}000$), CI, finite-difference checks |
| `gpu_lu` | cuSOLVER LU + host FP64 iterative refinement | FP32 factor + FP64 refine | CUDA (`libdmsgpu.so`) | Fast dense solves ($n \lesssim 18{,}000$) |
| `gmres` | Matrix-free Rehr–Albers RTR–GMRES | FP64 | CPU | Memory-constrained workstations without CUDA |
| `gmres_gpu` | Chunked matrix-free Rehr–Albers RTR–GMRES | FP64 | CUDA (JAX) | Large clusters ($n > 18{,}000$ up to $n = 49{,}005$) |

## Switching Backends

```python
from jaxspec import UnifiedPED

model = UnifiedPED(setup, solver="gmres_gpu", damping="complex", tol=1e-11, restart=60, maxiter=20)
I, info = model.forward_with_info()
print(f"GMRES converged={info['converged']} in {info['iters']} iters (res={info['max_rel_res']:.1e})")
```

## Memory Tuning on 4 GB GPUs

- Set `chunk_size` on `UnifiedPED(..., solver="gmres_gpu", chunk_size=...)` to bound peak VRAM during pair-wise Rehr–Albers matrix-vector products.
- Export `XLA_PYTHON_CLIENT_PREALLOCATE=false` so JAX allocates buffers on demand.
- Build the optional cuSOLVER library with `make gpu-lib` when using `solver="gpu_lu"`.
