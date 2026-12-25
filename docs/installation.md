# Installation

JAXspec requires **Python 3.11+** and supports CPU-only workstations, Google Colab, and NVIDIA CUDA 12 GPUs.

=== "CPU (recommended start)"

    ```bash
    git clone https://github.com/medmo13/JAXspec.git
    cd JAXspec
    python3 -m venv .venv
    .venv/bin/pip install -e ".[ase,plot,test]"
    ```

=== "NVIDIA CUDA 12 (GPU)"

    ```bash
    git clone https://github.com/medmo13/JAXspec.git
    cd JAXspec
    python3 -m venv .venv
    .venv/bin/pip install -e ".[ase,plot,test]"
    .venv/bin/pip install "jax[cuda12]"
    make gpu-lib
    ```

    `make gpu-lib` auto-detects your GPU compute capability via `nvidia-smi` and compiles `jaxspec/algorithms/gpu/libdmsgpu.so` for `solver="gpu_lu"`. Pass `GPU_ARCH=<cc>` explicitly if cross-compiling inside a container.

=== "Google Colab"

    Run in the first cell of a notebook (select CPU or T4/A100 GPU runtime):

    ```python
    !pip install -q "git+https://github.com/medmo13/JAXspec.git#egg=jaxspec[ase,plot]"
    ```

    Or open the pre-executed [Beginner Guide notebook](https://colab.research.google.com/github/medmo13/JAXspec/blob/main/notebooks/01_jaxspec_complete_guide.ipynb) directly.

## Runtime Environment Variables

On GPUs with limited VRAM (such as 4 GB laptop GPUs), disable upfront XLA preallocation and cap BLAS threads:

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENBLAS_NUM_THREADS=4
export OMP_NUM_THREADS=4
```

## Verifying Your Installation

```bash
.venv/bin/python -c "from jaxspec import check_env; check_env()"
```

Always enable 64-bit precision before constructing JAX arrays:

```python
import jax
jax.config.update("jax_enable_x64", True)
```
