.PHONY: gpu-lib format lint typecheck test-cpu test-gpu clean

PYTHON ?= python3
NVCC ?= nvcc
GPU_ARCH ?= $(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -d '.')

gpu-lib:
	@case "$(GPU_ARCH)" in ''|*[!0-9]*) echo "No valid NVIDIA GPU compute_cap detected (got '$(GPU_ARCH)'); pass GPU_ARCH=86 explicitly."; exit 1;; esac
	$(NVCC) -O2 -std=c++17 -arch=sm_$(GPU_ARCH) -Xcompiler=-fPIC -shared \
		jaxspec/algorithms/gpu/dmsgpu.cu -o jaxspec/algorithms/gpu/libdmsgpu.so -lcusolver -lcudart
	@echo "Built jaxspec/algorithms/gpu/libdmsgpu.so for sm_$(GPU_ARCH)"

format:
	ruff format jaxspec tests

lint:
	ruff check jaxspec tests
	ruff format --check jaxspec tests

typecheck:
	pyright jaxspec

test-cpu:
	CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 $(PYTHON) -m pytest -q

test-gpu:
	XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 $(PYTHON) -m pytest -q

clean:
	rm -f jaxspec/algorithms/gpu/libdmsgpu.so
