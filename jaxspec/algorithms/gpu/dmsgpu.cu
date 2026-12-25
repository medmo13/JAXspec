// GPU complex64 LU for the multiple-scattering matrix: factor once, keep the factors on the GPU, solve many times
// (A X = B and A^T X = B) with the same factors.  The host matrix is row-major n x n; cuSOLVER reads the same buffer as the
// column-major matrix M = A^T, so  A X = B  is  M^T X = B  (op T)  and  A^T X = B  is  M X = B  (op N); no transposition is made.
// Right-hand sides and solutions are column-major n x nrhs host buffers.  Handles are integers; the oldest factors are evicted when
// the GPU memory is needed (a 4 GB card holds one factor of order ~16000).
// Build: make gpu-lib (auto-detects sm_XX)
#include <cuda_runtime.h>
#include <cusolverDn.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <list>
#include <map>
#include <mutex>

struct Fac { cuComplex *A; int64_t *piv; int *info; int n; };
static std::mutex g_mtx;
static std::map<int64_t, Fac> tab;
static std::list<int64_t> order;               // oldest first
static int64_t next_id = 1;
static cusolverDnHandle_t hdl = nullptr;
static cusolverDnParams_t prm = nullptr;
static char err[256] = "";

static int fail(const char *what, int code) { std::snprintf(err, sizeof err, "%s (code %d)", what, code); return code ? code : -1; }

static int init() {
  if (hdl) return 0;
  if (cusolverDnCreate(&hdl) != CUSOLVER_STATUS_SUCCESS) return fail("cusolverDnCreate", 1);
  if (cusolverDnCreateParams(&prm) != CUSOLVER_STATUS_SUCCESS) {
    cusolverDnDestroy(hdl); hdl = nullptr; prm = nullptr;
    return fail("cusolverDnCreateParams", 1);
  }
  return 0;
}

static void drop(int64_t id) {
  auto it = tab.find(id); if (it == tab.end()) return;
  cudaFree(it->second.A); cudaFree(it->second.piv); cudaFree(it->second.info);
  tab.erase(it); order.remove(id);
}

extern "C" const char *dms_gpu_error() { std::lock_guard<std::mutex> lk(g_mtx); return err; }

extern "C" int dms_gpu_free(int64_t id) { std::lock_guard<std::mutex> lk(g_mtx); drop(id); return 0; }

extern "C" int dms_gpu_free_all() { std::lock_guard<std::mutex> lk(g_mtx); while (!order.empty()) drop(order.front()); return 0; }

extern "C" int dms_gpu_free_bytes(size_t *freeb, size_t *totalb) {
  std::lock_guard<std::mutex> lk(g_mtx);
  return cudaMemGetInfo(freeb, totalb) == cudaSuccess ? 0 : 1;
}

extern "C" int dms_gpu_alive() { std::lock_guard<std::mutex> lk(g_mtx); return (int)tab.size(); }

extern "C" int dms_gpu_factor(const void *A_host, int n, int64_t *out) {
  std::lock_guard<std::mutex> lk(g_mtx);
  if (n <= 0) return fail("invalid matrix order", 1);
  if (int r = init()) return r;
  size_t bytes = (size_t)n * (size_t)n * sizeof(cuComplex);
  size_t piv_bytes = (size_t)n * sizeof(int64_t);
  size_t wd = 0, wh = 0;
  cusolverStatus_t bs = cusolverDnXgetrf_bufferSize(hdl, prm, n, n, CUDA_C_32F, nullptr, n, CUDA_C_32F, &wd, &wh);
  if (bs != CUSOLVER_STATUS_SUCCESS) return fail("cusolverDnXgetrf_bufferSize", 5);
  size_t need = bytes + piv_bytes + sizeof(int) + wd;
  size_t freeb = 0, totalb = 0, margin = (size_t)256 << 20;
  if (cudaMemGetInfo(&freeb, &totalb) != cudaSuccess) return fail("cudaMemGetInfo", 2);
  while (freeb < need + margin && !order.empty()) {
    drop(order.front());
    if (cudaMemGetInfo(&freeb, &totalb) != cudaSuccess) return fail("cudaMemGetInfo", 2);
  }
  if (freeb < need) return fail("not enough GPU memory for matrix and cuSOLVER workspace", 2);
  Fac f{nullptr, nullptr, nullptr, n};
  if (cudaMalloc(&f.A, bytes) || cudaMalloc(&f.piv, piv_bytes) || cudaMalloc(&f.info, sizeof(int))) {
    cudaFree(f.A); cudaFree(f.piv); cudaFree(f.info); return fail("cudaMalloc of the factor", 3); }
  if (cudaMemcpy(f.A, A_host, bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
    cudaFree(f.A); cudaFree(f.piv); cudaFree(f.info); return fail("copy to the GPU", 4); }
  // Re-query with actual device pointer if required by CUDA runtime
  size_t wd2 = wd, wh2 = wh;
  if (cusolverDnXgetrf_bufferSize(hdl, prm, n, n, CUDA_C_32F, f.A, n, CUDA_C_32F, &wd2, &wh2) != CUSOLVER_STATUS_SUCCESS) {
    cudaFree(f.A); cudaFree(f.piv); cudaFree(f.info); return fail("cusolverDnXgetrf_bufferSize(ptr)", 5); }
  wd = wd2; wh = wh2;
  void *ws = nullptr, *whp = nullptr;
  if (wd && cudaMalloc(&ws, wd) != cudaSuccess) {
    cudaFree(f.A); cudaFree(f.piv); cudaFree(f.info); return fail("cudaMalloc of the workspace", 5); }
  if (wh) {
    whp = std::malloc(wh);
    if (!whp) { cudaFree(ws); cudaFree(f.A); cudaFree(f.piv); cudaFree(f.info); return fail("host malloc of workspace", 5); }
  }
  cusolverStatus_t s = cusolverDnXgetrf(hdl, prm, n, n, CUDA_C_32F, f.A, n, f.piv, CUDA_C_32F, ws, wd, whp, wh, f.info);
  cudaError_t sync_err = cudaDeviceSynchronize();
  int hi = 0;
  cudaError_t cp_err = cudaMemcpy(&hi, f.info, sizeof(int), cudaMemcpyDeviceToHost);
  if (ws) cudaFree(ws);
  if (whp) std::free(whp);
  if (sync_err != cudaSuccess || cp_err != cudaSuccess) {
    cudaFree(f.A); cudaFree(f.piv); cudaFree(f.info); return fail("getrf sync/memcpy failed", 6); }
  if (s != CUSOLVER_STATUS_SUCCESS || hi != 0) {
    cudaFree(f.A); cudaFree(f.piv); cudaFree(f.info); return fail("getrf failed (singular matrix?)", 6 + hi); }
  int64_t id = next_id++; tab[id] = f; order.push_back(id); *out = id;
  return 0;
}

extern "C" int dms_gpu_solve(int64_t id, int trans, const void *B_host, int nrhs, void *X_host) {
  std::lock_guard<std::mutex> lk(g_mtx);
  auto it = tab.find(id);
  if (it == tab.end()) return fail("factor handle not found (freed or evicted)", 20);
  Fac &f = it->second; int n = f.n; size_t bb = (size_t)n * (size_t)nrhs * sizeof(cuComplex);
  cuComplex *dB = nullptr;
  if (cudaMalloc(&dB, bb) != cudaSuccess) return fail("cudaMalloc of the right-hand side", 21);
  if (cudaMemcpy(dB, B_host, bb, cudaMemcpyHostToDevice) != cudaSuccess) {
    cudaFree(dB); return fail("cudaMemcpy H2D rhs failed", 21); }
  cusolverStatus_t s = cusolverDnXgetrs(hdl, prm, trans ? CUBLAS_OP_N : CUBLAS_OP_T, n, nrhs, CUDA_C_32F, f.A, n, f.piv, CUDA_C_32F, dB, n, f.info);
  cudaError_t sync_err = cudaDeviceSynchronize();
  int hi = 0;
  cudaError_t info_err = cudaMemcpy(&hi, f.info, sizeof(int), cudaMemcpyDeviceToHost);
  if (s != CUSOLVER_STATUS_SUCCESS || sync_err != cudaSuccess || info_err != cudaSuccess || hi != 0) {
    cudaFree(dB); return fail("getrs failed", 22); }
  cudaError_t d2h_err = cudaMemcpy(X_host, dB, bb, cudaMemcpyDeviceToHost);
  cudaFree(dB);
  if (d2h_err != cudaSuccess) return fail("cudaMemcpy D2H solution failed", 23);
  return 0;
}
