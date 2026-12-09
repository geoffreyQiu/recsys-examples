// P0-i: are green contexts (SM partitions) usable on Eos (driver 535 + CUDA 13 forward compatibility)?
// Creates a green context with a small SM group, launches a wide kernel on its stream, and counts the distinct
// SMs that ran it. Build/run in the container:  nvcc -arch=sm_90 -o /tmp/p0i p0i_green.cu -lcuda && /tmp/p0i
#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <set>

#define CK(x)                                                                   \
  do {                                                                          \
    CUresult r_ = (x);                                                          \
    const char* s_ = nullptr;                                                   \
    cuGetErrorString(r_, &s_);                                                  \
    printf("%-60s -> %d %s\n", #x, (int)r_, r_ == CUDA_SUCCESS ? "OK" : (s_ ? s_ : "?")); \
    if (r_ != CUDA_SUCCESS) return 1;                                           \
  } while (0)

__global__ void smid_kernel(unsigned* out, long long spin_ns) {
  unsigned s;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(s));
  long long t0 = clock64();
  while (clock64() - t0 < spin_ns) {
  }
  if (threadIdx.x == 0) out[blockIdx.x] = s;
}

int main() {
  int drv = 0, rt = 0;
  CK(cuInit(0));
  cuDriverGetVersion(&drv);
  cudaRuntimeGetVersion(&rt);
  printf("driver API version %d, runtime %d\n", drv, rt);
  CUdevice dev;
  CK(cuDeviceGet(&dev, 0));
  CUdevResource sm = {};
  CK(cuDeviceGetDevResource(dev, &sm, CU_DEV_RESOURCE_TYPE_SM));
  printf("device SMs: %u\n", sm.sm.smCount);
  const unsigned want = 16;
  CUdevResource part = {}, rem = {};
  unsigned nGroups = 1;
  CK(cuDevSmResourceSplitByCount(&part, &nGroups, &sm, &rem, 0, want));
  printf("group: %u SMs (requested %u), remainder %u SMs\n", part.sm.smCount, want, rem.sm.smCount);
  CUdevResourceDesc desc;
  CK(cuDevResourceGenerateDesc(&desc, &part, 1));
  CUgreenCtx g;
  CK(cuGreenCtxCreate(&g, desc, dev, CU_GREEN_CTX_DEFAULT_STREAM));
  CUcontext ctx;
  CK(cuCtxFromGreenCtx(&ctx, g));
  CK(cuCtxSetCurrent(ctx));
  CUstream s;
  CK(cuGreenCtxStreamCreate(&s, g, CU_STREAM_NON_BLOCKING, 0));
  const int blocks = 1024;
  unsigned* d = nullptr;
  if (cudaMalloc(&d, blocks * sizeof(unsigned)) != cudaSuccess) { printf("cudaMalloc failed\n"); return 1; }
  smid_kernel<<<blocks, 128, 0, (cudaStream_t)s>>>(d, 200000);
  cudaError_t e = cudaStreamSynchronize((cudaStream_t)s);
  printf("kernel on green-context stream: %s\n", cudaGetErrorString(e));
  unsigned h[blocks];
  cudaMemcpy(h, d, sizeof(h), cudaMemcpyDeviceToHost);
  std::set<unsigned> used(h, h + blocks);
  printf("distinct SMs used by %d blocks: %zu (group size %u) -> green contexts %s\n", blocks, used.size(),
         part.sm.smCount, used.size() <= part.sm.smCount ? "WORK (partition respected)" : "do NOT confine the kernel");
  cuGreenCtxDestroy(g);
  return 0;
}
