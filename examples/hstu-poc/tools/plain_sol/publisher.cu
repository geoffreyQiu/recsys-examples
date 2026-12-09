#include <cuda_runtime.h>
#include <stdint.h>

__device__ __forceinline__ uint64_t now_ns() {
  uint64_t n;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(n));
  return n;
}

__global__ void publish(const uint64_t* start, const uint64_t* deadlines,
                        uint64_t* progress, uint64_t* observed, int layers, int steps) {
  uint64_t epoch = 0;
  const uint64_t timeout = now_ns() + 2000000000ULL;
  while (epoch == 0 && now_ns() < timeout)
    asm volatile("ld.acquire.sys.global.u64 %0,[%1];" : "=l"(epoch) : "l"(start) : "memory");
  for (int layer = 0; layer < layers; ++layer) {
    for (int step = 0; step < steps; ++step) {
      const int index = layer * steps + step;
      const uint64_t target = epoch + deadlines[index];
      while (now_ns() < target) {}
      const uint64_t flag = (1ULL << 32) | (step+1 == steps ? 0x7fffffffull : step+1);
      asm volatile("st.release.sys.global.u64 [%0],%1;" :: "l"(progress+layer), "l"(flag) : "memory");
      observed[index] = now_ns();
    }
  }
}

extern "C" int launch_pub(cudaStream_t stream, const uint64_t* start, const uint64_t* deadlines,
                           uint64_t* progress, uint64_t* observed, int layers, int steps) {
  publish<<<1,1,0,stream>>>(start, deadlines, progress, observed, layers, steps);
  return static_cast<int>(cudaGetLastError());
}
