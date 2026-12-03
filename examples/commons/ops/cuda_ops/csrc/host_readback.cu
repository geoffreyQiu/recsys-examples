// Host readback of small device tensors through mapped pinned memory.
//
// A device-to-host cudaMemcpy runs on a copy engine. While another process
// (the FlexKV server publishing KV pages to its CPU tier) keeps the
// device-to-host copy engine busy, such a copy waits behind that queue, and the
// host thread waiting for it cannot launch the next kernels. Here a kernel
// writes the bytes into pinned host memory instead: the writes leave through
// the SMs, not a copy engine, so they do not queue behind other contexts'
// copies.

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <torch/library.h>

#include <cstdint>
#include <vector>

namespace {

constexpr int kMaxMappedCopies = 16;

struct MappedCopyArgs {
  const uint8_t* src[kMaxMappedCopies];
  uint8_t* dst[kMaxMappedCopies];
  int64_t bytes[kMaxMappedCopies];
};

// One block per tensor; 8-byte words when both ends are 8-byte aligned.
__global__ void mapped_copy_kernel(MappedCopyArgs args) {
  const int i = blockIdx.x;
  const uint8_t* src = args.src[i];
  uint8_t* dst = args.dst[i];
  const int64_t bytes = args.bytes[i];
  int64_t done = 0;
  if (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 7) == 0) {
    const int64_t words = bytes / 8;
    const auto* src_words = reinterpret_cast<const uint64_t*>(src);
    auto* dst_words = reinterpret_cast<uint64_t*>(dst);
    for (int64_t w = threadIdx.x; w < words; w += blockDim.x) dst_words[w] = src_words[w];
    done = words * 8;
  }
  for (int64_t b = done + threadIdx.x; b < bytes; b += blockDim.x) dst[b] = src[b];
}

// Returns host copies of `tensors`. CUDA tensors (all on one device) are
// copied by one kernel into pinned host tensors, then the current stream is
// synchronized; CPU tensors are cloned. Intended for small tensors (sizes,
// lengths, logits).
std::vector<at::Tensor> to_host_mapped(const std::vector<at::Tensor>& tensors) {
  std::vector<at::Tensor> out(tensors.size());
  std::vector<at::Tensor> sources;  // contiguous device sources, alive until the sync
  MappedCopyArgs args{};
  int count = 0;
  c10::DeviceIndex device = -1;
  for (size_t i = 0; i < tensors.size(); ++i) {
    const auto& tensor = tensors[i];
    if (!tensor.is_cuda()) {
      out[i] = tensor.clone(at::MemoryFormat::Contiguous);
      continue;
    }
    TORCH_CHECK(device < 0 || device == tensor.get_device(),
                "to_host_mapped: all CUDA tensors must be on one device");
    device = tensor.get_device();
    auto source = tensor.contiguous();
    auto host = at::empty(source.sizes(),
                          source.options().device(at::kCPU).pinned_memory(true));
    out[i] = host;
    if (source.nbytes() == 0) continue;
    TORCH_CHECK(count < kMaxMappedCopies, "to_host_mapped: at most ", kMaxMappedCopies,
                " CUDA tensors per call");
    void* mapped = nullptr;
    // Pinned memory from cudaHostAlloc is mapped into the device address space
    // under unified addressing.
    C10_CUDA_CHECK(cudaHostGetDevicePointer(&mapped, host.data_ptr(), 0));
    args.src[count] = static_cast<const uint8_t*>(source.data_ptr());
    args.dst[count] = static_cast<uint8_t*>(mapped);
    args.bytes[count] = static_cast<int64_t>(source.nbytes());
    sources.push_back(std::move(source));
    ++count;
  }
  if (count == 0) return out;
  const c10::cuda::CUDAGuard guard(device);
  const auto stream = at::cuda::getCurrentCUDAStream(device);
  mapped_copy_kernel<<<count, 128, 0, stream.stream()>>>(args);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  // The kernel's writes to mapped memory are visible to the host once it has
  // completed and the host has synchronized with it.
  C10_CUDA_CHECK(cudaStreamSynchronize(stream.stream()));
  return out;
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(hstu_cuda_ops, m) {
  m.def("to_host_mapped(Tensor[] tensors) -> Tensor[]");
}

TORCH_LIBRARY_IMPL(hstu_cuda_ops, CPU, m) {
  m.impl("to_host_mapped", &to_host_mapped);
}

TORCH_LIBRARY_IMPL(hstu_cuda_ops, CUDA, m) {
  m.impl("to_host_mapped", &to_host_mapped);
}
