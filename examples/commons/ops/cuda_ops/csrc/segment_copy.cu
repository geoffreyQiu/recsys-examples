// Copies of several ranges of 1-D device tensors in one kernel launch, used by
// the host-lengths operators in place of narrow + cat / clone (one launch
// instead of one copy or concatenation per tensor).

#include "segment_copy.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include <algorithm>

namespace hstu_segment_copy {
namespace {

constexpr int kMaxSegments = 96;  // per launch, across all copies
constexpr int kThreads = 256;

struct LaunchArgs {
  const char* src[kMaxSegments];
  char* dst[kMaxSegments];
  int64_t length[kMaxSegments];  // elements
  int32_t element_size[kMaxSegments];
};

template <typename T>
__device__ __forceinline__ void copy_range(const char* src, char* dst, int64_t n, int64_t first,
                                           int64_t stride) {
  const T* s = reinterpret_cast<const T*>(src);
  T* d = reinterpret_cast<T*>(dst);
  for (int64_t i = first; i < n; i += stride) d[i] = s[i];
}

// blockIdx.y selects the range, blockIdx.x/threadIdx.x stride over it.
__global__ void segment_copy_kernel(const __grid_constant__ LaunchArgs args) {
  const int seg = blockIdx.y;
  const int64_t first = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const int64_t n = args.length[seg];
  switch (args.element_size[seg]) {
    case 8: copy_range<uint64_t>(args.src[seg], args.dst[seg], n, first, stride); break;
    case 4: copy_range<uint32_t>(args.src[seg], args.dst[seg], n, first, stride); break;
    case 2: copy_range<uint16_t>(args.src[seg], args.dst[seg], n, first, stride); break;
    default:
      copy_range<uint8_t>(args.src[seg], args.dst[seg], n * args.element_size[seg], first,
                          stride);
      break;
  }
}

}  // namespace

void copy_segments(const std::vector<SegmentCopy>& copies) {
  LaunchArgs args{};
  int count = 0;
  int64_t longest = 0;
  c10::DeviceIndex device = -1;
  auto launch = [&]() {
    if (count == 0) return;
    const int64_t blocks_x = std::min<int64_t>(std::max<int64_t>((longest + kThreads * 4 - 1) / (kThreads * 4), 1), 64);
    const c10::cuda::CUDAGuard guard(device);
    const auto stream = at::cuda::getCurrentCUDAStream(device);
    segment_copy_kernel<<<dim3(static_cast<unsigned>(blocks_x), static_cast<unsigned>(count)), kThreads, 0,
                          stream.stream()>>>(args);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    args = LaunchArgs{};
    count = 0;
    longest = 0;
  };
  for (const auto& copy : copies) {
    TORCH_CHECK(copy.src.is_cuda() && copy.dst.is_cuda(), "copy_segments: CUDA tensors expected");
    TORCH_CHECK(copy.src.is_contiguous() && copy.dst.is_contiguous(),
                "copy_segments: contiguous tensors expected");
    TORCH_CHECK(copy.src.scalar_type() == copy.dst.scalar_type(),
                "copy_segments: source and destination types differ");
    TORCH_CHECK(device < 0 || (copy.src.get_device() == device && copy.dst.get_device() == device),
                "copy_segments: all tensors must be on one device");
    device = copy.src.get_device();
    TORCH_CHECK(copy.dst.get_device() == device, "copy_segments: all tensors must be on one device");
    const int64_t element_size = static_cast<int64_t>(copy.src.element_size());
    const int64_t src_numel = copy.src.numel();
    const int64_t dst_numel = copy.dst.numel();
    const char* src_base = static_cast<const char*>(copy.src.data_ptr());
    char* dst_base = static_cast<char*>(copy.dst.data_ptr());
    // Merge ranges that continue the previous one in both tensors.
    std::vector<Segment> merged;
    merged.reserve(copy.segments.size());
    for (const auto& s : copy.segments) {
      TORCH_CHECK(s.length >= 0 && s.src_offset >= 0 && s.dst_offset >= 0 &&
                      s.src_offset + s.length <= src_numel && s.dst_offset + s.length <= dst_numel,
                  "copy_segments: range out of bounds");
      if (s.length == 0) continue;
      if (!merged.empty() && merged.back().src_offset + merged.back().length == s.src_offset &&
          merged.back().dst_offset + merged.back().length == s.dst_offset) {
        merged.back().length += s.length;
      } else {
        merged.push_back(s);
      }
    }
    for (const auto& s : merged) {
      if (count == kMaxSegments) launch();
      args.src[count] = src_base + s.src_offset * element_size;
      args.dst[count] = dst_base + s.dst_offset * element_size;
      args.length[count] = s.length;
      args.element_size[count] = static_cast<int32_t>(element_size);
      longest = std::max(longest, s.length);
      ++count;
    }
  }
  launch();
}

}  // namespace hstu_segment_copy
