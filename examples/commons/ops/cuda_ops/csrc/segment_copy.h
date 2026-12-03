// Copies of several ranges of 1-D device tensors in one kernel launch.
#pragma once

#include <ATen/ATen.h>

#include <cstdint>
#include <vector>

namespace hstu_segment_copy {

// One range: `length` elements from src[src_offset] to dst[dst_offset].
struct Segment {
  int64_t src_offset;
  int64_t dst_offset;
  int64_t length;
};

// Ranges of one source tensor copied into one destination tensor. Both are
// contiguous, on the same CUDA device, with the same element type.
struct SegmentCopy {
  at::Tensor src;
  at::Tensor dst;
  std::vector<Segment> segments;
};

// Runs all copies on the current stream, usually with one kernel launch.
// Adjacent ranges are merged first.
void copy_segments(const std::vector<SegmentCopy>& copies);

// Rounds `count` elements of `element_size` bytes up so that a range
// starting after them begins at a 16-byte offset (compiler-generated kernels
// may assume 16-byte aligned tensor data).
inline int64_t align_elements(int64_t count, int64_t element_size) {
  const int64_t per_16 = element_size >= 16 ? 1 : 16 / element_size;
  return (count + per_16 - 1) / per_16 * per_16;
}

}  // namespace hstu_segment_copy
