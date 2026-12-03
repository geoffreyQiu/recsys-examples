#ifdef WITH_PYBIND11
#include <pybind11/pybind11.h>
#include <torch/extension.h>
#endif
#include <vector>
#include <tuple>
#include <torch/library.h>
#include <ATen/ATen.h>
#include <algorithm>

void concat_2D_jagged_tensors_cuda_forward(
    const std::vector<at::Tensor>& values_list,
    const std::vector<at::Tensor>& offsets_list,
    int seqlen_per_block,
    int max_seqlen,
    int total_blocks,
    int blocks,
    int threads,
    at::Tensor workload_offset,
    at::Tensor merged_values,
    at::Tensor merged_offsets);

void concat_2D_jagged_tensors_cuda_backward(
    at::Tensor grad_output,
    at::Tensor grad_lengths,
    int seqlen_per_block,
    int max_seqlen,
    int total_blocks,
    int blocks,
    int threads,
    at::Tensor workload_offset,
    const std::vector<at::Tensor>& grad_inputs,
    const std::vector<at::Tensor>& offsets_list,
    at::Tensor merged_offsets);

void hstu_preprocess_interleave_cuda(
    const at::Tensor& item_values,
    const at::Tensor& action_values,
    at::Tensor& output_values,
    const at::Tensor& meta,
    int64_t batch_size);

void compute_block_workloads_cuda(
    const std::vector<at::Tensor>& offsets_list,
    int seqlen_per_block,
    int max_seqlen,
    at::Tensor block_workloads);

void concat_2D_jagged_tensors_forward(
    const std::vector<at::Tensor>& values_list,
    const std::vector<at::Tensor>& offsets_list,
    int64_t seqlen_per_block,
    int64_t max_seqlen,
    int64_t total_blocks,
    int64_t blocks,
    int64_t threads,
    at::Tensor workload_offset,
    at::Tensor merged_values,
    at::Tensor merged_offsets) {

    assert(merged_values.defined());
    assert(merged_values.dtype() == values_list[0].dtype());

    concat_2D_jagged_tensors_cuda_forward(
        values_list,
        offsets_list,
        (int)seqlen_per_block,
        (int)max_seqlen,
        (int)total_blocks,
        (int)blocks,
        (int)threads,
        workload_offset,
        merged_values,
        merged_offsets);
}

void concat_2D_jagged_tensors_backward(
    at::Tensor grad_output,
    at::Tensor grad_lengths,
    int64_t seqlen_per_block,
    int64_t max_seqlen,
    int64_t total_blocks,
    int64_t blocks,
    int64_t threads,
    at::Tensor workload_offset,
    std::vector<at::Tensor> grad_inputs,
    const std::vector<at::Tensor>& offsets_list,
    at::Tensor merged_offsets) {
    concat_2D_jagged_tensors_cuda_backward(
        grad_output,
        grad_lengths,
        (int)seqlen_per_block,
        (int)max_seqlen,
        (int)total_blocks,
        (int)blocks,
        (int)threads,
        workload_offset,
        grad_inputs,
        offsets_list,
        merged_offsets);
}

void compute_block_workloads(
    const std::vector<at::Tensor>& offsets_list,
    int64_t seqlen_per_block,
    int64_t max_seqlen,
    at::Tensor block_workloads) {
    compute_block_workloads_cuda(
        offsets_list,
        (int)seqlen_per_block,
        (int)max_seqlen,
        block_workloads);
}

void concat_2D_jagged_tensors_fwd_exportable(
    const std::vector<at::Tensor>& values_list,
    const std::vector<at::Tensor>& offsets_list,
    int64_t seqlen_per_block,
    int64_t max_seqlen,
    const at::Tensor& total_blocks,
    const at::Tensor& blocks,
    int64_t threads,
    at::Tensor workload_offset,
    at::Tensor merged_values,
    at::Tensor merged_offsets) {

    assert(merged_values.defined());
    assert(merged_values.dtype() == values_list[0].dtype());

    concat_2D_jagged_tensors_cuda_forward(
        values_list,
        offsets_list,
        (int)seqlen_per_block,
        (int)max_seqlen,
        (int)total_blocks.item<int>(),
        (int)blocks.item<int>(),
        (int)threads,
        workload_offset,
        merged_values,
        merged_offsets);
}

namespace {

void check_preprocess_inputs(
    const at::Tensor& item_values,
    const at::Tensor& item_lengths,
    const at::Tensor& action_values,
    const at::Tensor& action_lengths,
    const at::Tensor& num_candidates) {
    TORCH_CHECK(item_values.is_cuda(), "item_values must be a CUDA tensor");
    TORCH_CHECK(action_values.is_cuda(), "action_values must be a CUDA tensor");
    TORCH_CHECK(action_values.device() == item_values.device(),
                "item and action values must be on the same CUDA device");
    TORCH_CHECK(item_values.dim() == 2, "item_values must be 2D");
    TORCH_CHECK(action_values.dim() == 2, "action_values must be 2D");
    TORCH_CHECK(action_lengths.dim() == 1, "action_lengths must be 1D");
    TORCH_CHECK(item_lengths.dim() == 1, "item_lengths must be 1D");
    TORCH_CHECK(num_candidates.dim() == 1, "num_candidates must be 1D");
    TORCH_CHECK(item_values.size(1) == action_values.size(1), "item/action embedding dims must match");
    TORCH_CHECK(item_lengths.size(0) == action_lengths.size(0), "item/action length batch sizes must match");
    TORCH_CHECK(item_lengths.size(0) == num_candidates.size(0), "num_candidates batch size must match");
}

// Interleaves item/action histories and appends the candidates, using host
// copies of the per-sample item lengths, action lengths and candidate counts.
// Every size and offset is computed on the host; the outputs are on the device.
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> preprocess_with_host_lengths(
    const at::Tensor& item_values,
    const at::Tensor& action_values,
    const int64_t* item_lengths,
    const int64_t* action_lengths,
    const int64_t* num_candidates,
    int64_t batch_size) {
    std::vector<int64_t> item_offsets(batch_size + 1, 0);
    std::vector<int64_t> action_offsets(batch_size + 1, 0);
    std::vector<int64_t> output_lengths(batch_size);
    std::vector<int64_t> output_offsets(batch_size + 1, 0);
    std::vector<int64_t> candidate_offsets(batch_size + 1, 0);
    for (int64_t b = 0; b < batch_size; ++b) {
        TORCH_CHECK(num_candidates[b] >= 0, "num_candidates must be non-negative");
        TORCH_CHECK(item_lengths[b] >= num_candidates[b],
                    "item history lengths must be non-negative after removing candidates");
        TORCH_CHECK(action_lengths[b] >= num_candidates[b],
                    "action history lengths must be non-negative after removing candidates");
        TORCH_CHECK(item_lengths[b] <= item_values.size(0) - item_offsets[b],
                    "item lengths exceed the number of item rows");
        TORCH_CHECK(action_lengths[b] <= action_values.size(0) - action_offsets[b],
                    "action lengths exceed the number of action rows");
        const int64_t history_len = item_lengths[b] - num_candidates[b];
        const int64_t action_history_len = action_lengths[b] - num_candidates[b];
        const int64_t extra_action_len = action_lengths[b] - item_lengths[b];
        TORCH_CHECK(extra_action_len == 0 || extra_action_len == 1,
                    "each action length must equal item length or item length + 1");
        item_offsets[b + 1] = item_offsets[b] + item_lengths[b];
        action_offsets[b + 1] = action_offsets[b] + action_lengths[b];
        output_lengths[b] = history_len + action_history_len + num_candidates[b];
        output_offsets[b + 1] = output_offsets[b] + output_lengths[b];
        candidate_offsets[b + 1] = candidate_offsets[b] + num_candidates[b];
    }
    // Everything the device needs in one pinned buffer and one non-blocking copy:
    // the kernel's per-sample metadata, then the output lengths, output offsets
    // and candidate offsets (returned as views of that copy). Each returned view
    // starts 16-byte aligned: compiler-generated kernels reading them may assume it.
    const auto aligned = [](int64_t elements) { return (elements + 1) / 2 * 2; };
    const int64_t meta_size = batch_size * 6;
    const int64_t lengths_start = meta_size;
    const int64_t offsets_start = aligned(lengths_start + batch_size);
    const int64_t candidates_start = aligned(offsets_start + batch_size + 1);
    auto host = at::empty({candidates_start + batch_size + 1},
                          at::TensorOptions().dtype(at::kLong).pinned_memory(true));
    auto* m = host.data_ptr<int64_t>();
    for (int64_t b = 0; b < batch_size; ++b) {
        m[b * 6 + 0] = item_offsets[b];
        m[b * 6 + 1] = action_offsets[b];
        m[b * 6 + 2] = item_lengths[b] - num_candidates[b];
        m[b * 6 + 3] = num_candidates[b];
        m[b * 6 + 4] = output_offsets[b];
        m[b * 6 + 5] = action_lengths[b] - item_lengths[b];
    }
    std::fill(m + lengths_start, m + candidates_start + batch_size + 1, int64_t{0});
    std::copy(output_lengths.begin(), output_lengths.end(), m + lengths_start);
    std::copy(output_offsets.begin(), output_offsets.end(), m + offsets_start);
    std::copy(candidate_offsets.begin(), candidate_offsets.end(), m + candidates_start);
    const auto device_buffer = host.to(item_values.device(), /*non_blocking=*/true);
    auto output_values =
        at::empty({output_offsets[batch_size], item_values.size(1)}, item_values.options());
    hstu_preprocess_interleave_cuda(item_values.contiguous(),
                                    action_values.to(item_values.scalar_type()).contiguous(),
                                    output_values, device_buffer.narrow(0, 0, meta_size),
                                    batch_size);
    return std::make_tuple(output_values,
                           device_buffer.narrow(0, lengths_start, batch_size),
                           device_buffer.narrow(0, offsets_start, batch_size + 1),
                           device_buffer.narrow(0, candidates_start, batch_size + 1));
}

at::Tensor host_long(const at::Tensor& tensor, const char* name, int64_t batch_size) {
    TORCH_CHECK(tensor.device().is_cpu(), name, " must be a CPU tensor");
    TORCH_CHECK(tensor.dim() == 1 && tensor.size(0) == batch_size, name, " must have shape [",
                batch_size, "]");
    return tensor.to(at::kLong).contiguous();
}

}  // namespace

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> hstu_inference_preprocess(
    const at::Tensor& item_values,
    const at::Tensor& item_lengths,
    const at::Tensor& action_values,
    const at::Tensor& action_lengths,
    const at::Tensor& num_candidates) {
    check_preprocess_inputs(item_values, item_lengths, action_values, action_lengths, num_candidates);
    TORCH_CHECK(item_lengths.is_cuda(), "item_lengths must be a CUDA tensor");
    TORCH_CHECK(action_lengths.is_cuda(), "action_lengths must be a CUDA tensor");
    TORCH_CHECK(num_candidates.is_cuda(), "num_candidates must be a CUDA tensor");
    // One device-to-host copy of the three length vectors; see
    // hstu_inference_preprocess_host for callers that already hold them.
    const int64_t batch_size = item_lengths.size(0);
    const auto lengths_host =
        at::stack({item_lengths.to(at::kLong), action_lengths.to(at::kLong),
                   num_candidates.to(at::kLong)})
            .cpu();
    const int64_t* lengths = lengths_host.data_ptr<int64_t>();
    auto result = preprocess_with_host_lengths(item_values, action_values, lengths,
                                               lengths + batch_size, lengths + 2 * batch_size,
                                               batch_size);
    // The original device-lengths operator exposes int32 candidate offsets.
    std::get<3>(result) = std::get<3>(result).to(at::kInt);
    return result;
}

// hstu_inference_preprocess with host copies of the lengths: no device-to-host
// copy. The device length tensors are accepted for symmetry and shape checks.
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> hstu_inference_preprocess_host(
    const at::Tensor& item_values,
    const at::Tensor& item_lengths,
    const at::Tensor& action_values,
    const at::Tensor& action_lengths,
    const at::Tensor& num_candidates,
    const at::Tensor& item_lengths_host,
    const at::Tensor& action_lengths_host,
    const at::Tensor& num_candidates_host) {
    check_preprocess_inputs(item_values, item_lengths, action_values, action_lengths, num_candidates);
    const int64_t batch_size = item_lengths.size(0);
    const auto items = host_long(item_lengths_host, "item_lengths_host", batch_size);
    const auto actions = host_long(action_lengths_host, "action_lengths_host", batch_size);
    const auto candidates = host_long(num_candidates_host, "num_candidates_host", batch_size);
    return preprocess_with_host_lengths(item_values, action_values, items.data_ptr<int64_t>(),
                                        actions.data_ptr<int64_t>(),
                                        candidates.data_ptr<int64_t>(), batch_size);
}

TORCH_LIBRARY_FRAGMENT(hstu_cuda_ops, m) {
    m.def("concat_2D_jagged_tensors_forward(Tensor[] values_list, Tensor[] offsets_list, int seqlen_per_block, int max_seqlen, int total_blocks, int blocks, int threads, Tensor workload_offset, Tensor(a!) merged_values, Tensor(b!) merged_offsets) -> ()");
    m.def("concat_2D_jagged_tensors_backward(Tensor grad_output, Tensor grad_lengths, int seqlen_per_block, int max_seqlen, int total_blocks, int blocks, int threads, Tensor workload_offset, Tensor(a!)[] grad_inputs, Tensor[] offsets_list, Tensor merged_offsets) -> ()");
    m.def("compute_block_workloads(Tensor[] offsets_list, int seqlen_per_block, int max_seqlen, Tensor(a!) block_workloads) -> ()");
    m.def("concat_2D_jagged_tensors_fwd_exportable(Tensor[] values_list, Tensor[] offsets_list, int seqlen_per_block, int max_seqlen, Tensor total_blocks, Tensor blocks, int threads, Tensor workload_offset, Tensor(a!) merged_values, Tensor(b!) merged_offsets) -> ()");
    m.def("hstu_inference_preprocess(Tensor item_values, Tensor item_lengths, Tensor action_values, Tensor action_lengths, Tensor num_candidates) -> (Tensor, Tensor, Tensor, Tensor)");
    m.def("hstu_inference_preprocess_host(Tensor item_values, Tensor item_lengths, Tensor action_values, Tensor action_lengths, Tensor num_candidates, Tensor item_lengths_host, Tensor action_lengths_host, Tensor num_candidates_host) -> (Tensor, Tensor, Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(hstu_cuda_ops, CUDA, m) {
    m.impl("concat_2D_jagged_tensors_forward", &concat_2D_jagged_tensors_forward);
    m.impl("concat_2D_jagged_tensors_backward", &concat_2D_jagged_tensors_backward);
    m.impl("compute_block_workloads", &compute_block_workloads);
    m.impl("concat_2D_jagged_tensors_fwd_exportable", &concat_2D_jagged_tensors_fwd_exportable);
    m.impl("hstu_inference_preprocess", &hstu_inference_preprocess);
    m.impl("hstu_inference_preprocess_host", &hstu_inference_preprocess_host);
}

// Keep a minimal pybind11 module so `import hstu_cuda_ops` continues to work
// as the mechanism to load this shared library and trigger TORCH_LIBRARY registration.
#ifdef WITH_PYBIND11
PYBIND11_MODULE(hstu_cuda_ops, m) {}
#endif
