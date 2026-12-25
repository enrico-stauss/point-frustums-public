#include "segment_attention/segment_attention_utils.h"
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <optional>
#include <tuple>

// One thread per (head, point) row. The rows are ordered head-major, so the threads of a warp mostly belong to the
// same segment and read the same keys at the same time (broadcast loads).
//
// The runs of segment s start at runs + s * run_stride. Without a table of runs, these are the pairs of adjacent
// elements of cu_seqlens (a stride of 1), so each segment attends to itself.

template <int D>
__global__ void SegmentAttentionForwardKernel(const float *__restrict__ q, const float *__restrict__ k,
                                              const float *__restrict__ v, const int64_t *__restrict__ segment,
                                              const int64_t *__restrict__ runs, const int64_t run_stride,
                                              const int64_t n_runs, const int64_t N, const int64_t H, const float scale,
                                              const float p_drop, const uint32_t seed, float *__restrict__ out,
                                              float *__restrict__ lse) {
  const int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= N * H) {
    return;
  }
  const int64_t h = row / N, i = row % N;
  const int64_t s = segment[i];
  segment_attention::ForwardRow<D>(q, k, v, out, lse, i, h, runs + s * run_stride, n_runs, H, scale, p_drop, seed);
}

template <int D>
__global__ void SegmentAttentionBackwardQueryKernel(const float *__restrict__ grad_out, const float *__restrict__ q,
                                                    const float *__restrict__ k, const float *__restrict__ v,
                                                    const float *__restrict__ out, const float *__restrict__ lse,
                                                    const int64_t *__restrict__ segment,
                                                    const int64_t *__restrict__ runs, const int64_t run_stride,
                                                    const int64_t n_runs, const int64_t N, const int64_t H,
                                                    const float scale, const float p_drop, const uint32_t seed,
                                                    float *__restrict__ delta, float *__restrict__ grad_q) {
  const int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= N * H) {
    return;
  }
  const int64_t h = row / N, i = row % N;
  const int64_t s = segment[i];
  segment_attention::BackwardQueryRow<D>(grad_out, q, k, v, out, lse, delta, grad_q, i, h, runs + s * run_stride,
                                         n_runs, H, scale, p_drop, seed);
}

template <int D>
__global__ void SegmentAttentionBackwardKeyValueKernel(const float *__restrict__ grad_out, const float *__restrict__ q,
                                                       const float *__restrict__ k, const float *__restrict__ v,
                                                       const float *__restrict__ lse, const float *__restrict__ delta,
                                                       const int64_t *__restrict__ segment,
                                                       const int64_t *__restrict__ runs, const int64_t run_stride,
                                                       const int64_t n_runs, const int64_t N, const int64_t H,
                                                       const float scale, const float p_drop, const uint32_t seed,
                                                       float *__restrict__ grad_k, float *__restrict__ grad_v) {
  const int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= N * H) {
    return;
  }
  const int64_t h = row / N, j = row % N;
  const int64_t s = segment[j];
  segment_attention::BackwardKeyValueRow<D>(grad_out, q, k, v, lse, delta, grad_k, grad_v, j, h, runs + s * run_stride,
                                            n_runs, H, scale, p_drop, seed);
}

#define SEGMENT_ATTENTION_CUDA_DISPATCH(HEAD_DIM, KERNEL, GRID, BLOCK, STREAM, ...)                                    \
  switch (HEAD_DIM) {                                                                                                  \
  case 4:                                                                                                              \
    KERNEL<4><<<GRID, BLOCK, 0, STREAM>>>(__VA_ARGS__);                                                                \
    break;                                                                                                             \
  case 8:                                                                                                              \
    KERNEL<8><<<GRID, BLOCK, 0, STREAM>>>(__VA_ARGS__);                                                                \
    break;                                                                                                             \
  case 16:                                                                                                             \
    KERNEL<16><<<GRID, BLOCK, 0, STREAM>>>(__VA_ARGS__);                                                               \
    break;                                                                                                             \
  case 32:                                                                                                             \
    KERNEL<32><<<GRID, BLOCK, 0, STREAM>>>(__VA_ARGS__);                                                               \
    break;                                                                                                             \
  case 64:                                                                                                             \
    KERNEL<64><<<GRID, BLOCK, 0, STREAM>>>(__VA_ARGS__);                                                               \
    break;                                                                                                             \
  default:                                                                                                             \
    TORCH_CHECK(false, "Unsupported head dimension ", HEAD_DIM);                                                       \
  }

std::tuple<at::Tensor, at::Tensor> SegmentAttentionForwardCuda(const at::Tensor &q, const at::Tensor &k,
                                                               const at::Tensor &v, const at::Tensor &segment_ids,
                                                               const at::Tensor &cu_seqlens, const double scale,
                                                               const double dropout_p, const int64_t seed,
                                                               const std::optional<at::Tensor> &runs) {
  at::TensorArg q_t{q, "q", 1}, k_t{k, "k", 2}, v_t{v, "v", 3}, seg_t{segment_ids, "segment_ids", 4},
      cu_t{cu_seqlens, "cu_seqlens", 5};
  at::checkAllSameGPU("SegmentAttentionForwardCuda", {q_t, k_t, v_t, seg_t, cu_t});

  at::cuda::CUDAGuard device_guard(q.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int64_t N = q.size(0), H = q.size(1), D = q.size(2);
  at::Tensor out = at::empty_like(q);
  at::Tensor lse = at::empty({N, H}, q.options());
  if (N == 0 || H == 0) {
    return {out, lse};
  }
  const int64_t *runs_ = runs.has_value() ? runs->data_ptr<int64_t>() : cu_seqlens.data_ptr<int64_t>();
  const int64_t n_runs = runs.has_value() ? runs->size(1) : 1, run_stride = runs.has_value() ? 2 * n_runs : 1;
  const int threads = 128;
  const int64_t blocks = (N * H + threads - 1) / threads;
  SEGMENT_ATTENTION_CUDA_DISPATCH(D, SegmentAttentionForwardKernel, blocks, threads, stream, q.data_ptr<float>(),
                                  k.data_ptr<float>(), v.data_ptr<float>(), segment_ids.data_ptr<int64_t>(), runs_,
                                  run_stride, n_runs, N, H, static_cast<float>(scale), static_cast<float>(dropout_p),
                                  static_cast<uint32_t>(seed), out.data_ptr<float>(), lse.data_ptr<float>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {out, lse};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor>
SegmentAttentionBackwardCuda(const at::Tensor &grad_out, const at::Tensor &q, const at::Tensor &k, const at::Tensor &v,
                             const at::Tensor &out, const at::Tensor &lse, const at::Tensor &segment_ids,
                             const at::Tensor &cu_seqlens, const double scale, const double dropout_p,
                             const int64_t seed, const std::optional<at::Tensor> &runs) {
  at::TensorArg go_t{grad_out, "grad_out", 1}, q_t{q, "q", 2}, k_t{k, "k", 3}, v_t{v, "v", 4}, out_t{out, "out", 5},
      lse_t{lse, "lse", 6}, seg_t{segment_ids, "segment_ids", 7}, cu_t{cu_seqlens, "cu_seqlens", 8};
  at::checkAllSameGPU("SegmentAttentionBackwardCuda", {go_t, q_t, k_t, v_t, out_t, lse_t, seg_t, cu_t});

  at::cuda::CUDAGuard device_guard(q.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int64_t N = q.size(0), H = q.size(1), D = q.size(2);
  at::Tensor grad_q = at::empty_like(q), grad_k = at::empty_like(k), grad_v = at::empty_like(v);
  if (N == 0 || H == 0) {
    return {grad_q, grad_k, grad_v};
  }
  at::Tensor delta = at::empty({N, H}, q.options());
  const int64_t *runs_ = runs.has_value() ? runs->data_ptr<int64_t>() : cu_seqlens.data_ptr<int64_t>();
  const int64_t n_runs = runs.has_value() ? runs->size(1) : 1, run_stride = runs.has_value() ? 2 * n_runs : 1;
  const int threads = 128;
  const int64_t blocks = (N * H + threads - 1) / threads;
  const float scale_ = static_cast<float>(scale), p_drop = static_cast<float>(dropout_p);
  const uint32_t seed_ = static_cast<uint32_t>(seed);
  SEGMENT_ATTENTION_CUDA_DISPATCH(D, SegmentAttentionBackwardQueryKernel, blocks, threads, stream,
                                  grad_out.data_ptr<float>(), q.data_ptr<float>(), k.data_ptr<float>(),
                                  v.data_ptr<float>(), out.data_ptr<float>(), lse.data_ptr<float>(),
                                  segment_ids.data_ptr<int64_t>(), runs_, run_stride, n_runs, N, H, scale_, p_drop,
                                  seed_, delta.data_ptr<float>(), grad_q.data_ptr<float>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  SEGMENT_ATTENTION_CUDA_DISPATCH(D, SegmentAttentionBackwardKeyValueKernel, blocks, threads, stream,
                                  grad_out.data_ptr<float>(), q.data_ptr<float>(), k.data_ptr<float>(),
                                  v.data_ptr<float>(), lse.data_ptr<float>(), delta.data_ptr<float>(),
                                  segment_ids.data_ptr<int64_t>(), runs_, run_stride, n_runs, N, H, scale_, p_drop,
                                  seed_, grad_k.data_ptr<float>(), grad_v.data_ptr<float>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {grad_q, grad_k, grad_v};
}
