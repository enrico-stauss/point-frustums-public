#pragma once
#include "utils/pytorch3d_cutils.h"
#include <optional>
#include <torch/extension.h>
#include <tuple>

// Exact attention within segments of a packed sequence (see segment_attention_utils.h)
//
// Args:
//     q, k, v: float32 tensors of shape (N, H, D), sorted by segment, D in {4, 8, 16, 32, 64}
//     segment_ids: int64 tensor of shape (N,), the segment of each point
//     cu_seqlens: int64 tensor of shape (S + 1,), the start of each segment and N
//     scale: the scale of the scores, usually 1 / sqrt(D)
//     dropout_p, seed: dropout on the attention probabilities, reproduced in the backward pass by the seed
//     runs: optional int64 tensor of shape (S, R, 2), the ranges [begin, end) of points that the points of each segment
//         attend to instead of their own segment, see segment_attention_utils.h for what must hold
// Returns:
//     out: (N, H, D)
//     lse: (N, H) the log-sum-exp of the scores, required by the backward pass

std::tuple<at::Tensor, at::Tensor> SegmentAttentionForwardCpu(const at::Tensor &q, const at::Tensor &k,
                                                              const at::Tensor &v, const at::Tensor &segment_ids,
                                                              const at::Tensor &cu_seqlens, double scale,
                                                              double dropout_p, int64_t seed,
                                                              const std::optional<at::Tensor> &runs);

std::tuple<at::Tensor, at::Tensor, at::Tensor>
SegmentAttentionBackwardCpu(const at::Tensor &grad_out, const at::Tensor &q, const at::Tensor &k, const at::Tensor &v,
                            const at::Tensor &out, const at::Tensor &lse, const at::Tensor &segment_ids,
                            const at::Tensor &cu_seqlens, double scale, double dropout_p, int64_t seed,
                            const std::optional<at::Tensor> &runs);

std::tuple<at::Tensor, at::Tensor> SegmentAttentionForwardCuda(const at::Tensor &q, const at::Tensor &k,
                                                               const at::Tensor &v, const at::Tensor &segment_ids,
                                                               const at::Tensor &cu_seqlens, double scale,
                                                               double dropout_p, int64_t seed,
                                                               const std::optional<at::Tensor> &runs);

std::tuple<at::Tensor, at::Tensor, at::Tensor>
SegmentAttentionBackwardCuda(const at::Tensor &grad_out, const at::Tensor &q, const at::Tensor &k, const at::Tensor &v,
                             const at::Tensor &out, const at::Tensor &lse, const at::Tensor &segment_ids,
                             const at::Tensor &cu_seqlens, double scale, double dropout_p, int64_t seed,
                             const std::optional<at::Tensor> &runs);

inline void SegmentAttentionCheckInputs(const at::Tensor &q, const at::Tensor &k, const at::Tensor &v,
                                        const at::Tensor &segment_ids, const at::Tensor &cu_seqlens,
                                        const double dropout_p, const std::optional<at::Tensor> &runs) {
  TORCH_CHECK(q.dim() == 3 && q.sizes() == k.sizes() && q.sizes() == v.sizes(), "q, k, v must be of shape (N, H, D)");
  TORCH_CHECK(q.scalar_type() == at::kFloat && k.scalar_type() == at::kFloat && v.scalar_type() == at::kFloat,
              "q, k, v must be float32");
  TORCH_CHECK(segment_ids.dim() == 1 && segment_ids.size(0) == q.size(0), "segment_ids must be of shape (N,)");
  TORCH_CHECK(cu_seqlens.dim() == 1 && cu_seqlens.size(0) >= 1, "cu_seqlens must be 1D with at least 1 element");
  TORCH_CHECK(segment_ids.scalar_type() == at::kLong && cu_seqlens.scalar_type() == at::kLong,
              "segment_ids and cu_seqlens must be int64");
  if (runs.has_value()) {
    TORCH_CHECK(runs->dim() == 3 && runs->size(0) == cu_seqlens.size(0) - 1 && runs->size(2) == 2,
                "runs must be of shape (S, R, 2)");
    TORCH_CHECK(runs->scalar_type() == at::kLong, "runs must be int64");
    TORCH_CHECK(runs->device() == q.device(), "runs must be on the device of q");
  }
  TORCH_CHECK(dropout_p >= 0.0 && dropout_p < 1.0, "dropout_p must be in [0, 1)");
  const int64_t D = q.size(2);
  TORCH_CHECK(D == 4 || D == 8 || D == 16 || D == 32 || D == 64, "The head dimension must be one of 4, 8, 16, 32, 64");
}

inline void SegmentAttentionCheckBackwardInputs(const at::Tensor &grad_out, const at::Tensor &q, const at::Tensor &out,
                                                const at::Tensor &lse) {
  TORCH_CHECK(grad_out.sizes() == q.sizes() && grad_out.scalar_type() == at::kFloat,
              "grad_out must be float32 of shape (N, H, D)");
  TORCH_CHECK(out.sizes() == q.sizes() && out.scalar_type() == at::kFloat, "out must be float32 of shape (N, H, D)");
  TORCH_CHECK(lse.dim() == 2 && lse.size(0) == q.size(0) && lse.size(1) == q.size(1) && lse.scalar_type() == at::kFloat,
              "lse must be float32 of shape (N, H)");
}

// Calls FN<D>() for the runtime head dimension
#define SEGMENT_ATTENTION_DISPATCH_HEAD_DIM(HEAD_DIM, ...)                                                             \
  [&] {                                                                                                                \
    switch (HEAD_DIM) {                                                                                                \
    case 4: {                                                                                                          \
      constexpr int kD = 4;                                                                                            \
      return __VA_ARGS__();                                                                                            \
    }                                                                                                                  \
    case 8: {                                                                                                          \
      constexpr int kD = 8;                                                                                            \
      return __VA_ARGS__();                                                                                            \
    }                                                                                                                  \
    case 16: {                                                                                                         \
      constexpr int kD = 16;                                                                                           \
      return __VA_ARGS__();                                                                                            \
    }                                                                                                                  \
    case 32: {                                                                                                         \
      constexpr int kD = 32;                                                                                           \
      return __VA_ARGS__();                                                                                            \
    }                                                                                                                  \
    case 64: {                                                                                                         \
      constexpr int kD = 64;                                                                                           \
      return __VA_ARGS__();                                                                                            \
    }                                                                                                                  \
    default:                                                                                                           \
      TORCH_CHECK(false, "Unsupported head dimension ", HEAD_DIM);                                                     \
    }                                                                                                                  \
  }()

inline std::tuple<at::Tensor, at::Tensor> SegmentAttentionForward(const at::Tensor &q, const at::Tensor &k,
                                                                  const at::Tensor &v, const at::Tensor &segment_ids,
                                                                  const at::Tensor &cu_seqlens, double scale,
                                                                  double dropout_p, int64_t seed,
                                                                  const std::optional<at::Tensor> &runs) {
  SegmentAttentionCheckInputs(q, k, v, segment_ids, cu_seqlens, dropout_p, runs);
  const std::optional<at::Tensor> runs_ = runs.has_value() ? std::make_optional(runs->contiguous()) : std::nullopt;
  if (q.is_cuda() || k.is_cuda() || v.is_cuda() || segment_ids.is_cuda() || cu_seqlens.is_cuda()) {
#if defined(WITH_CUDA) || defined(WITH_HIP)
    CHECK_CUDA(q);
    CHECK_CUDA(k);
    CHECK_CUDA(v);
    CHECK_CUDA(segment_ids);
    CHECK_CUDA(cu_seqlens);
    return SegmentAttentionForwardCuda(q.contiguous(), k.contiguous(), v.contiguous(), segment_ids.contiguous(),
                                       cu_seqlens.contiguous(), scale, dropout_p, seed, runs_);
#else
    AT_ERROR("Not compiled with GPU support.");
#endif
  }
  TORCH_CHECK(q.is_cpu() && k.is_cpu() && v.is_cpu() && segment_ids.is_cpu() && cu_seqlens.is_cpu(),
              "All inputs to segment_attention_forward must be CPU or CUDA tensors");
  return SegmentAttentionForwardCpu(q.contiguous(), k.contiguous(), v.contiguous(), segment_ids.contiguous(),
                                    cu_seqlens.contiguous(), scale, dropout_p, seed, runs_);
}

inline std::tuple<at::Tensor, at::Tensor, at::Tensor>
SegmentAttentionBackward(const at::Tensor &grad_out, const at::Tensor &q, const at::Tensor &k, const at::Tensor &v,
                         const at::Tensor &out, const at::Tensor &lse, const at::Tensor &segment_ids,
                         const at::Tensor &cu_seqlens, double scale, double dropout_p, int64_t seed,
                         const std::optional<at::Tensor> &runs) {
  SegmentAttentionCheckInputs(q, k, v, segment_ids, cu_seqlens, dropout_p, runs);
  const std::optional<at::Tensor> runs_ = runs.has_value() ? std::make_optional(runs->contiguous()) : std::nullopt;
  SegmentAttentionCheckBackwardInputs(grad_out, q, out, lse);
  if (grad_out.is_cuda() || q.is_cuda() || k.is_cuda() || v.is_cuda() || out.is_cuda() || lse.is_cuda() ||
      segment_ids.is_cuda() || cu_seqlens.is_cuda()) {
#if defined(WITH_CUDA) || defined(WITH_HIP)
    CHECK_CUDA(grad_out);
    CHECK_CUDA(q);
    CHECK_CUDA(k);
    CHECK_CUDA(v);
    CHECK_CUDA(out);
    CHECK_CUDA(lse);
    CHECK_CUDA(segment_ids);
    CHECK_CUDA(cu_seqlens);
    return SegmentAttentionBackwardCuda(grad_out.contiguous(), q.contiguous(), k.contiguous(), v.contiguous(),
                                        out.contiguous(), lse.contiguous(), segment_ids.contiguous(),
                                        cu_seqlens.contiguous(), scale, dropout_p, seed, runs_);
#else
    AT_ERROR("Not compiled with GPU support.");
#endif
  }
  TORCH_CHECK(grad_out.is_cpu() && q.is_cpu() && k.is_cpu() && v.is_cpu() && out.is_cpu() && lse.is_cpu() &&
                  segment_ids.is_cpu() && cu_seqlens.is_cpu(),
              "All inputs to segment_attention_backward must be CPU or CUDA tensors");
  return SegmentAttentionBackwardCpu(grad_out.contiguous(), q.contiguous(), k.contiguous(), v.contiguous(),
                                     out.contiguous(), lse.contiguous(), segment_ids.contiguous(),
                                     cu_seqlens.contiguous(), scale, dropout_p, seed, runs_);
}
