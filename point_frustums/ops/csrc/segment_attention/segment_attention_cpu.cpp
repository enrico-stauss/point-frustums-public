#include "segment_attention/segment_attention.h"
#include "segment_attention/segment_attention_utils.h"
#include <ATen/Parallel.h>
#include <torch/extension.h>

namespace {

// Single-pass per-(segment, head) backward on CPU: computes dQ, dK and dV together without allocating a delta tensor or
// recomputing scores, exponentials and dropout masks twice. Each (s, h) owns its disjoint range [start, end) of
// grad_k/grad_v, so no atomics are needed. Only for segments that attend to themselves (without runs), where it takes
// about half the time of the two passes over the rows.
template <int D>
void BackwardSegmentCpu(const float *SA_RESTRICT grad_out, const float *SA_RESTRICT q, const float *SA_RESTRICT k,
                        const float *SA_RESTRICT v, const float *SA_RESTRICT out, const float *SA_RESTRICT lse,
                        float *SA_RESTRICT grad_q, float *SA_RESTRICT grad_k, float *SA_RESTRICT grad_v,
                        const int64_t start, const int64_t end, const int64_t h, const int64_t H, const float scale,
                        const float p_drop, const uint32_t seed) {
  for (int64_t j = start; j < end; ++j) {
    float *SA_RESTRICT dk_j = grad_k + (j * H + h) * D;
    float *SA_RESTRICT dv_j = grad_v + (j * H + h) * D;
    for (int d = 0; d < D; ++d) {
      dk_j[d] = 0.0f;
      dv_j[d] = 0.0f;
    }
  }
  const float inv_keep = p_drop > 0.0f ? 1.0f / (1.0f - p_drop) : 1.0f;
  const uint32_t h_hash = p_drop > 0.0f ? segment_attention::HashHead(seed, h) : 0U;
  for (int64_t i = start; i < end; ++i) {
    const int64_t row_i = (i * H + h) * D;
    float q_i[D];
    float do_i[D];
    float dq[D];
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    for (int d = 0; d < D; d += 4) {
      q_i[d] = q[row_i + d] * scale;
      q_i[d + 1] = q[row_i + d + 1] * scale;
      q_i[d + 2] = q[row_i + d + 2] * scale;
      q_i[d + 3] = q[row_i + d + 3] * scale;
      do_i[d] = grad_out[row_i + d];
      do_i[d + 1] = grad_out[row_i + d + 1];
      do_i[d + 2] = grad_out[row_i + d + 2];
      do_i[d + 3] = grad_out[row_i + d + 3];
      d0 += do_i[d] * out[row_i + d];
      d1 += do_i[d + 1] * out[row_i + d + 1];
      d2 += do_i[d + 2] * out[row_i + d + 2];
      d3 += do_i[d + 3] * out[row_i + d + 3];
      dq[d] = 0.0f;
      dq[d + 1] = 0.0f;
      dq[d + 2] = 0.0f;
      dq[d + 3] = 0.0f;
    }
    const float delta_i = (d0 + d1) + (d2 + d3);
    const float lse_i = lse[i * H + h];
    const uint32_t hi_hash = p_drop > 0.0f ? segment_attention::HashHeadQuery(h_hash, i) : 0U;
    for (int64_t j = start; j < end; ++j) {
      const int64_t row_j = (j * H + h) * D;
      const float *SA_RESTRICT k_j = k + row_j;
      const float *SA_RESTRICT v_j = v + row_j;
      float *SA_RESTRICT dk_j = grad_k + row_j;
      float *SA_RESTRICT dv_j = grad_v + row_j;
      float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
      float dp0 = 0.0f, dp1 = 0.0f, dp2 = 0.0f, dp3 = 0.0f;
      for (int d = 0; d < D; d += 4) {
        s0 += q_i[d] * k_j[d];
        s1 += q_i[d + 1] * k_j[d + 1];
        s2 += q_i[d + 2] * k_j[d + 2];
        s3 += q_i[d + 3] * k_j[d + 3];
        dp0 += do_i[d] * v_j[d];
        dp1 += do_i[d + 1] * v_j[d + 1];
        dp2 += do_i[d + 2] * v_j[d + 2];
        dp3 += do_i[d + 3] * v_j[d + 3];
      }
      const float s = (s0 + s1) + (s2 + s3);
      const float dp = (dp0 + dp1) + (dp2 + dp3);
      const float p = expf(s - lse_i);
      const float z = segment_attention::DropoutScaleFromQuery(hi_hash, j, p_drop, inv_keep);
      const float ds = p * (dp * z - delta_i);
      const float pz = p * z;
      for (int d = 0; d < D; ++d) {
        dq[d] += ds * k_j[d];
        dk_j[d] += ds * q_i[d];
        dv_j[d] += pz * do_i[d];
      }
    }
    for (int d = 0; d < D; ++d) {
      grad_q[row_i + d] = dq[d] * scale;
    }
  }
}

} // namespace

// One task per (head, point) row, rows of the same head and segment are adjacent

std::tuple<at::Tensor, at::Tensor> SegmentAttentionForwardCpu(const at::Tensor &q, const at::Tensor &k,
                                                              const at::Tensor &v, const at::Tensor &segment_ids,
                                                              const at::Tensor &cu_seqlens, const double scale,
                                                              const double dropout_p, const int64_t seed,
                                                              const std::optional<at::Tensor> &runs) {
  const int64_t N = q.size(0), H = q.size(1), D = q.size(2);
  at::Tensor out = at::empty_like(q);
  at::Tensor lse = at::empty({N, H}, q.options());
  if (N == 0 || H == 0) {
    return {out, lse};
  }
  const float *q_ = q.data_ptr<float>(), *k_ = k.data_ptr<float>(), *v_ = v.data_ptr<float>();
  const int64_t *segment = segment_ids.data_ptr<int64_t>(), *cu = cu_seqlens.data_ptr<int64_t>();
  const int64_t *runs_ = runs.has_value() ? runs->data_ptr<int64_t>() : cu;
  const int64_t n_runs = runs.has_value() ? runs->size(1) : 1, run_stride = runs.has_value() ? 2 * n_runs : 1;
  float *out_ = out.data_ptr<float>(), *lse_ = lse.data_ptr<float>();
  const float scale_ = static_cast<float>(scale), p_drop = static_cast<float>(dropout_p);
  const uint32_t seed_ = static_cast<uint32_t>(seed);
  SEGMENT_ATTENTION_DISPATCH_HEAD_DIM(D, [&] {
    at::parallel_for(0, N * H, 64, [&](int64_t begin, int64_t end) {
      for (int64_t row = begin; row < end; ++row) {
        const int64_t h = row / N, i = row % N;
        const int64_t s = segment[i];
        segment_attention::ForwardRow<kD>(q_, k_, v_, out_, lse_, i, h, runs_ + s * run_stride, n_runs, H, scale_,
                                          p_drop, seed_);
      }
    });
  });
  return {out, lse};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor>
SegmentAttentionBackwardCpu(const at::Tensor &grad_out, const at::Tensor &q, const at::Tensor &k, const at::Tensor &v,
                            const at::Tensor &out, const at::Tensor &lse, const at::Tensor &segment_ids,
                            const at::Tensor &cu_seqlens, const double scale, const double dropout_p,
                            const int64_t seed, const std::optional<at::Tensor> &runs) {
  const int64_t N = q.size(0), H = q.size(1), D = q.size(2);
  at::Tensor grad_q = at::empty_like(q), grad_k = at::empty_like(k), grad_v = at::empty_like(v);
  if (N == 0 || H == 0) {
    return {grad_q, grad_k, grad_v};
  }
  const int64_t S = cu_seqlens.size(0) - 1;
  const float *do_ = grad_out.data_ptr<float>(), *q_ = q.data_ptr<float>(), *k_ = k.data_ptr<float>(),
              *v_ = v.data_ptr<float>(), *out_ = out.data_ptr<float>(), *lse_ = lse.data_ptr<float>();
  const int64_t *cu = cu_seqlens.data_ptr<int64_t>();
  TORCH_CHECK(S >= 1 && cu[0] == 0 && cu[S] == N, "cu_seqlens must partition [0, N]");
  float *dq_ = grad_q.data_ptr<float>(), *dk_ = grad_k.data_ptr<float>(), *dv_ = grad_v.data_ptr<float>();
  const float scale_ = static_cast<float>(scale), p_drop = static_cast<float>(dropout_p);
  const uint32_t seed_ = static_cast<uint32_t>(seed);
  if (runs.has_value()) {
    // The keys of a segment belong to the queries of several segments: one task per row as on CUDA, without atomics
    const int64_t *segment = segment_ids.data_ptr<int64_t>(), *runs_ = runs->data_ptr<int64_t>();
    const int64_t n_runs = runs->size(1);
    at::Tensor delta = at::empty({N, H}, q.options());
    float *delta_ = delta.data_ptr<float>();
    SEGMENT_ATTENTION_DISPATCH_HEAD_DIM(D, [&] {
      at::parallel_for(0, N * H, 64, [&](int64_t begin, int64_t end) {
        for (int64_t row = begin; row < end; ++row) {
          const int64_t h = row / N, i = row % N;
          segment_attention::BackwardQueryRow<kD>(do_, q_, k_, v_, out_, lse_, delta_, dq_, i, h,
                                                  runs_ + segment[i] * 2 * n_runs, n_runs, H, scale_, p_drop, seed_);
        }
      });
      at::parallel_for(0, N * H, 64, [&](int64_t begin, int64_t end) {
        for (int64_t row = begin; row < end; ++row) {
          const int64_t h = row / N, j = row % N;
          segment_attention::BackwardKeyValueRow<kD>(do_, q_, k_, v_, lse_, delta_, dk_, dv_, j, h,
                                                     runs_ + segment[j] * 2 * n_runs, n_runs, H, scale_, p_drop, seed_);
        }
      });
    });
    return {grad_q, grad_k, grad_v};
  }
  SEGMENT_ATTENTION_DISPATCH_HEAD_DIM(D, [&] {
    // Frustum grids always produce thousands of small segments (4k-9k), never a single large segment, so S * H tasks
    // saturate CPU cores while letting each task own its [start, end) slice of grad_k/grad_v without atomics.
    at::parallel_for(0, S * H, 1, [&](int64_t begin, int64_t end) {
      for (int64_t sh = begin; sh < end; ++sh) {
        const int64_t s = sh / H, h = sh % H;
        BackwardSegmentCpu<kD>(do_, q_, k_, v_, out_, lse_, dq_, dk_, dv_, cu[s], cu[s + 1], h, H, scale_, p_drop,
                               seed_);
      }
    });
  });
  return {grad_q, grad_k, grad_v};
}
