#pragma once
#ifndef __METAL_VERSION__
#include <math.h>
#include <stdint.h>
#endif

// Exact attention within segments of a packed sequence (block-diagonal attention, as with the xFormers
// BlockDiagonalMask or flash attention "varlen"), shared by the CPU, CUDA and Metal implementations.
//
// Layout: the points are sorted by segment (frustum) and packed without padding; q, k, v, out and the gradients are
// [N, H, D], lse and delta are [N, H]. Point i attends to all points j of its segment [cu_seqlens[s], cu_seqlens[s+1]).
//
// More generally, the points of a segment attend to a list of runs, i.e. ranges [begin, end) of points, given as n_runs
// pairs (begin, end). The own segment is one run (the pair cu_seqlens[s], cu_seqlens[s+1]); the points of a frustum and
// of its neighbors on the grid are a few. A run may be empty, and the runs of a segment must not overlap. The relation
// must be symmetric (i attends to j if and only if j attends to i): the backward pass of a key j then finds the queries
// i that attend to it in the runs of its own segment.
//
// Each thread processes one (point, head) row and loops over the keys of its runs with an online softmax (as flash
// attention does), so neither the forward nor the backward pass stores the attention matrix: the memory is O(N * H * D)
// and independent of the segment sizes. The backward pass recomputes the probabilities from the log-sum-exp (lse) of
// the forward pass:
//   dQ row i:  dq_i = scale * sum_j P_ij * (Z_ij * dO_i . v_j - delta_i) * k_j
//   dK/dV row j: dv_j = sum_i P_ij * Z_ij * dO_i,  dk_j = scale * sum_i P_ij * (Z_ij * dO_i . v_j - delta_i) * q_i
// with delta_i = dO_i . O_i and Z_ij the (rescaled) dropout mask. Both run without atomics.
//
// Dropout on the attention probabilities uses a counter-based hash of (seed, head, i, j), so the backward pass
// reproduces the mask of the forward pass without storing it.

#ifdef __CUDACC__
#define SA_HOST_DEVICE __host__ __device__ __forceinline__
#else
#define SA_HOST_DEVICE inline
#endif

#ifdef __METAL_VERSION__
#define SA_GLOBAL device
#define SA_RESTRICT
#define SA_EXP(x) exp(x)
#define SA_LOG(x) log(x)
typedef long sa_long;
typedef uint sa_uint;
#else
#define SA_GLOBAL
#if defined(_MSC_VER)
#define SA_RESTRICT __restrict
#else
#define SA_RESTRICT __restrict__
#endif
#define SA_EXP(x) expf(x)
#define SA_LOG(x) logf(x)
typedef int64_t sa_long;
typedef uint32_t sa_uint;
#endif

namespace segment_attention {

// Integer hash with good avalanche properties (lowbias32 by Chris Wellons)
SA_HOST_DEVICE sa_uint Hash(sa_uint x) {
  x ^= x >> 16;
  x *= 0x7feb352dU;
  x ^= x >> 15;
  x *= 0x846ca68bU;
  x ^= x >> 16;
  return x;
}

SA_HOST_DEVICE sa_uint HashHead(const sa_uint seed, const sa_long h) {
  return Hash(seed ^ Hash(static_cast<sa_uint>(h) + 0x9e3779b9U));
}

SA_HOST_DEVICE sa_uint HashHeadQuery(const sa_uint h_hash, const sa_long i) {
  return Hash(h_hash ^ static_cast<sa_uint>(i));
}

// Dropout multiplier Z_ij of the probability P_ij: 0 if dropped, else inv_keep = 1 / (1 - p_drop)
SA_HOST_DEVICE float DropoutScaleFromQuery(const sa_uint hi_hash, const sa_long j, const float p_drop,
                                           const float inv_keep) {
  if (p_drop <= 0.0f) {
    return 1.0f;
  }
  const sa_uint x = Hash(hi_hash + static_cast<sa_uint>(j) * 0x85ebca6bU);
  // Uniform in [0, 1) with 24 bits
  const float u = static_cast<float>(x >> 8) * (1.0f / 16777216.0f);
  return u < p_drop ? 0.0f : inv_keep;
}

SA_HOST_DEVICE float DropoutScale(const sa_uint seed, const sa_long h, const sa_long i, const sa_long j,
                                  const float p_drop) {
  if (p_drop <= 0.0f) {
    return 1.0f;
  }
  const sa_uint hi_hash = HashHeadQuery(HashHead(seed, h), i);
  return DropoutScaleFromQuery(hi_hash, j, p_drop, 1.0f / (1.0f - p_drop));
}

// Forward pass of the row (i, h): out[i, h] and lse[i, h]
template <int D>
SA_HOST_DEVICE void ForwardRow(const SA_GLOBAL float *SA_RESTRICT q, const SA_GLOBAL float *SA_RESTRICT k,
                               const SA_GLOBAL float *SA_RESTRICT v, SA_GLOBAL float *SA_RESTRICT out,
                               SA_GLOBAL float *SA_RESTRICT lse, const sa_long i, const sa_long h,
                               const SA_GLOBAL sa_long *SA_RESTRICT runs, const sa_long n_runs, const sa_long H,
                               const float scale, const float p_drop, const sa_uint seed) {
  static_assert(D % 4 == 0, "Head dimension D must be a multiple of 4");
  float q_i[D];
  float acc[D];
  const sa_long row_i = (i * H + h) * D;
  for (int d = 0; d < D; ++d) {
    q_i[d] = q[row_i + d] * scale;
    acc[d] = 0.0f;
  }
  const float inv_keep = p_drop > 0.0f ? 1.0f / (1.0f - p_drop) : 1.0f;
  const sa_uint hi_hash = p_drop > 0.0f ? HashHeadQuery(HashHead(seed, h), i) : 0U;
  // Running maximum and normalizer of the online softmax; the maximum is initialized with the first score instead of
  // -inf as Metal compiles with fast math, where infinities are not guaranteed to be handled.
  float m = 0.0f;
  float l = 0.0f;
  bool first = true;
  for (sa_long r = 0; r < n_runs; ++r) {
    const sa_long end = runs[2 * r + 1];
    for (sa_long j = runs[2 * r]; j < end; ++j) {
      const SA_GLOBAL float *SA_RESTRICT k_j = k + (j * H + h) * D;
      float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
      for (int d = 0; d < D; d += 4) {
        s0 += q_i[d] * k_j[d];
        s1 += q_i[d + 1] * k_j[d + 1];
        s2 += q_i[d + 2] * k_j[d + 2];
        s3 += q_i[d + 3] * k_j[d + 3];
      }
      const float s = (s0 + s1) + (s2 + s3);
      if (first) {
        m = s;
        first = false;
      } else if (s > m) {
        const float correction = SA_EXP(m - s);
        l *= correction;
        for (int d = 0; d < D; ++d) {
          acc[d] *= correction;
        }
        m = s;
      }
      const float p = SA_EXP(s - m);
      l += p;
      const float w = p * DropoutScaleFromQuery(hi_hash, j, p_drop, inv_keep);
      if (w != 0.0f) {
        const SA_GLOBAL float *SA_RESTRICT v_j = v + (j * H + h) * D;
        for (int d = 0; d < D; ++d) {
          acc[d] += w * v_j[d];
        }
      }
    }
  }
  const float inv_l = l > 0.0f ? 1.0f / l : 0.0f;
  for (int d = 0; d < D; ++d) {
    out[row_i + d] = acc[d] * inv_l;
  }
  lse[i * H + h] = l > 0.0f ? m + SA_LOG(l) : 0.0f;
}

// Backward pass of the query row (i, h) given delta_i = dO_i . O_i
template <int D>
SA_HOST_DEVICE void
BackwardQueryRowCore(const SA_GLOBAL float *SA_RESTRICT grad_out, const SA_GLOBAL float *SA_RESTRICT q,
                     const SA_GLOBAL float *SA_RESTRICT k, const SA_GLOBAL float *SA_RESTRICT v,
                     const SA_GLOBAL float *SA_RESTRICT lse, SA_GLOBAL float *SA_RESTRICT grad_q, const float delta_i,
                     const sa_long i, const sa_long h, const SA_GLOBAL sa_long *SA_RESTRICT runs, const sa_long n_runs,
                     const sa_long H, const float scale, const float p_drop, const sa_uint seed) {
  static_assert(D % 4 == 0, "Head dimension D must be a multiple of 4");
  float q_i[D];
  float do_i[D];
  float dq[D];
  const sa_long row_i = (i * H + h) * D;
  for (int d = 0; d < D; ++d) {
    q_i[d] = q[row_i + d] * scale;
    do_i[d] = grad_out[row_i + d];
    dq[d] = 0.0f;
  }
  const float lse_i = lse[i * H + h];
  const float inv_keep = p_drop > 0.0f ? 1.0f / (1.0f - p_drop) : 1.0f;
  const sa_uint hi_hash = p_drop > 0.0f ? HashHeadQuery(HashHead(seed, h), i) : 0U;
  for (sa_long r = 0; r < n_runs; ++r) {
    const sa_long end = runs[2 * r + 1];
    for (sa_long j = runs[2 * r]; j < end; ++j) {
      const SA_GLOBAL float *SA_RESTRICT k_j = k + (j * H + h) * D;
      const SA_GLOBAL float *SA_RESTRICT v_j = v + (j * H + h) * D;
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
      const float p = SA_EXP(s - lse_i);
      const float ds = p * (dp * DropoutScaleFromQuery(hi_hash, j, p_drop, inv_keep) - delta_i);
      for (int d = 0; d < D; ++d) {
        dq[d] += ds * k_j[d];
      }
    }
  }
  for (int d = 0; d < D; ++d) {
    grad_q[row_i + d] = dq[d] * scale;
  }
}

// Backward pass of the query row (i, h) with precomputed delta[i, h] (used by Metal)
template <int D>
SA_HOST_DEVICE void BackwardQueryRow(const SA_GLOBAL float *SA_RESTRICT grad_out, const SA_GLOBAL float *SA_RESTRICT q,
                                     const SA_GLOBAL float *SA_RESTRICT k, const SA_GLOBAL float *SA_RESTRICT v,
                                     const SA_GLOBAL float *SA_RESTRICT lse, const SA_GLOBAL float *SA_RESTRICT delta,
                                     SA_GLOBAL float *SA_RESTRICT grad_q, const sa_long i, const sa_long h,
                                     const SA_GLOBAL sa_long *SA_RESTRICT runs, const sa_long n_runs, const sa_long H,
                                     const float scale, const float p_drop, const sa_uint seed) {
  BackwardQueryRowCore<D>(grad_out, q, k, v, lse, grad_q, delta[i * H + h], i, h, runs, n_runs, H, scale, p_drop, seed);
}

// Backward pass of the query row (i, h) with fused delta[i, h] = dO_i . O_i (used by CUDA, and by the CPU with runs)
template <int D>
SA_HOST_DEVICE void BackwardQueryRow(const SA_GLOBAL float *SA_RESTRICT grad_out, const SA_GLOBAL float *SA_RESTRICT q,
                                     const SA_GLOBAL float *SA_RESTRICT k, const SA_GLOBAL float *SA_RESTRICT v,
                                     const SA_GLOBAL float *SA_RESTRICT out, const SA_GLOBAL float *SA_RESTRICT lse,
                                     SA_GLOBAL float *SA_RESTRICT delta, SA_GLOBAL float *SA_RESTRICT grad_q,
                                     const sa_long i, const sa_long h, const SA_GLOBAL sa_long *SA_RESTRICT runs,
                                     const sa_long n_runs, const sa_long H, const float scale, const float p_drop,
                                     const sa_uint seed) {
  static_assert(D % 4 == 0, "Head dimension D must be a multiple of 4");
  const sa_long row_i = (i * H + h) * D;
  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
  for (int d = 0; d < D; d += 4) {
    d0 += grad_out[row_i + d] * out[row_i + d];
    d1 += grad_out[row_i + d + 1] * out[row_i + d + 1];
    d2 += grad_out[row_i + d + 2] * out[row_i + d + 2];
    d3 += grad_out[row_i + d + 3] * out[row_i + d + 3];
  }
  const float delta_i = (d0 + d1) + (d2 + d3);
  delta[i * H + h] = delta_i;
  BackwardQueryRowCore<D>(grad_out, q, k, v, lse, grad_q, delta_i, i, h, runs, n_runs, H, scale, p_drop, seed);
}

// Backward pass of the key/value row (j, h): dk[j, h] and dv[j, h]
template <int D>
SA_HOST_DEVICE void BackwardKeyValueRow(const SA_GLOBAL float *SA_RESTRICT grad_out,
                                        const SA_GLOBAL float *SA_RESTRICT q, const SA_GLOBAL float *SA_RESTRICT k,
                                        const SA_GLOBAL float *SA_RESTRICT v, const SA_GLOBAL float *SA_RESTRICT lse,
                                        const SA_GLOBAL float *SA_RESTRICT delta, SA_GLOBAL float *SA_RESTRICT grad_k,
                                        SA_GLOBAL float *SA_RESTRICT grad_v, const sa_long j, const sa_long h,
                                        const SA_GLOBAL sa_long *SA_RESTRICT runs, const sa_long n_runs,
                                        const sa_long H, const float scale, const float p_drop, const sa_uint seed) {
  static_assert(D % 4 == 0, "Head dimension D must be a multiple of 4");
  float k_j[D];
  float v_j[D];
  float dk[D];
  float dv[D];
  const sa_long row_j = (j * H + h) * D;
  for (int d = 0; d < D; ++d) {
    k_j[d] = k[row_j + d] * scale;
    v_j[d] = v[row_j + d];
    dk[d] = 0.0f;
    dv[d] = 0.0f;
  }
  const float inv_keep = p_drop > 0.0f ? 1.0f / (1.0f - p_drop) : 1.0f;
  const sa_uint h_hash = p_drop > 0.0f ? HashHead(seed, h) : 0U;
  for (sa_long r = 0; r < n_runs; ++r) {
    const sa_long end = runs[2 * r + 1];
    for (sa_long i = runs[2 * r]; i < end; ++i) {
      const SA_GLOBAL float *SA_RESTRICT q_i = q + (i * H + h) * D;
      const SA_GLOBAL float *SA_RESTRICT do_i = grad_out + (i * H + h) * D;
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
      const float p = SA_EXP(s - lse[i * H + h]);
      const sa_uint hi_hash = p_drop > 0.0f ? HashHeadQuery(h_hash, i) : 0U;
      const float z = DropoutScaleFromQuery(hi_hash, j, p_drop, inv_keep);
      const float ds = p * (dp * z - delta[i * H + h]);
      const float pz = p * z;
      for (int d = 0; d < D; ++d) {
        dv[d] += pz * do_i[d];
        dk[d] += ds * q_i[d];
      }
    }
  }
  for (int d = 0; d < D; ++d) {
    grad_k[row_j + d] = dk[d] * scale;
    grad_v[row_j + d] = dv[d];
  }
}

} // namespace segment_attention
