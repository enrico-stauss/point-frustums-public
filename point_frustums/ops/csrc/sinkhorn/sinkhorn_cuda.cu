#include "sinkhorn/sinkhorn.h"
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cub/block/block_reduce.cuh>

// The two passes of an iteration (ReadMe.md) on NVIDIA GPUs.
//
// Rows pass: one block of 8 warps per block of 256 rows, 32 rows per warp. A warp reads each row of K with its lanes
// spread over the columns (coalesced) twice: for the dot product K v_bar (a warp shuffle reduction) and, from L1/L2,
// for K^T u_hat, a tile of 256 columns at a time with the accumulators in registers (u_hat of row r is broadcast from
// lane r). Sums over a problem's rows go through one partial per block, reduced by the columns pass: no atomics, the
// result is deterministic. Columns pass: one block per problem.
//
// The state of each problem stays on the GPU and the kernels of a problem that is done return at once, so the host
// enqueues the passes and synchronizes only every kCheckEvery iterations to see whether all problems are done.

namespace {

using sinkhorn::Problem;

constexpr int kWarps = 8;
constexpr int kThreads = 32 * kWarps;
constexpr int kColsPerLane = 8;
// Rows whose loads are issued together in the rows pass (memory-level parallelism)
constexpr int kRowGroup = 8;
constexpr int kTileCols = 32 * kColsPerLane;
// Per problem: the scale of u (u = u_hat * scale), max|v - v_prev|, max(|v|, |v_prev|)
constexpr int kStateSize = 3;
constexpr int64_t kCheckEvery = 8;
constexpr unsigned kFullMask = 0xffffffffu;
static_assert(sinkhorn::kBlockRows == 32 * kWarps, "a block of rows is 32 rows per warp");

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) x += __shfl_xor_sync(kFullMask, x, offset);
  return x;
}

__device__ __forceinline__ float warp_max(float x) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) x = fmaxf(x, __shfl_xor_sync(kFullMask, x, offset));
  return x;
}

struct Max {
  __device__ float operator()(float x, float y) const { return fmaxf(x, y); }
};

// Sums and maxima over the block, returned to every thread (all threads of the block must call them)
struct BlockAll {
  using Reduce = cub::BlockReduce<float, kThreads>;
  Reduce::TempStorage storage;
  float result;

  __device__ float broadcast(float x) {
    if (threadIdx.x == 0) result = x;
    __syncthreads();
    x = result;
    __syncthreads(); // storage and result are free for the next reduction
    return x;
  }
  __device__ float sum(float x) { return broadcast(Reduce(storage).Sum(x)); }
  __device__ float max(float x) { return broadcast(Reduce(storage).Reduce(x, Max())); }
};

// K = a b^T exp(-M / eps) in place of M (a warp per row)
__global__ void __launch_bounds__(kThreads)
    init_kernel(const float *__restrict__ a, const float *__restrict__ b, float *__restrict__ K,
                const int *__restrict__ info, const int *__restrict__ blocks, const float reg) {
  const int *x = blocks + sinkhorn::kBlockSize * blockIdx.x;
  const Problem P = sinkhorn::problem(info, x[0]);
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  for (int i = x[1] + warp; i < x[2]; i += kWarps) {
    float *row = K + P.mat + i * P.c;
    const float ai = a[P.row + i];
    for (int j = lane; j < P.c; j += 32) row[j] = sinkhorn::kernel_entry(ai, b[P.col + j], row[j], reg);
  }
}

// The rows pass: u_hat = (a / K v_bar)^fi_1, u of the previous iteration (u_hat_prev * scale), and the partials of
// K^T u_hat and of the scalars (sinkhorn::kPartials)
__global__ void __launch_bounds__(kThreads)
    rows_kernel(const float *__restrict__ a, const float *__restrict__ K, const float *__restrict__ v_bar,
                float *__restrict__ u_hat, float *__restrict__ u, float *__restrict__ partials,
                float *__restrict__ partial_cols, const float *__restrict__ state, const int *__restrict__ status,
                const int *__restrict__ n_iter, const int *__restrict__ info, const int *__restrict__ blocks,
                const sinkhorn::Params p) {
  __shared__ float scratch[kWarps][sinkhorn::kPartials];
  __shared__ float cols[kWarps][32];
  const int *x = blocks + sinkhorn::kBlockSize * blockIdx.x;
  const int prob = x[0];
  if (status[prob] != sinkhorn::kRunning) return;
  const Problem P = sinkhorn::problem(info, prob);
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int row0 = x[1] + 32 * warp;
  const int n_rows = max(0, min(x[2] - row0, 32));
  const float *rows = K + P.mat + row0 * P.c;
  const float *vb = v_bar + P.col;

  // K v_bar with the lanes over the columns, kRowGroup rows at a time: their loads are in flight together before the
  // shuffle reductions (one row at a time leaves the warp waiting on memory). Lane r keeps the dot product of row r
  float kv = 0.0f;
  for (int r0 = 0; r0 < n_rows; r0 += kRowGroup) {
    float s[kRowGroup] = {};
    for (int j = lane; j < P.c; j += 32) {
      const float w = __ldg(vb + j);
#pragma unroll
      for (int q = 0; q < kRowGroup; ++q) {
        if (r0 + q < n_rows) s[q] += __ldg(rows + (r0 + q) * P.c + j) * w;
      }
    }
#pragma unroll
    for (int q = 0; q < kRowGroup; ++q) {
      const float t = warp_sum(s[q]);
      if (lane == r0 + q) kv = t;
    }
  }

  // Per row (lane r of the warp): u_hat, the translated u of the previous iteration and the scalars
  float uh = 0.0f, a_hat = 0.0f, u_max = 0.0f, bad = 0.0f, du = 0.0f, mu = 0.0f;
  if (lane < n_rows) {
    const int r = P.row + row0 + lane;
    if (n_iter[prob] > 0) {
      const float u_next = u_hat[r] * state[kStateSize * prob], u_prev = u[r];
      du = fabsf(u_next - u_prev);
      mu = fmaxf(fabsf(u_next), fabsf(u_prev));
      u[r] = u_next;
    }
    uh = sinkhorn::u_hat(a[r], kv, p);
    u_hat[r] = uh;
    a_hat = sinkhorn::mass(a[r], uh, p.ratio_1);
    u_max = uh;
    bad = sinkhorn::not_finite(uh) ? 1.0f : 0.0f;
  }
  a_hat = warp_sum(a_hat), u_max = warp_max(u_max), bad = warp_max(bad), du = warp_max(du), mu = warp_max(mu);
  if (lane == 0) {
    scratch[warp][0] = a_hat, scratch[warp][1] = u_max, scratch[warp][2] = bad, scratch[warp][3] = du;
    scratch[warp][4] = mu;
  }
  __syncthreads();
  if (threadIdx.x < sinkhorn::kPartials) {
    const int k = threadIdx.x;
    float out = 0.0f;
    for (int w = 0; w < kWarps; ++w) out = k == 0 ? out + scratch[w][k] : fmaxf(out, scratch[w][k]);
    partials[sinkhorn::kPartials * blockIdx.x + k] = out;
  }

  // K^T u_hat: the rows again (now from L1/L2), a tile of columns over the lanes, then summed over the warps
  float *g = partial_cols + P.pcol + (int(blockIdx.x) - P.first_block) * P.c;
  for (int t0 = 0; t0 < P.c; t0 += kTileCols) {
    float acc[kColsPerLane] = {};
#pragma unroll 4
    for (int r = 0; r < n_rows; ++r) {
      const float *row = rows + r * P.c + t0;
      const float ur = __shfl_sync(kFullMask, uh, r);
#pragma unroll
      for (int k = 0; k < kColsPerLane; ++k) {
        const int j = lane + 32 * k;
        if (t0 + j < P.c) acc[k] += __ldg(row + j) * ur;
      }
    }
#pragma unroll
    for (int k = 0; k < kColsPerLane; ++k) {
      if (t0 + 32 * k >= P.c) break; // uniform over the block
      __syncthreads();
      cols[warp][lane] = acc[k];
      __syncthreads();
      const int j = t0 + 32 * k + lane;
      if (warp == 0 && j < P.c) {
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) s += cols[w][lane];
        g[j] = s;
      }
    }
  }
}

// The columns pass (a block per problem): the convergence of the previous iteration, the normalization of u_bar,
// v_bar, the translation t and v. v_new holds v_hat, then v_bar; each thread keeps to its own columns
__global__ void __launch_bounds__(kThreads)
    columns_kernel(const float *__restrict__ b, float *__restrict__ v, float *__restrict__ v_bar,
                   float *__restrict__ v_new, const float *__restrict__ partials,
                   const float *__restrict__ partial_cols, float *__restrict__ state, int *__restrict__ status,
                   int *__restrict__ n_iter, const int *__restrict__ info, const sinkhorn::Params p) {
  __shared__ BlockAll all;
  const int prob = blockIdx.x;
  if (status[prob] != sinkhorn::kRunning) return;
  const Problem P = sinkhorn::problem(info, prob);
  float a_hat = 0.0f, u_max = 0.0f, bad = 0.0f, du = 0.0f, mu = 0.0f;
  for (int k = threadIdx.x; k < P.n_blocks; k += kThreads) {
    const float *x = partials + sinkhorn::kPartials * (P.first_block + k);
    a_hat += x[0], u_max = fmaxf(u_max, x[1]), bad = fmaxf(bad, x[2]), du = fmaxf(du, x[3]), mu = fmaxf(mu, x[4]);
  }
  a_hat = all.sum(a_hat), u_max = all.max(u_max), bad = all.max(bad), du = all.max(du), mu = all.max(mu);
  float *st = state + kStateSize * prob;
  if (n_iter[prob] > 0 && sinkhorn::relative_change(du, mu, st[1], st[2]) < p.stop_thr) {
    if (threadIdx.x == 0) status[prob] = sinkhorn::kConverged; // u (translated by the rows pass) and v are converged
    return;
  }

  float s = 0.0f;
  for (int j = threadIdx.x; j < P.c; j += kThreads) s += sinkhorn::mass(b[P.col + j], v_bar[P.col + j], p.ratio_2);
  const float b_mass_prev = all.sum(s);
  const float norm = sinkhorn::u_norm(a_hat, b_mass_prev, p);
  const float a_mass = sinkhorn::scaled_mass(a_hat, norm, p.ratio_1);
  bool error = bad > 0.0f || sinkhorn::not_positive_finite(a_hat) || sinkhorn::not_positive_finite(b_mass_prev) ||
               sinkhorn::not_finite(norm) || sinkhorn::not_finite(u_max * norm) ||
               sinkhorn::not_positive_finite(a_mass);

  s = 0.0f;
  for (int j = threadIdx.x; j < P.c; j += kThreads) {
    float g = 0.0f;
    for (int k = 0; k < P.n_blocks; ++k) g += partial_cols[P.pcol + k * P.c + j];
    const float ktu = norm * g;
    const float bj = b[P.col + j];
    error = error || (bj != 0.0f && ktu == 0.0f);
    const float vh = sinkhorn::v_hat(bj, ktu, p);
    v_new[P.col + j] = vh;
    s += sinkhorn::mass(bj, vh, p.ratio_2);
  }
  const float b_hat = all.sum(s);
  const float v_scale = sinkhorn::v_norm(a_mass, b_hat, p);
  error = error || sinkhorn::not_positive_finite(b_hat) || sinkhorn::not_finite(v_scale);
  s = 0.0f;
  float v_max = 0.0f;
  for (int j = threadIdx.x; j < P.c; j += kThreads) {
    const float vb = v_new[P.col + j] * v_scale;
    v_new[P.col + j] = vb;
    v_max = fmaxf(v_max, fabsf(vb));
    error = error || sinkhorn::not_finite(vb);
    s += sinkhorn::mass(b[P.col + j], vb, p.ratio_2);
  }
  const float b_mass = all.sum(s);
  v_max = all.max(v_max);
  const float t = sinkhorn::translation(a_mass, b_mass, p);
  const float u_scale = norm * t;
  error = error || sinkhorn::not_positive_finite(b_mass) || sinkhorn::not_positive_finite(t) ||
          sinkhorn::not_finite(u_scale) || sinkhorn::not_finite(u_max * u_scale) || sinkhorn::not_finite(v_max / t);
  if (all.max(error ? 1.0f : 0.0f) > 0.0f) {
    if (threadIdx.x == 0) status[prob] = sinkhorn::kNumericalError; // u and v stay those of the previous iteration
    return;
  }

  float dv = 0.0f, mv = 0.0f;
  for (int j = threadIdx.x; j < P.c; j += kThreads) {
    const float vb = v_new[P.col + j], v_next = vb / t, v_prev = v[P.col + j];
    dv = fmaxf(dv, fabsf(v_next - v_prev));
    mv = fmaxf(mv, fmaxf(fabsf(v_next), fabsf(v_prev)));
    v[P.col + j] = v_next;
    v_bar[P.col + j] = vb;
  }
  dv = all.max(dv), mv = all.max(mv);
  if (threadIdx.x == 0) {
    st[0] = u_scale, st[1] = dv, st[2] = mv;
    n_iter[prob] += 1;
  }
}

// The plans u_i K_ij v_j in place of K (a warp per row); a problem stopped by the iteration limit still has
// u = u_hat * scale to apply
__global__ void __launch_bounds__(kThreads)
    plan_kernel(float *__restrict__ K, const float *__restrict__ u, const float *__restrict__ u_hat,
                const float *__restrict__ v, const float *__restrict__ state, const int *__restrict__ status,
                const int *__restrict__ n_iter, const int *__restrict__ info, const int *__restrict__ blocks) {
  const int *x = blocks + sinkhorn::kBlockSize * blockIdx.x;
  const int prob = x[0];
  const Problem P = sinkhorn::problem(info, prob);
  const bool pending = status[prob] == sinkhorn::kRunning && n_iter[prob] > 0;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  for (int i = x[1] + warp; i < x[2]; i += kWarps) {
    float *row = K + P.mat + i * P.c;
    const int r = P.row + i;
    const float ur = pending ? u_hat[r] * state[kStateSize * prob] : u[r];
    for (int j = lane; j < P.c; j += 32) row[j] *= ur * v[P.col + j];
  }
}

} // namespace

std::tuple<at::Tensor, at::Tensor> SinkhornUnbalancedTICuda(const at::Tensor &a, const at::Tensor &b,
                                                            const at::Tensor &M, const at::Tensor &info,
                                                            const at::Tensor &blocks, const sinkhorn::Params &p,
                                                            const int64_t max_iter) {
  at::TensorArg a_t{a, "a", 1}, b_t{b, "b", 2}, M_t{M, "M", 3};
  at::checkAllSameGPU("SinkhornUnbalancedTICuda", {a_t, b_t, M_t});
  const at::cuda::CUDAGuard guard(M.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int n_problems = info.size(0), n_blocks = blocks.size(0);
  const at::TensorOptions f = M.options();
  at::Tensor status = sinkhorn::initial_status(info).to(M.device()), n_iter = at::zeros_like(status);
  at::Tensor K = M.clone(); // the plans in the end
  if (n_blocks == 0) return {K, n_iter}; // every problem is empty
  const at::Tensor info_d = info.to(M.device()), blocks_d = blocks.to(M.device());
  at::Tensor u = at::ones_like(a), u_hat = at::empty_like(a);
  at::Tensor v = at::ones_like(b), v_bar = at::ones_like(b), v_new = at::empty_like(b);
  at::Tensor state = at::zeros({n_problems, kStateSize}, f), partials = at::empty({n_blocks, sinkhorn::kPartials}, f);
  at::Tensor partial_cols = at::empty({std::max<int64_t>(sinkhorn::partial_cols_size(info), 1)}, f);
  const int *info_ = info_d.data_ptr<int>(), *blocks_ = blocks_d.data_ptr<int>();
  int *status_ = status.data_ptr<int>(), *n_iter_ = n_iter.data_ptr<int>();
  const float *a_ = a.data_ptr<float>(), *b_ = b.data_ptr<float>();
  float *K_ = K.data_ptr<float>(), *u_ = u.data_ptr<float>(), *u_hat_ = u_hat.data_ptr<float>();
  float *v_ = v.data_ptr<float>(), *v_bar_ = v_bar.data_ptr<float>(), *v_new_ = v_new.data_ptr<float>();
  float *state_ = state.data_ptr<float>(), *partials_ = partials.data_ptr<float>();
  float *partial_cols_ = partial_cols.data_ptr<float>();

  init_kernel<<<n_blocks, kThreads, 0, stream>>>(a_, b_, K_, info_, blocks_, p.reg);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  for (int64_t it = 0; it < max_iter; ++it) {
    rows_kernel<<<n_blocks, kThreads, 0, stream>>>(a_, K_, v_bar_, u_hat_, u_, partials_, partial_cols_, state_,
                                                   status_, n_iter_, info_, blocks_, p);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    columns_kernel<<<n_problems, kThreads, 0, stream>>>(b_, v_, v_bar_, v_new_, partials_, partial_cols_, state_,
                                                        status_, n_iter_, info_, p);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if ((it + 1) % kCheckEvery == 0 && !status.eq(int(sinkhorn::kRunning)).any().item<bool>()) break;
  }
  plan_kernel<<<n_blocks, kThreads, 0, stream>>>(K_, u_, u_hat_, v_, state_, status_, n_iter_, info_, blocks_);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {K, n_iter};
}
