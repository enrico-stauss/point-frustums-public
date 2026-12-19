#pragma once
#include "sinkhorn/sinkhorn_math.h"
#include "utils/pytorch3d_cutils.h"
#include <torch/extension.h>
#include <tuple>

// Translation invariant unbalanced Sinkhorn for a batch of problems of any shape, on the CPU and CUDA (sinkhorn.metal
// is the same iteration on MPS). ReadMe.md describes the iteration and its two passes.
//
// Args:
//     a, b, M: float32, the demands, supplies and costs (row major) of all problems, concatenated
//     info, blocks: int32 CPU tensors, the layout of the batch (sinkhorn.py: _layout)
//     reg, rho_1, rho_2: eps and the KL penalties of the marginals (finite and positive, checked in sinkhorn.py)
//     stop_thr, max_iter: the stopping criterion and the iteration limit
// Returns:
//     plans: float32, the transport plans, concatenated as M
//     n_iter: int32 (P,), the iterations of each problem

namespace sinkhorn {

// The rows of a problem are split into blocks of 256 rows, a block never spans two problems
constexpr int kBlockRows = 256;
// Per problem: N, C, offset of a and u (rows), of b and v (columns), of M, first block, number of blocks, offset of the
// column partials (C per block of the problem)
constexpr int kInfoSize = 8;
// Per block: problem, first row, end row (relative to the problem)
constexpr int kBlockSize = 3;
// Per block, the scalars of the rows pass: A_hat, max u_hat, u_hat not finite, max|u - u_prev|, max(|u|, |u_prev|)
constexpr int kPartials = 5;

struct Problem {
  int n, c, row, col, mat, first_block, n_blocks, pcol;
};

SINKHORN_FN Problem problem(const int *info, int p) {
  const int *x = info + kInfoSize * p;
  return Problem{x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7]};
}

// Only a problem with rows and columns iterates (the PyTorch implementation stops an empty one at once)
inline at::Tensor initial_status(const at::Tensor &info) {
  const at::Tensor n = info.select(1, 0), c = info.select(1, 1);
  return at::where(n.gt(0).logical_and(c.gt(0)), int(kRunning), int(kNumericalError)).to(at::kInt);
}

// The number of column partials: C per block of each problem
inline int64_t partial_cols_size(const at::Tensor &info) {
  return info.select(1, 6).to(at::kLong).mul(info.select(1, 1)).sum().item<int64_t>();
}

} // namespace sinkhorn

std::tuple<at::Tensor, at::Tensor> SinkhornUnbalancedTICpu(const at::Tensor &a, const at::Tensor &b,
                                                           const at::Tensor &M, const at::Tensor &info,
                                                           const at::Tensor &blocks, const sinkhorn::Params &p,
                                                           int64_t max_iter);

std::tuple<at::Tensor, at::Tensor> SinkhornUnbalancedTICuda(const at::Tensor &a, const at::Tensor &b,
                                                            const at::Tensor &M, const at::Tensor &info,
                                                            const at::Tensor &blocks, const sinkhorn::Params &p,
                                                            int64_t max_iter);

inline std::tuple<at::Tensor, at::Tensor> SinkhornUnbalancedTI(const at::Tensor &a, const at::Tensor &b,
                                                               const at::Tensor &M, const at::Tensor &info,
                                                               const at::Tensor &blocks, double reg, double rho_1,
                                                               double rho_2, double stop_thr, int64_t max_iter) {
  TORCH_CHECK(a.dim() == 1 && b.dim() == 1 && M.dim() == 1, "a, b and M must be 1D concatenated tensors");
  TORCH_CHECK(a.scalar_type() == at::kFloat && b.scalar_type() == at::kFloat && M.scalar_type() == at::kFloat,
              "a, b and M must be float32");
  TORCH_CHECK(info.device().is_cpu() && blocks.device().is_cpu() && info.scalar_type() == at::kInt &&
                  blocks.scalar_type() == at::kInt,
              "info and blocks must be int32 CPU tensors (sinkhorn.py: _layout)");
  TORCH_CHECK(info.dim() == 2 && info.size(1) == sinkhorn::kInfoSize && blocks.dim() == 2 &&
                  blocks.size(1) == sinkhorn::kBlockSize,
              "info must be (P, 8), blocks (B, 3)");
  TORCH_CHECK(reg > 0.0 && std::isfinite(reg) && rho_1 > 0.0 && std::isfinite(rho_1) && rho_2 > 0.0 &&
                  std::isfinite(rho_2),
              "reg, rho_1 and rho_2 must be finite and positive");
  TORCH_CHECK(max_iter >= 0, "max_iter must be non-negative");
  const sinkhorn::Params p = sinkhorn::make_params(reg, rho_1, rho_2, stop_thr);
  if (a.is_cuda() || b.is_cuda() || M.is_cuda()) {
#if defined(WITH_CUDA) || defined(WITH_HIP)
    CHECK_CUDA(a);
    CHECK_CUDA(b);
    CHECK_CUDA(M);
    return SinkhornUnbalancedTICuda(a.contiguous(), b.contiguous(), M.contiguous(), info.contiguous(),
                                    blocks.contiguous(), p, max_iter);
#else
    AT_ERROR("Not compiled with GPU support.");
#endif
  }
  TORCH_CHECK(a.is_cpu() && b.is_cpu() && M.is_cpu(), "a, b and M must be CPU or CUDA tensors");
  return SinkhornUnbalancedTICpu(a.contiguous(), b.contiguous(), M.contiguous(), info.contiguous(),
                                 blocks.contiguous(), p, max_iter);
}
