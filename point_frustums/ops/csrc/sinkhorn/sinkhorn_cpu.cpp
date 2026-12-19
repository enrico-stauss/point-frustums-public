#include "sinkhorn/sinkhorn.h"
#include <ATen/Parallel.h>
#include <ATen/cpu/vec/functional.h>
#include <algorithm>
#include <torch/extension.h>
#include <vector>

// The two passes of an iteration (ReadMe.md), each parallel over the row blocks or the problems of the batch. A row
// of K stays in the L1 cache between the dot product K v_bar and the accumulation of K^T u_hat, so K is streamed once
// per iteration. Sums over the rows go through one partial per block, reduced in block order: the result does not
// depend on the number of threads.

namespace {

using sinkhorn::Problem;

struct Solver {
  const int *info, *blocks;
  const sinkhorn::Params p;
  const float *a, *b;
  float *K, *u, *v, *v_bar;
  int32_t *status, *n_iter;
  // Per row the latest u_hat, per column v_hat and then v_bar of the current iteration
  std::vector<float> u_hat, v_new;
  // Per block the scalars of the rows pass (sinkhorn::kPartials) and its partials of K^T u_hat (C per block)
  std::vector<float> partials, partial_cols;
  // Per problem: the scale of u (u = u_hat * scale), the change and the magnitude of v of the last iteration
  std::vector<float> scale, dv, mv;

  Solver(const at::Tensor &info_, const at::Tensor &blocks_, const sinkhorn::Params &p_, const at::Tensor &a_,
         const at::Tensor &b_, at::Tensor &K_, at::Tensor &u_, at::Tensor &v_, at::Tensor &v_bar_,
         at::Tensor &status_, at::Tensor &n_iter_)
      : info(info_.data_ptr<int>()), blocks(blocks_.data_ptr<int>()), p(p_), a(a_.data_ptr<float>()),
        b(b_.data_ptr<float>()), K(K_.data_ptr<float>()), u(u_.data_ptr<float>()), v(v_.data_ptr<float>()),
        v_bar(v_bar_.data_ptr<float>()), status(status_.data_ptr<int32_t>()), n_iter(n_iter_.data_ptr<int32_t>()),
        u_hat(a_.numel()), v_new(b_.numel()), partials(sinkhorn::kPartials * blocks_.size(0)),
        partial_cols(sinkhorn::partial_cols_size(info_)), scale(info_.size(0)), dv(info_.size(0)), mv(info_.size(0)) {}

  bool running() const {
    return std::any_of(status, status + scale.size(), [](int32_t s) { return s == sinkhorn::kRunning; });
  }

  // Calls f(row index, row of K, problem) for the rows of a block
  template <typename F> void for_rows(int blk, const F &f) {
    const int *x = blocks + sinkhorn::kBlockSize * blk;
    const Problem P = sinkhorn::problem(info, x[0]);
    for (int i = x[1]; i < x[2]; ++i) f(P.row + i, K + P.mat + int64_t(i) * P.c, P, x[0]);
  }

  // K = a b^T exp(-M / eps), in place of M
  void init(int blk) {
    for_rows(blk, [&](int r, float *row, const Problem &P, int) {
      for (int j = 0; j < P.c; ++j) row[j] = sinkhorn::kernel_entry(a[r], b[P.col + j], row[j], p.reg);
    });
  }

  // The plans u_i K_ij v_j, in place of K; a problem stopped by the iteration limit still has u = u_hat * scale to apply
  void plan(int blk) {
    for_rows(blk, [&](int r, float *row, const Problem &P, int prob) {
      const bool pending = status[prob] == sinkhorn::kRunning && n_iter[prob] > 0;
      const float ur = pending ? u_hat[r] * scale[prob] : u[r];
      for (int j = 0; j < P.c; ++j) row[j] *= ur * v[P.col + j];
    });
  }

  // Per block: u_hat = (a / K v_bar)^fi_1, the translated u of the previous iteration, and the partials of K^T u_hat
  // and of the scalars (sinkhorn::kPartials)
  void rows(int blk) {
    const int *x = blocks + sinkhorn::kBlockSize * blk;
    const int prob = x[0];
    if (status[prob] != sinkhorn::kRunning) return;
    const Problem P = sinkhorn::problem(info, prob);
    const float *vb = v_bar + P.col;
    float *g = partial_cols.data() + P.pcol + (blk - P.first_block) * P.c;
    std::fill(g, g + P.c, 0.0f);
    const bool translate = n_iter[prob] > 0;
    float a_hat = 0.0f, u_max = 0.0f, du = 0.0f, mu = 0.0f;
    bool bad = false;
    for (int i = x[1]; i < x[2]; ++i) {
      const float *row = K + P.mat + int64_t(i) * P.c;
      const float kv = at::vec::map2_reduce_all<float>([](auto k, auto w) { return k * w; },
                                                       [](auto s, auto t) { return s + t; }, row, vb, P.c);
      const int r = P.row + i;
      if (translate) {
        const float u_next = u_hat[r] * scale[prob];
        du = std::max(du, std::abs(u_next - u[r]));
        mu = std::max(mu, std::max(std::abs(u_next), std::abs(u[r])));
        u[r] = u_next;
      }
      const float uh = sinkhorn::u_hat(a[r], kv, p);
      u_hat[r] = uh;
      a_hat += sinkhorn::mass(a[r], uh, p.ratio_1);
      u_max = std::max(u_max, uh);
      bad = bad || sinkhorn::not_finite(uh);
      for (int j = 0; j < P.c; ++j) g[j] += row[j] * uh;
    }
    float *out = partials.data() + sinkhorn::kPartials * blk;
    out[0] = a_hat, out[1] = u_max, out[2] = bad ? 1.0f : 0.0f, out[3] = du, out[4] = mu;
  }

  // Per problem: the convergence of the previous iteration, then u_bar's normalization, v_bar, t and v
  void columns(int prob) {
    if (status[prob] != sinkhorn::kRunning) return;
    const Problem P = sinkhorn::problem(info, prob);
    float a_hat = 0.0f, u_max = 0.0f, du = 0.0f, mu = 0.0f;
    bool error = false;
    for (int k = P.first_block; k < P.first_block + P.n_blocks; ++k) {
      const float *x = partials.data() + sinkhorn::kPartials * k;
      a_hat += x[0], u_max = std::max(u_max, x[1]), error = error || x[2] > 0.0f;
      du = std::max(du, x[3]), mu = std::max(mu, x[4]);
    }
    if (n_iter[prob] > 0 && sinkhorn::relative_change(du, mu, dv[prob], mv[prob]) < p.stop_thr) {
      status[prob] = sinkhorn::kConverged; // u (translated by this rows pass) and v are the converged iterate
      return;
    }
    const float *bp = b + P.col;
    float *vb = v_bar + P.col, *vn = v_new.data() + P.col;
    float b_mass = 0.0f;
    for (int j = 0; j < P.c; ++j) b_mass += sinkhorn::mass(bp[j], vb[j], p.ratio_2);
    const float norm = sinkhorn::u_norm(a_hat, b_mass, p);
    const float a_mass = sinkhorn::scaled_mass(a_hat, norm, p.ratio_1);
    error = error || sinkhorn::not_positive_finite(a_hat) || sinkhorn::not_positive_finite(b_mass) ||
            sinkhorn::not_finite(norm) || sinkhorn::not_finite(u_max * norm) || sinkhorn::not_positive_finite(a_mass);

    float b_hat = 0.0f;
    for (int j = 0; j < P.c; ++j) {
      float g = 0.0f;
      for (int k = 0; k < P.n_blocks; ++k) g += partial_cols[P.pcol + int64_t(k) * P.c + j];
      const float ktu = norm * g;
      error = error || (bp[j] != 0.0f && ktu == 0.0f);
      vn[j] = sinkhorn::v_hat(bp[j], ktu, p);
      b_hat += sinkhorn::mass(bp[j], vn[j], p.ratio_2);
    }
    const float v_scale = sinkhorn::v_norm(a_mass, b_hat, p);
    error = error || sinkhorn::not_positive_finite(b_hat) || sinkhorn::not_finite(v_scale);
    b_mass = 0.0f;
    float v_max = 0.0f;
    for (int j = 0; j < P.c; ++j) {
      vn[j] *= v_scale;
      v_max = std::max(v_max, std::abs(vn[j]));
      error = error || sinkhorn::not_finite(vn[j]);
      b_mass += sinkhorn::mass(bp[j], vn[j], p.ratio_2);
    }
    const float t = sinkhorn::translation(a_mass, b_mass, p);
    const float u_scale = norm * t;
    error = error || sinkhorn::not_positive_finite(b_mass) || sinkhorn::not_positive_finite(t) ||
            sinkhorn::not_finite(u_scale) || sinkhorn::not_finite(u_max * u_scale) ||
            sinkhorn::not_finite(v_max / t);
    if (error) {
      status[prob] = sinkhorn::kNumericalError; // u and v stay those of the previous iteration (as POT)
      return;
    }
    float d = 0.0f, m = 0.0f;
    for (int j = 0; j < P.c; ++j) {
      const float v_next = vn[j] / t, v_prev = v[P.col + j];
      d = std::max(d, std::abs(v_next - v_prev));
      m = std::max(m, std::max(std::abs(v_next), std::abs(v_prev)));
      v[P.col + j] = v_next;
      vb[j] = vn[j];
    }
    scale[prob] = u_scale, dv[prob] = d, mv[prob] = m;
    n_iter[prob] += 1;
  }
};

template <typename F> void parallel(int n, const F &f) {
  at::parallel_for(0, n, 1, [&](int64_t begin, int64_t end) {
    for (int64_t x = begin; x < end; ++x) f(static_cast<int>(x));
  });
}

} // namespace

std::tuple<at::Tensor, at::Tensor> SinkhornUnbalancedTICpu(const at::Tensor &a, const at::Tensor &b,
                                                           const at::Tensor &M, const at::Tensor &info,
                                                           const at::Tensor &blocks, const sinkhorn::Params &p,
                                                           const int64_t max_iter) {
  at::Tensor K = M.clone(); // the plans in the end
  at::Tensor u = at::ones_like(a), v = at::ones_like(b), v_bar = at::ones_like(b);
  at::Tensor status = sinkhorn::initial_status(info), n_iter = at::zeros_like(status);
  Solver s(info, blocks, p, a, b, K, u, v, v_bar, status, n_iter);
  const int n_problems = info.size(0), n_blocks = blocks.size(0);
  parallel(n_blocks, [&](int blk) { s.init(blk); });
  for (int64_t it = 0; it < max_iter && s.running(); ++it) {
    parallel(n_blocks, [&](int blk) { s.rows(blk); });
    parallel(n_problems, [&](int prob) { s.columns(prob); });
  }
  parallel(n_blocks, [&](int blk) { s.plan(blk); });
  return {K, n_iter};
}
