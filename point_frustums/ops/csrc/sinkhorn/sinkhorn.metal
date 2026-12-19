// Translation invariant unbalanced Sinkhorn for a batch of problems on Apple GPUs; ReadMe.md describes the iteration
// and its two passes. sinkhorn_math.h is prepended when sinkhorn.py compiles this file.
//
// The rows of each problem are split into blocks of 256 rows, one threadgroup of 8 simdgroups per block, 32 rows per
// simdgroup. The rows pass reads each row of K with the lanes spread over its columns (coalesced) twice: for the dot
// product K v_bar (simd_sum) and, from the cache, for K^T u_hat (accumulated per lane in registers, a tile of 256
// columns at a time). Sums over a problem's rows go through one partial per block, reduced by the columns pass: the
// result is deterministic (no atomics). The state of each problem stays on the GPU, the kernels of a problem that is
// done return at once, and the host checks only every few iterations whether all are done.

#define SIMDS 8
#define THREADS (32 * SIMDS)
#define COLS_PER_LANE 8
#define TILE_COLS (32 * COLS_PER_LANE)

// The layout of the batch (sinkhorn.py: _layout, sinkhorn.h)
#define INFO_SIZE 8
#define BLOCK_SIZE 3
#define PARTIALS 5  // per block: A_hat, max u_hat, u_hat not finite, max|u - u_prev|, max(|u|, |u_prev|)
#define STATE_SIZE 3  // per problem: the scale of u (u = u_hat * scale), max|v - v_prev|, max(|v|, |v_prev|)

struct Problem {
  int n, c, row, col, mat, first_block, n_blocks, pcol;
};

inline Problem problem(device const int* info, int p) {
  device const int* x = info + INFO_SIZE * p;
  return Problem{x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7]};
}

// eps, rho_1, rho_2, stop_thr
inline sinkhorn::Params params(device const float* h) { return sinkhorn::make_params(h[0], h[1], h[2], h[3]); }

// Sum and max over the threadgroup, returned to all threads; scratch: SIMDS floats
inline float tg_sum(float x, threadgroup float* scratch, uint sg, uint lane) {
  x = simd_sum(x);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0) scratch[sg] = x;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return simd_sum(lane < SIMDS ? scratch[lane] : 0.0f);
}

inline float tg_max(float x, threadgroup float* scratch, uint sg, uint lane) {
  x = simd_max(x);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0) scratch[sg] = x;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return simd_max(lane < SIMDS ? scratch[lane] : scratch[0]);
}

// K = a b^T exp(-M / eps) in place of M (per block, a simdgroup per row)
kernel void sinkhorn_init(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* K [[buffer(2)]],
    device const int* info [[buffer(3)]],
    device const int* blocks [[buffer(4)]],
    device const float* hyper [[buffer(5)]],
    uint blk [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  device const int* x = blocks + BLOCK_SIZE * blk;
  const Problem P = problem(info, x[0]);
  const float reg = hyper[0];
  for (int i = x[1] + int(sg); i < x[2]; i += SIMDS) {
    device float* row = K + P.mat + i * P.c;
    const float ai = a[P.row + i];
    for (int j = lane; j < P.c; j += 32) row[j] = sinkhorn::kernel_entry(ai, b[P.col + j], row[j], reg);
  }
}

// The rows pass (per block): u_hat = (a / K v_bar)^fi_1, u of the previous iteration (u_hat_prev * scale), and the
// partials of K^T u_hat and of the scalars
kernel void sinkhorn_rows(
    device const float* a [[buffer(0)]],
    device const float* K [[buffer(1)]],
    device const float* v_bar [[buffer(2)]],
    device float* u_hat [[buffer(3)]],
    device float* u [[buffer(4)]],
    device float* partials [[buffer(5)]],
    device float* partial_cols [[buffer(6)]],
    device const float* state [[buffer(7)]],
    device const int* status [[buffer(8)]],
    device const int* n_iter [[buffer(9)]],
    device const int* info [[buffer(10)]],
    device const int* blocks [[buffer(11)]],
    device const float* hyper [[buffer(12)]],
    uint blk [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float scratch[SIMDS][PARTIALS];
  threadgroup float cols[SIMDS][32];
  device const int* x = blocks + BLOCK_SIZE * blk;
  const int prob = x[0];
  if (status[prob] != sinkhorn::kRunning) return;
  const Problem P = problem(info, prob);
  const sinkhorn::Params p = params(hyper);
  const int row0 = x[1] + 32 * int(sg);
  const int n_rows = clamp(x[2] - row0, 0, 32);
  device const float* rows = K + P.mat + row0 * P.c;
  device const float* vb = v_bar + P.col;

  // K v_bar, one row at a time with the lanes over its columns; lane r keeps the dot product of row r
  float kv = 0.0f;
  for (int r = 0; r < n_rows; ++r) {
    float s = 0.0f;
    for (int j = lane; j < P.c; j += 32) s += rows[r * P.c + j] * vb[j];
    s = simd_sum(s);
    if (int(lane) == r) kv = s;
  }

  // Per row (lane r of the simdgroup): u_hat, the translated u of the previous iteration and the scalars
  float uh = 0.0f, a_hat = 0.0f, u_max = 0.0f, bad = 0.0f, du = 0.0f, mu = 0.0f;
  if (int(lane) < n_rows) {
    const int r = P.row + row0 + int(lane);
    if (n_iter[prob] > 0) {
      const float u_next = u_hat[r] * state[STATE_SIZE * prob], u_prev = u[r];
      du = fabs(u_next - u_prev);
      mu = max(fabs(u_next), fabs(u_prev));
      u[r] = u_next;
    }
    uh = sinkhorn::u_hat(a[r], kv, p);
    u_hat[r] = uh;
    a_hat = sinkhorn::mass(a[r], uh, p.ratio_1);
    u_max = uh;
    bad = sinkhorn::not_finite(uh) ? 1.0f : 0.0f;
  }
  a_hat = simd_sum(a_hat), u_max = simd_max(u_max), bad = simd_max(bad), du = simd_max(du), mu = simd_max(mu);
  if (lane == 0) {
    scratch[sg][0] = a_hat, scratch[sg][1] = u_max, scratch[sg][2] = bad, scratch[sg][3] = du, scratch[sg][4] = mu;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float out[PARTIALS] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int w = 0; w < SIMDS; ++w) {
      out[0] += scratch[w][0];
      for (int k = 1; k < PARTIALS; ++k) out[k] = max(out[k], scratch[w][k]);
    }
    for (int k = 0; k < PARTIALS; ++k) partials[PARTIALS * blk + k] = out[k];
  }

  // K^T u_hat: the rows again (now from the cache), u_hat of row r broadcast from lane r, a tile of columns over the
  // lanes with the accumulators in registers, then summed over the simdgroups
  device float* g = partial_cols + P.pcol + (int(blk) - P.first_block) * P.c;
  for (int t0 = 0; t0 < P.c; t0 += TILE_COLS) {
    float acc[COLS_PER_LANE] = {};
    for (int r = 0; r < n_rows; ++r) {
      device const float* row = rows + r * P.c + t0;
      const float ur = simd_broadcast(uh, ushort(r));
      for (int k = 0; k < COLS_PER_LANE; ++k) {
        const int j = int(lane) + 32 * k;
        if (t0 + j < P.c) acc[k] += row[j] * ur;
      }
    }
    for (int k = 0; k < COLS_PER_LANE && t0 + 32 * k < P.c; ++k) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      cols[sg][lane] = acc[k];
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const int j = t0 + 32 * k + int(lane);
      if (sg == 0 && j < P.c) {
        float s = 0.0f;
        for (int w = 0; w < SIMDS; ++w) s += cols[w][lane];
        g[j] = s;
      }
    }
  }
}

// The columns pass (per problem): the convergence of the previous iteration, the normalization of u_bar, v_bar, the
// translation t and v. v_new holds v_hat, then v_bar; each thread keeps to its own columns
kernel void sinkhorn_columns(
    device const float* b [[buffer(0)]],
    device float* v [[buffer(1)]],
    device float* v_bar [[buffer(2)]],
    device float* v_new [[buffer(3)]],
    device const float* partials [[buffer(4)]],
    device const float* partial_cols [[buffer(5)]],
    device float* state [[buffer(6)]],
    device int* status [[buffer(7)]],
    device int* n_iter [[buffer(8)]],
    device const int* info [[buffer(9)]],
    device const float* hyper [[buffer(10)]],
    uint prob [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float scratch[SIMDS];
  if (status[prob] != sinkhorn::kRunning) return;
  const Problem P = problem(info, prob);
  const sinkhorn::Params p = params(hyper);
  float a_hat = 0.0f, u_max = 0.0f, bad = 0.0f, du = 0.0f, mu = 0.0f;
  for (int k = tid; k < P.n_blocks; k += THREADS) {
    device const float* x = partials + PARTIALS * (P.first_block + k);
    a_hat += x[0], u_max = max(u_max, x[1]), bad = max(bad, x[2]), du = max(du, x[3]), mu = max(mu, x[4]);
  }
  a_hat = tg_sum(a_hat, scratch, sg, lane);
  u_max = tg_max(u_max, scratch, sg, lane);
  bad = tg_max(bad, scratch, sg, lane);
  du = tg_max(du, scratch, sg, lane);
  mu = tg_max(mu, scratch, sg, lane);
  device float* st = state + STATE_SIZE * prob;
  if (n_iter[prob] > 0 && sinkhorn::relative_change(du, mu, st[1], st[2]) < p.stop_thr) {
    if (tid == 0) status[prob] = sinkhorn::kConverged;  // u (translated by the rows pass) and v are converged
    return;
  }

  float s = 0.0f;
  for (int j = tid; j < P.c; j += THREADS) s += sinkhorn::mass(b[P.col + j], v_bar[P.col + j], p.ratio_2);
  const float b_mass_prev = tg_sum(s, scratch, sg, lane);
  const float norm = sinkhorn::u_norm(a_hat, b_mass_prev, p);
  const float a_mass = sinkhorn::scaled_mass(a_hat, norm, p.ratio_1);
  bool error = bad > 0.0f || sinkhorn::not_positive_finite(a_hat) || sinkhorn::not_positive_finite(b_mass_prev) ||
               sinkhorn::not_finite(norm) || sinkhorn::not_finite(u_max * norm) ||
               sinkhorn::not_positive_finite(a_mass);

  s = 0.0f;
  for (int j = tid; j < P.c; j += THREADS) {
    float g = 0.0f;
    for (int k = 0; k < P.n_blocks; ++k) g += partial_cols[P.pcol + k * P.c + j];
    const float ktu = norm * g;
    const float bj = b[P.col + j];
    error = error || (bj != 0.0f && ktu == 0.0f);
    const float vh = sinkhorn::v_hat(bj, ktu, p);
    v_new[P.col + j] = vh;
    s += sinkhorn::mass(bj, vh, p.ratio_2);
  }
  const float b_hat = tg_sum(s, scratch, sg, lane);
  const float v_scale = sinkhorn::v_norm(a_mass, b_hat, p);
  error = error || sinkhorn::not_positive_finite(b_hat) || sinkhorn::not_finite(v_scale);
  s = 0.0f;
  float v_max = 0.0f;
  for (int j = tid; j < P.c; j += THREADS) {
    const float vb = v_new[P.col + j] * v_scale;
    v_new[P.col + j] = vb;
    v_max = max(v_max, fabs(vb));
    error = error || sinkhorn::not_finite(vb);
    s += sinkhorn::mass(b[P.col + j], vb, p.ratio_2);
  }
  const float b_mass = tg_sum(s, scratch, sg, lane);
  v_max = tg_max(v_max, scratch, sg, lane);
  const float t = sinkhorn::translation(a_mass, b_mass, p);
  const float u_scale = norm * t;
  error = error || sinkhorn::not_positive_finite(b_mass) || sinkhorn::not_positive_finite(t) ||
          sinkhorn::not_finite(u_scale) || sinkhorn::not_finite(u_max * u_scale) || sinkhorn::not_finite(v_max / t);
  if (tg_max(error ? 1.0f : 0.0f, scratch, sg, lane) > 0.0f) {
    if (tid == 0) status[prob] = sinkhorn::kNumericalError;  // u and v stay those of the previous iteration (as POT)
    return;
  }

  float dv = 0.0f, mv = 0.0f;
  for (int j = tid; j < P.c; j += THREADS) {
    const float vb = v_new[P.col + j], v_next = vb / t, v_prev = v[P.col + j];
    dv = max(dv, fabs(v_next - v_prev));
    mv = max(mv, max(fabs(v_next), fabs(v_prev)));
    v[P.col + j] = v_next;
    v_bar[P.col + j] = vb;
  }
  dv = tg_max(dv, scratch, sg, lane);
  mv = tg_max(mv, scratch, sg, lane);
  if (tid == 0) {
    st[0] = u_scale, st[1] = dv, st[2] = mv;
    n_iter[prob] += 1;
  }
}

// The plans u_i K_ij v_j in place of K (per block, a simdgroup per row); a problem stopped by the iteration limit
// still has u = u_hat * scale to apply
kernel void sinkhorn_plan(
    device float* K [[buffer(0)]],
    device const float* u [[buffer(1)]],
    device const float* u_hat [[buffer(2)]],
    device const float* v [[buffer(3)]],
    device const float* state [[buffer(4)]],
    device const int* status [[buffer(5)]],
    device const int* n_iter [[buffer(6)]],
    device const int* info [[buffer(7)]],
    device const int* blocks [[buffer(8)]],
    uint blk [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  device const int* x = blocks + BLOCK_SIZE * blk;
  const int prob = x[0];
  const Problem P = problem(info, prob);
  const bool pending = status[prob] == sinkhorn::kRunning && n_iter[prob] > 0;
  for (int i = x[1] + int(sg); i < x[2]; i += SIMDS) {
    device float* row = K + P.mat + i * P.c;
    const int r = P.row + i;
    const float ur = pending ? u_hat[r] * state[STATE_SIZE * prob] : u[r];
    for (int j = lane; j < P.c; j += 32) row[j] *= ur * v[P.col + j];
  }
}
