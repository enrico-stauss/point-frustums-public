// The scalar math of the translation invariant unbalanced Sinkhorn (ReadMe.md), shared by the CPU, CUDA and Metal
// kernels: plain C++ that compiles as host code, as CUDA host and device code, and as Metal Shading Language (the
// Metal kernels are compiled at runtime with this file prepended). Tested in test/ops/csrc/test_sinkhorn_math.cpp.
//
// Notation (ReadMe.md): eps the entropic regularization, rho_1 and rho_2 the KL penalties of the marginals a and b,
// u_hat and v_hat the unnormalized updates, u_bar and v_bar the normalized ones, u and v the translated scalings.
#pragma once

#if defined(__METAL_VERSION__)
#define SINKHORN_FN inline
// The C names of the float functions, as on the CPU and in CUDA
inline float powf(float x, float y) { return pow(x, y); }
inline float expf(float x) { return exp(x); }
inline float fabsf(float x) { return fabs(x); }
inline float fmaxf(float x, float y) { return fmax(x, y); }
#else
#include <cstdint>
#include <cstring>
#include <math.h>
#if defined(__CUDACC__)
#define SINKHORN_FN __host__ __device__ inline
#else
#define SINKHORN_FN inline
#endif
#endif

namespace sinkhorn {

enum Status { kRunning = 0, kConverged = 1, kNumericalError = 2 };

// The exponents of the iteration, derived once from eps, rho_1 and rho_2
struct Params {
  float reg;      // eps
  float fi_1;     // rho_1 / (rho_1 + eps)
  float fi_2;     // rho_2 / (rho_2 + eps)
  float theta_1;  // rho_1 / (eps + rho_1 + rho_2)
  float theta_2;  // rho_2 / (eps + rho_1 + rho_2)
  float ratio_1;  // eps / rho_1
  float ratio_2;  // eps / rho_2
  float shift;    // rho_1 rho_2 / ((rho_1 + rho_2) eps), the exponent of the translation
  float stop_thr;
};

SINKHORN_FN Params make_params(float reg, float rho_1, float rho_2, float stop_thr) {
  Params p;
  p.reg = reg;
  p.fi_1 = rho_1 / (rho_1 + reg);
  p.fi_2 = rho_2 / (rho_2 + reg);
  p.theta_1 = rho_1 / (reg + rho_1 + rho_2);
  p.theta_2 = rho_2 / (reg + rho_1 + rho_2);
  p.ratio_1 = reg / rho_1;
  p.ratio_2 = reg / rho_2;
  p.shift = rho_1 * rho_2 / ((rho_1 + rho_2) * reg);
  p.stop_thr = stop_thr;
  return p;
}

// K_ij = a_i b_j exp(-M_ij / eps)
SINKHORN_FN float kernel_entry(float a, float b, float m, float reg) { return a * b * expf(-m / reg); }

// u_hat_i = (a_i / (K v_bar)_i)^fi_1; a zero-demand row has K_i = 0 and contributes 0
SINKHORN_FN float u_hat(float a, float kv, Params p) { return a == 0.0f ? 0.0f : powf(a / kv, p.fi_1); }

// v_hat_j = (b_j / (K^T u_bar)_j)^fi_2; a zero-supply column has K_:,j = 0 and contributes 0
SINKHORN_FN float v_hat(float b, float ktu, Params p) { return b == 0.0f ? 0.0f : powf(b / ktu, p.fi_2); }

// One term w x^(-ratio) of the masses A = <a, u_bar^(-eps/rho_1)> and B = <b, v_bar^(-eps/rho_2)> (and of A_hat, B_hat)
SINKHORN_FN float mass(float w, float x, float ratio) { return w == 0.0f ? 0.0f : w * powf(x, -ratio); }

// The mass of x * scale from the mass m of x: sum w (x s)^(-ratio) = s^(-ratio) sum w x^(-ratio). The kernels reduce
// the masses of u_hat and scale them, instead of a second pass over the rows for u_bar = u_hat * norm
SINKHORN_FN float scaled_mass(float m, float scale, float ratio) { return m * powf(scale, -ratio); }

// u_bar = u_hat * (B / A_hat)^theta_2, the exact maximization of the translation invariant dual over u_bar
SINKHORN_FN float u_norm(float a_hat, float b, Params p) { return powf(b / a_hat, p.theta_2); }

// v_bar = v_hat * (A / B_hat)^theta_1, the same over v_bar
SINKHORN_FN float v_norm(float a, float b_hat, Params p) { return powf(a / b_hat, p.theta_1); }

// t = exp(lambda* / eps) = (A / B)^(rho_1 rho_2 / ((rho_1 + rho_2) eps)), the optimal translation: u = u_bar t,
// v = v_bar / t
SINKHORN_FN float translation(float a, float b, Params p) { return powf(a / b, p.shift); }

// The stopping criterion of POT: the relative change of u and v (du, dv the largest changes, mu, mv the largest
// magnitudes of the old and new iterate)
SINKHORN_FN float relative_change(float du, float mu, float dv, float mv) {
  return 0.5f * (du / fmaxf(mu, 1.0f) + dv / fmaxf(mv, 1.0f));
}

// NaN or +-inf from the bit pattern: fast math (the default of the Metal compiler, --use_fast_math in CUDA) may
// remove isnan and isinf
SINKHORN_FN bool not_finite(float x) {
#if defined(__METAL_VERSION__)
  const uint bits = as_type<uint>(x);
#elif defined(__CUDA_ARCH__)
  const unsigned bits = __float_as_uint(x);
#else
  uint32_t bits;
  std::memcpy(&bits, &x, sizeof(bits));
#endif
  return (bits & 0x7f800000u) == 0x7f800000u;
}

// True if x is NaN, +-inf, or <= 0 (safe under fast math because not_finite checks the exponent bits)
SINKHORN_FN bool not_positive_finite(float x) { return not_finite(x) || x <= 0.0f; }

} // namespace sinkhorn
