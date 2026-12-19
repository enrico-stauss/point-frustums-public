// Tests of the shared Sinkhorn math (point_frustums/ops/csrc/sinkhorn/sinkhorn_math.h), one per function, plus the
// identities the kernels rely on. Built and run by test/ops/test_sinkhorn_math.py; standalone:
//   c++ -std=c++17 -I point_frustums/ops/csrc test/ops/csrc/test_sinkhorn_math.cpp -o /tmp/t && /tmp/t
#include "sinkhorn/sinkhorn_math.h"

#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const char *what, int line) {
  if (!ok) {
    std::printf("FAILED line %d: %s\n", line, what);
    ++failures;
  }
}

#define CHECK(x) check((x), #x, __LINE__)
// Relative closeness in float32
#define CHECK_CLOSE(x, y) check(std::fabs((x) - (y)) <= 1e-5 * std::fmax(1.0, std::fabs(y)), #x " == " #y, __LINE__)

using sinkhorn::Params;

const float kReg = 0.1f, kRho1 = 1.0f, kRho2 = 3.0f;
const Params kP = sinkhorn::make_params(kReg, kRho1, kRho2, 1e-3f);

void test_make_params() {
  CHECK_CLOSE(kP.fi_1, 1.0 / 1.1);
  CHECK_CLOSE(kP.fi_2, 3.0 / 3.1);
  CHECK_CLOSE(kP.theta_1, 1.0 / 4.1);
  CHECK_CLOSE(kP.theta_2, 3.0 / 4.1);
  CHECK_CLOSE(kP.ratio_1, 0.1);
  CHECK_CLOSE(kP.ratio_2, 0.1 / 3.0);
  CHECK_CLOSE(kP.shift, 0.75 / 0.1);
  CHECK(kP.reg == kReg && kP.stop_thr == 1e-3f);
}

void test_kernel_entry() {
  CHECK_CLOSE(sinkhorn::kernel_entry(2.0f, 3.0f, 0.2f, kReg), 6.0 * std::exp(-2.0));
  // A cost far above eps underflows to zero (the numerical error the iteration detects later)
  CHECK(sinkhorn::kernel_entry(1.0f, 1.0f, 1e4f, kReg) == 0.0f);
}

void test_u_hat_and_v_hat() {
  CHECK_CLOSE(sinkhorn::u_hat(2.0f, 0.5f, kP), std::pow(4.0, 1.0 / 1.1));
  CHECK_CLOSE(sinkhorn::v_hat(3.0f, 2.0f, kP), std::pow(1.5, 3.0 / 3.1));
  // K v_bar == 0 (a row of K that underflowed) makes u_hat infinite when a > 0
  CHECK(sinkhorn::not_finite(sinkhorn::u_hat(1.0f, 0.0f, kP)));
  // Zero-demand rows and zero-supply columns produce finite 0 instead of 0/0 = NaN
  CHECK(sinkhorn::u_hat(0.0f, 0.0f, kP) == 0.0f);
  CHECK(sinkhorn::v_hat(0.0f, 0.0f, kP) == 0.0f);
}

void test_mass() {
  CHECK_CLOSE(sinkhorn::mass(2.0f, 4.0f, 0.5f), 1.0);
  // Zero marginal weight must contribute 0 even when scaling is 0 (0 * 0^(-r) would be NaN)
  CHECK(sinkhorn::mass(0.0f, 0.0f, 0.5f) == 0.0f);
}

void test_scaled_mass_equals_the_mass_of_the_scaled_values() {
  // The kernels reduce the mass of u_hat and scale it by the normalization: sum a (u_hat s)^(-r) from sum a u_hat^(-r)
  const std::vector<float> w = {1.0f, 2.0f, 0.5f}, x = {0.3f, 1.7f, 4.0f};
  const float s = 2.5f;
  float of_scaled = 0.0f, m = 0.0f;
  for (size_t i = 0; i < w.size(); ++i) {
    of_scaled += sinkhorn::mass(w[i], x[i] * s, kP.ratio_1);
    m += sinkhorn::mass(w[i], x[i], kP.ratio_1);
  }
  CHECK_CLOSE(sinkhorn::scaled_mass(m, s, kP.ratio_1), of_scaled);
}

void test_u_norm_is_the_exact_maximization() {
  // ReadMe.md: u_bar = u_hat exp(-delta / eps) with delta = eps rho_2 / (eps + rho_1 + rho_2) log(A_hat / B)
  const float a_hat = 2.0f, b = 0.7f;
  const double delta = kReg * kRho2 / (kReg + kRho1 + kRho2) * std::log(a_hat / b);
  CHECK_CLOSE(sinkhorn::u_norm(a_hat, b, kP), std::exp(-delta / kReg));
  CHECK_CLOSE(sinkhorn::v_norm(b, a_hat, kP), std::pow(b / a_hat, 1.0 / 4.1));
}

void test_translation_balances_the_masses() {
  // lambda* solves <a, e^(-(f+lambda)/rho_1)> = <b, e^(-(g-lambda)/rho_2)>: A t^(-eps/rho_1) == B t^(eps/rho_2)
  const float a = 3.0f, b = 0.4f;
  const float t = sinkhorn::translation(a, b, kP);
  CHECK_CLOSE(a * std::pow(t, -kP.ratio_1), b * std::pow(t, kP.ratio_2));
}

void test_relative_change() {
  CHECK_CLOSE(sinkhorn::relative_change(0.2f, 4.0f, 0.1f, 0.5f), 0.5 * (0.05 + 0.1));
}

void test_not_finite() {
  const float inf = std::numeric_limits<float>::infinity();
  CHECK(sinkhorn::not_finite(inf) && sinkhorn::not_finite(-inf));
  CHECK(sinkhorn::not_finite(std::numeric_limits<float>::quiet_NaN()));
  CHECK(!sinkhorn::not_finite(std::numeric_limits<float>::max()));
  CHECK(!sinkhorn::not_finite(std::numeric_limits<float>::denorm_min()) && !sinkhorn::not_finite(0.0f));
  CHECK(sinkhorn::not_positive_finite(0.0f) && sinkhorn::not_positive_finite(-1.0f));
  CHECK(sinkhorn::not_positive_finite(inf) && sinkhorn::not_positive_finite(std::numeric_limits<float>::quiet_NaN()));
  CHECK(!sinkhorn::not_positive_finite(1e-6f));
}

void test_scaled_maximum_detects_every_overflow() {
  // The kernels test u_bar = u_hat * norm only at the largest u_hat: the product is monotonic in u_hat, so if any
  // product overflows, the largest one does
  const std::vector<float> u = {1e-3f, 2e20f, 3e30f};
  const float norm = 1e10f;
  bool any = false;
  for (float x : u) any = any || sinkhorn::not_finite(x * norm);
  CHECK(any && sinkhorn::not_finite(3e30f * norm));
  CHECK(!sinkhorn::not_finite(2e20f * norm));
}

} // namespace

int main() {
  test_make_params();
  test_kernel_entry();
  test_u_hat_and_v_hat();
  test_mass();
  test_scaled_mass_equals_the_mass_of_the_scaled_values();
  test_u_norm_is_the_exact_maximization();
  test_translation_balances_the_masses();
  test_relative_change();
  test_not_finite();
  test_scaled_maximum_detects_every_overflow();
  if (failures == 0) std::printf("all passed\n");
  return failures == 0 ? 0 : 1;
}
