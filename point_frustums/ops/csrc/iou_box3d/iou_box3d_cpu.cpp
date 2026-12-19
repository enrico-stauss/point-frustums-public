/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "iou_box3d/iou_utils.h"
#include <ATen/Parallel.h>
#include <torch/extension.h>
#include <tuple>
#include <vector>

namespace {

struct BoxAABB {
  float lo_x, lo_y, lo_z;
  float hi_x, hi_y, hi_z;
  bool non_finite;
};

void ComputeAABBs(const float *boxes, const int64_t count, std::vector<BoxAABB> &aabbs) {
  aabbs.resize(count);
  at::parallel_for(0, count, 256, [&](int64_t begin, int64_t end) {
    for (int64_t i = begin; i < end; ++i) {
      const float *b = boxes + 24 * i;
      bool bad = iou_box3d::IsNotFiniteFloat(b[0]) || iou_box3d::IsNotFiniteFloat(b[1]) ||
                 iou_box3d::IsNotFiniteFloat(b[2]);
      float lo_x = b[0], hi_x = b[0];
      float lo_y = b[1], hi_y = b[1];
      float lo_z = b[2], hi_z = b[2];
      for (int c = 1; c < 8; ++c) {
        const float x = b[3 * c], y = b[3 * c + 1], z = b[3 * c + 2];
        bad = bad || iou_box3d::IsNotFiniteFloat(x) || iou_box3d::IsNotFiniteFloat(y) ||
              iou_box3d::IsNotFiniteFloat(z);
        lo_x = fminf(lo_x, x);
        hi_x = fmaxf(hi_x, x);
        lo_y = fminf(lo_y, y);
        hi_y = fmaxf(hi_y, y);
        lo_z = fminf(lo_z, z);
        hi_z = fmaxf(hi_z, z);
      }
      aabbs[i] = {lo_x, lo_y, lo_z, hi_x, hi_y, hi_z, bad};
    }
  });
}

inline bool AABBDisjoint(const BoxAABB &a, const BoxAABB &b) {
  return a.hi_x < b.lo_x || b.hi_x < a.lo_x || a.hi_y < b.lo_y || b.hi_y < a.lo_y || a.hi_z < b.lo_z ||
         b.hi_z < a.lo_z;
}

} // namespace

std::tuple<at::Tensor, at::Tensor> IoUBox3DCpu(const at::Tensor &boxes1, const at::Tensor &boxes2) {
  TORCH_CHECK(boxes1.dim() == 3 && boxes2.dim() == 3 && boxes1.size(1) == 8 && boxes1.size(2) == 3 &&
                  boxes2.size(1) == 8 && boxes2.size(2) == 3,
              "Boxes must have shape (N, 8, 3)");
  const int64_t N = boxes1.size(0);
  const int64_t M = boxes2.size(0);
  auto float_opts = boxes1.options().dtype(torch::kFloat32);
  torch::Tensor vols = at::empty({N, M}, float_opts);
  torch::Tensor ious = at::empty({N, M}, float_opts);
  if (N == 0 || M == 0) {
    return std::make_tuple(vols, ious);
  }

  const float *boxes1_data = boxes1.data_ptr<float>();
  const float *boxes2_data = boxes2.data_ptr<float>();
  float *vols_data = vols.data_ptr<float>();
  float *ious_data = ious.data_ptr<float>();

  std::vector<BoxAABB> aabb1, aabb2;
  ComputeAABBs(boxes1_data, N, aabb1);
  ComputeAABBs(boxes2_data, M, aabb2);

  at::parallel_for(0, N * M, 64, [&](int64_t begin, int64_t end) {
    int64_t n = begin / M;
    int64_t m = begin % M;
    for (int64_t i = begin; i < end; ++i) {
      const BoxAABB &a = aabb1[n];
      const BoxAABB &b = aabb2[m];
      if (!a.non_finite && !b.non_finite && AABBDisjoint(a, b)) {
        vols_data[i] = 0.0f;
        ious_data[i] = 0.0f;
      } else {
        iou_box3d::BoxOverlap(boxes1_data + 24 * n, boxes2_data + 24 * m, vols_data[i], ious_data[i]);
      }
      if (++m == M) {
        m = 0;
        ++n;
      }
    }
  });
  return std::make_tuple(vols, ious);
}

// Modification that only evaluates the IoU between boxes1[n] and boxes2[n]
std::tuple<at::Tensor, at::Tensor> IoUBox3DCpuPairwise(const at::Tensor &boxes1, const at::Tensor &boxes2) {
  TORCH_CHECK(boxes1.dim() == 3 && boxes2.dim() == 3 && boxes1.size(1) == 8 && boxes1.size(2) == 3 &&
                  boxes2.size(1) == 8 && boxes2.size(2) == 3,
              "Boxes must have shape (N, 8, 3)");
  TORCH_CHECK(boxes1.size(0) == boxes2.size(0), "The pairwise IoU3D requires boxes to be of the same shape (N, 8, 3)");
  const int64_t N = boxes1.size(0);
  auto float_opts = boxes1.options().dtype(torch::kFloat32);
  torch::Tensor vols = at::empty({N}, float_opts);
  torch::Tensor ious = at::empty({N}, float_opts);
  if (N == 0) {
    return std::make_tuple(vols, ious);
  }

  const float *boxes1_data = boxes1.data_ptr<float>();
  const float *boxes2_data = boxes2.data_ptr<float>();
  float *vols_data = vols.data_ptr<float>();
  float *ious_data = ious.data_ptr<float>();

  at::parallel_for(0, N, 64, [&](int64_t begin, int64_t end) {
    for (int64_t n = begin; n < end; ++n) {
      iou_box3d::BoxOverlap(boxes1_data + 24 * n, boxes2_data + 24 * n, vols_data[n], ious_data[n]);
    }
  });
  return std::make_tuple(vols, ious);
}
