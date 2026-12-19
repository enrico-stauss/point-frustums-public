/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include "utils/pytorch3d_cutils.h"
#include <torch/extension.h>
#include <tuple>

// Calculate the intersection volume and IoU metric for two batches of boxes
//
// Args:
//     boxes1: tensor of shape (N, 8, 3) of the coordinates of the 1st boxes
//     boxes2: tensor of shape (M, 8, 3) of the coordinates of the 2nd boxes
// Returns:
//     vol: (N, M) tensor of the volume of the intersecting convex shapes
//     iou: (N, M) tensor of the intersection over union which is
//          defined as: `iou = vol / (vol1 + vol2 - vol)`

// CPU implementation
std::tuple<at::Tensor, at::Tensor> IoUBox3DCpu(const at::Tensor &boxes1, const at::Tensor &boxes2);

std::tuple<at::Tensor, at::Tensor> IoUBox3DCpuPairwise(const at::Tensor &boxes1, const at::Tensor &boxes2);

// CUDA implementation
std::tuple<at::Tensor, at::Tensor> IoUBox3DCuda(const at::Tensor &boxes1, const at::Tensor &boxes2);

std::tuple<at::Tensor, at::Tensor> IoUBox3DCudaPairwise(const at::Tensor &boxes1, const at::Tensor &boxes2);

// Implementation which is exposed
inline std::tuple<at::Tensor, at::Tensor> IoUBox3D(const at::Tensor &boxes1, const at::Tensor &boxes2) {
  TORCH_CHECK(boxes1.scalar_type() == at::kFloat && boxes2.scalar_type() == at::kFloat,
              "boxes1 and boxes2 must be float32 tensors");
  if (boxes1.is_cuda() || boxes2.is_cuda()) {
#if defined(WITH_CUDA) || defined(WITH_HIP)
    CHECK_CUDA(boxes1);
    CHECK_CUDA(boxes2);
    return IoUBox3DCuda(boxes1.contiguous(), boxes2.contiguous());
#else
    AT_ERROR("Not compiled with GPU support.");
#endif
  }
  TORCH_CHECK(boxes1.is_cpu() && boxes2.is_cpu(), "boxes1 and boxes2 must be CPU or CUDA tensors");
  return IoUBox3DCpu(boxes1.contiguous(), boxes2.contiguous());
}

// Additional modification that only evaluates pairs
inline std::tuple<at::Tensor, at::Tensor> IoUBox3DPairwise(const at::Tensor &boxes1, const at::Tensor &boxes2) {
  TORCH_CHECK(boxes1.scalar_type() == at::kFloat && boxes2.scalar_type() == at::kFloat,
              "boxes1 and boxes2 must be float32 tensors");
  if (boxes1.is_cuda() || boxes2.is_cuda()) {
#if defined(WITH_CUDA) || defined(WITH_HIP)
    CHECK_CUDA(boxes1);
    CHECK_CUDA(boxes2);
    return IoUBox3DCudaPairwise(boxes1.contiguous(), boxes2.contiguous());
#else
    AT_ERROR("Not compiled with GPU support.");
#endif
  }
  TORCH_CHECK(boxes1.is_cpu() && boxes2.is_cpu(), "boxes1 and boxes2 must be CPU or CUDA tensors");
  return IoUBox3DCpuPairwise(boxes1.contiguous(), boxes2.contiguous());
}