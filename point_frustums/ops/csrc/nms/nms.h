//
// Created by Enrico Stauss on 18.01.24.
//

#pragma once
#include "utils/pytorch3d_cutils.h"
#include <torch/extension.h>

// CPU implementation
at::Tensor NMSCpu(const at::Tensor &labels, const at::Tensor &scores, const at::Tensor &boxes,
                  const double iou_threshold, const double distance_threshold);

// CUDA implementation
at::Tensor NMSCuda(const at::Tensor &labels, const at::Tensor &scores, const at::Tensor &boxes,
                   const double iou_threshold, const double distance_threshold);

// Main Entrypoint
inline at::Tensor NMS(const at::Tensor &labels, const at::Tensor &scores, const at::Tensor &boxes,
                      const double iou_threshold, const double distance_threshold) {
  TORCH_CHECK(labels.dim() == 1 && scores.dim() == 1, "labels and scores must be 1D tensors");
  TORCH_CHECK(boxes.dim() == 3 && boxes.size(1) == 8 && boxes.size(2) == 3, "Boxes must be of shape (N, 8, 3)");
  TORCH_CHECK(boxes.size(0) == scores.size(0) && labels.size(0) == scores.size(0),
              "The number of labels, scores and boxes must be equal");
  TORCH_CHECK(boxes.scalar_type() == at::kFloat && scores.scalar_type() == at::kFloat,
              "boxes and scores must be float32 tensors");
  TORCH_CHECK(at::isIntegralType(labels.scalar_type(), /*includeBool=*/false), "labels must be an integer tensor");
  if (labels.is_cuda() || scores.is_cuda() || boxes.is_cuda()) {
#if defined(WITH_CUDA) || defined(WITH_HIP)
    CHECK_CUDA(labels);
    CHECK_CUDA(scores);
    CHECK_CUDA(boxes);
    return NMSCuda(labels.contiguous(), scores.contiguous(), boxes.contiguous(), iou_threshold, distance_threshold);
#else
    AT_ERROR("Not compiled with GPU support.");
#endif
  }
  TORCH_CHECK(labels.is_cpu() && scores.is_cpu() && boxes.is_cpu(),
              "labels, scores and boxes must be CPU or CUDA tensors");
  return NMSCpu(labels.contiguous(), scores.contiguous(), boxes.contiguous(), iou_threshold, distance_threshold);
}
