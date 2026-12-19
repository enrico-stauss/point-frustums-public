//
// Created by Enrico Stauss on 18.01.24.
//
#include "nms/nms_segments.h"
#include "nms/nms_utils.h"
#include "iou_box3d/iou_utils.h"
#include <ATen/Parallel.h>
#include <torch/extension.h>

// Strategy:
// 1. Order the boxes by label and within each label by ascending score (class segments)
// 2. Precalculate the center and half diagonal of each box
// 3. For each box i (parallelized): iterate over the boxes j of its label with a higher score
//  - Skip if the center distance exceeds the threshold times the sum of the half diagonals (no overlap possible)
//  - Evaluate the IoU; if it reaches the threshold, box i is removed (a better scoring duplicate exists)
at::Tensor NMSCpu(const at::Tensor &labels_t, const at::Tensor &scores, const at::Tensor &boxes,
                  const double iou_threshold, const double distance_threshold) {
  TORCH_CHECK(labels_t.dim() == 1 && scores.dim() == 1, "labels and scores must be 1D tensors");
  TORCH_CHECK(boxes.dim() == 3 && boxes.size(1) == 8 && boxes.size(2) == 3, "Boxes must be of shape (N, 8, 3)");
  TORCH_CHECK(boxes.size(0) == scores.size(0), "The number of boxes must equal the number of scores");
  TORCH_CHECK(labels_t.size(0) == scores.size(0), "The number of labels must equal the number of scores");
  if (labels_t.numel() == 0) {
    return at::empty({0}, boxes.options().dtype(at::kBool));
  }

  const int64_t N = labels_t.size(0);
  const float *boxes_data = boxes.data_ptr<float>();
  const float iou_thr = static_cast<float>(iou_threshold);
  const float dist_thr = static_cast<float>(distance_threshold);

  std::vector<float> meta(N * kBoxMetaSize);
  at::parallel_for(0, N, 256, [&](int64_t begin, int64_t end) {
    for (int64_t i = begin; i < end; ++i) {
      ComputeBoxMeta(boxes_data + 24 * i, meta.data() + kBoxMetaSize * i);
    }
  });

  const auto [order_t, segment_end_t] = ClassSegments(labels_t, scores);
  const int64_t *order = order_t.data_ptr<int64_t>();
  const int64_t *segment_end = segment_end_t.data_ptr<int64_t>();

  // Mask of the boxes that are kept
  at::Tensor remains_t = torch::ones({N}, labels_t.options().dtype(at::kBool));
  bool *remains = remains_t.data_ptr<bool>();

  // Each box only depends on the boxes with a higher score, not on whether those are kept, so the outer loop can be
  // parallelized.
  at::parallel_for(0, N, 16, [&](int64_t begin, int64_t end) {
    for (int64_t p = begin; p < end; ++p) {
      const int64_t i = order[p];
      const float *meta_i = meta.data() + kBoxMetaSize * i;
      for (int64_t q = p + 1; q < segment_end[p]; ++q) {
        const int64_t j = order[q];
        if (ExceedsDistance(meta_i, meta.data() + kBoxMetaSize * j, dist_thr)) {
          continue;
        }
        float vol, iou;
        iou_box3d::BoxOverlap(boxes_data + 24 * i, boxes_data + 24 * j, vol, iou);
        if (iou >= iou_thr) {
          remains[i] = false;
          break;
        }
      }
    }
  });

  return remains_t;
}
