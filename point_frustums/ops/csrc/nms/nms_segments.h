#pragma once
#include <ATen/ATen.h>
#include <limits>
#include <tuple>

// The order of the boxes for the NMS (CPU and CUDA, host code): grouped by label and within each label by ascending
// score, with NaN scores placed strictly before all valid scores (including -inf) so NaN-score boxes can never
// suppress valid boxes. Box order[p] only has to be compared with the boxes order[p + 1], ..., order[segment_end[p] - 1],
// the boxes of its label with a higher score. Returns (order, segment_end).
inline std::tuple<at::Tensor, at::Tensor> ClassSegments(const at::Tensor &labels, const at::Tensor &scores) {
  // Stable sorts: by score (with NaN mapped to -inf), then by validity (NaN=0 < valid=1), then by label
  const at::Tensor is_valid = scores.isnan().logical_not();
  const at::Tensor clean_scores = at::where(is_valid, scores, -std::numeric_limits<float>::infinity());
  const at::Tensor by_score = std::get<1>(clean_scores.sort(/*stable=*/true, /*dim=*/0, /*descending=*/false));
  const at::Tensor by_valid =
      std::get<1>(is_valid.index_select(0, by_score).to(at::kByte).sort(/*stable=*/true, 0, false));
  const at::Tensor by_score_valid = by_score.index_select(0, by_valid);
  const at::Tensor by_label = std::get<1>(labels.index_select(0, by_score_valid).sort(/*stable=*/true, 0, false));
  const at::Tensor order = by_score_valid.index_select(0, by_label).to(at::kLong).contiguous();
  const at::Tensor sorted_labels = labels.index_select(0, order).contiguous();
  const at::Tensor segment_end =
      at::searchsorted(sorted_labels, sorted_labels, /*out_int32=*/false, /*right=*/true).to(at::kLong).contiguous();
  return {order, segment_end};
}
