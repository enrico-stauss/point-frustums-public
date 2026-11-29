#pragma once
#include <ATen/ATen.h>
#include <tuple>

// The order of the boxes for the NMS (CPU and CUDA, host code): grouped by label and within each label by ascending
// score. Box order[p] only has to be compared with the boxes order[p + 1], ..., order[segment_end[p] - 1], the boxes of
// its label with a higher score. Returns (order, segment_end, the length of the longest segment).
inline std::tuple<at::Tensor, at::Tensor, int64_t> ClassSegments(const at::Tensor &labels, const at::Tensor &scores) {
  // Two stable sorts: by score, then by label (keeps the score order within each label)
  const at::Tensor by_score = std::get<1>(scores.sort(/*stable=*/true, /*dim=*/0, /*descending=*/false));
  const at::Tensor by_label = std::get<1>(labels.index_select(0, by_score).sort(/*stable=*/true, 0, false));
  const at::Tensor order = by_score.index_select(0, by_label).to(at::kLong).contiguous();
  const at::Tensor sorted_labels = labels.index_select(0, order).contiguous();
  const at::Tensor segment_end =
      at::searchsorted(sorted_labels, sorted_labels, /*out_int32=*/false, /*right=*/true).to(at::kLong).contiguous();
  // The segment end minus the position is largest at the start of each segment
  const int64_t max_segment = (segment_end - at::arange(segment_end.size(0), segment_end.options())).max().item<int64_t>();
  return {order, segment_end, max_segment};
}
