//
// Created by Enrico Stauss on 19.01.24.
//
#include "iou_box3d/iou_utils.h"
#include "nms/nms_segments.h"
#include "nms/nms_utils.h"
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <algorithm>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

constexpr int kWarpSize = 32;

// The CUDA implementation evaluates, one warp per box i, the IoU with the boxes j of the same class (the same segment
// of the class-sorted order) with a higher score that are close enough, until the first one reaches the threshold. If the IoU reaches the threshold, box i is marked as duplicate (it has a better scoring
// alternative) and is removed. This is equivalent to the CPU implementation.

__global__ void BoxesMetaKernel(const float *__restrict__ boxes, // (N, 8, 3)
                                const int64_t N,
                                float *__restrict__ meta) { // (N, kBoxMetaSize)
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= N) {
    return;
  }
  ComputeBoxMeta(boxes + 24 * tid, meta + kBoxMetaSize * tid);
}

// One warp per box i = order[p] (threadIdx.x is the lane, threadIdx.y the box within the block): the lanes evaluate the
// higher-scoring boxes of the same label (order[p + 1], ..., order[segment_end[p] - 1]) in chunks of 32 and stop as
// soon as any lane finds a duplicate (close enough and IoU >= iou_threshold).
__global__ void NMSDuplicateKernel(const float *__restrict__ boxes,         // (N, 8, 3)
                                   const float *__restrict__ meta,          // (N, kBoxMetaSize)
                                   const int64_t *__restrict__ order,       // (N,) by label, then ascending score
                                   const int64_t *__restrict__ segment_end, // (N,) end of the label segment
                                   const int64_t N, const float iou_threshold, const float distance_threshold,
                                   bool *__restrict__ is_duplicate) { // (N,)
  const int64_t p = static_cast<int64_t>(blockIdx.x) * blockDim.y + threadIdx.y;
  if (p >= N) {
    return; // uniform within the warp, all lanes share p
  }
  const int64_t i = order[p];
  const int64_t end = segment_end[p];
  for (int64_t base = p + 1; base < end; base += kWarpSize) {
    const int64_t q = base + threadIdx.x;
    bool found = false;
    if (q < end) {
      const int64_t j = order[q];
      if (!ExceedsDistance(meta + kBoxMetaSize * i, meta + kBoxMetaSize * j, distance_threshold)) {
        float vol, iou;
        iou_box3d::BoxOverlap(boxes + 24 * i, boxes + 24 * j, vol, iou);
        found = iou >= iou_threshold;
      }
    }
    if (__any_sync(0xffffffff, found)) {
      if (threadIdx.x == 0) {
        is_duplicate[i] = true;
      }
      return;
    }
  }
}

at::Tensor NMSCuda(const at::Tensor &labels, const at::Tensor &scores, const at::Tensor &boxes,
                   const double iou_threshold, const double distance_threshold) {
  // Check inputs are on the same device
  at::TensorArg labels_t{labels, "labels", 1}, scores_t{scores, "scores", 2}, boxes_t{boxes, "boxes", 3};
  at::CheckedFrom c = "NMSCuda";
  at::checkAllSameGPU(c, {boxes_t, scores_t, labels_t});
  at::checkAllSameType(c, {boxes_t, scores_t});
  TORCH_CHECK(boxes.scalar_type() == at::kFloat, "boxes and scores must be float32");
  TORCH_CHECK(labels.dim() == 1 && scores.dim() == 1, "labels and scores must be 1D tensors");

  TORCH_CHECK(boxes.dim() == 3 && boxes.size(1) == 8 && boxes.size(2) == 3, "Boxes must be of shape (N, 8, 3)");
  TORCH_CHECK(boxes.size(0) == scores.size(0), "The number of boxes must equal the number of scores");
  TORCH_CHECK(labels.size(0) == scores.size(0), "The number of labels must equal the number of scores");

  const int64_t N = boxes.size(0);
  if (N == 0) {
    return at::empty({0}, boxes.options().dtype(at::kBool));
  }

  // Set the device for the kernel launch based on the device of the boxes
  at::cuda::CUDAGuard device_guard(boxes.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  // 0. Order by label and within each label by ascending score
  const auto [order, segment_end] = ClassSegments(labels, scores);

  // 1. Evaluate the center and half diagonal of all boxes
  auto meta = at::empty({N, kBoxMetaSize}, boxes.options().dtype(at::kFloat));
  const int64_t threads_meta = 256;
  BoxesMetaKernel<<<(N + threads_meta - 1) / threads_meta, threads_meta, 0, stream>>>(boxes.data_ptr<float>(), N,
                                                                                         meta.data_ptr<float>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  // 2. Mark every box that has a better scoring duplicate of its label
  auto is_duplicate = at::zeros({N}, boxes.options().dtype(at::kBool));
  const dim3 threads(kWarpSize, 8); // 8 warps per block, one box per warp
  const int64_t blocks = (N + threads.y - 1) / threads.y;
  TORCH_CHECK(blocks <= 2147483647, "NMSCuda supports at most ", 2147483647LL * threads.y, " boxes");
  NMSDuplicateKernel<<<blocks, threads, 0, stream>>>(
      boxes.data_ptr<float>(), meta.data_ptr<float>(), order.data_ptr<int64_t>(), segment_end.data_ptr<int64_t>(), N,
      static_cast<float>(iou_threshold), static_cast<float>(distance_threshold), is_duplicate.data_ptr<bool>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  // 3. Keep all boxes that are no duplicate
  return is_duplicate.logical_not();
}
