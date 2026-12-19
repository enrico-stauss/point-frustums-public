//
// Created by Enrico Stauss on 15.03.24.
//

#pragma once
#include "iou_box3d/iou_utils.h"

// Per-box quantities used by the NMS pre-check (center distance against the half diagonals), shared by the CPU, CUDA
// and Metal implementations. The IoU itself is evaluated by iou_box3d::BoxOverlap on the raw corners.
IOU_CONSTANT constexpr int kBoxMetaSize = 4; // [center_x, center_y, center_z, half diagonal]

IOU_HOST_DEVICE void ComputeBoxMeta(const IOU_GLOBAL float *box, IOU_GLOBAL float *meta) {
  iou_box3d::Point<float> corners[8];
  iou_box3d::LoadBox(box, corners);
  const iou_box3d::Point<float> center = iou_box3d::BoxCenter(corners);
  // The radius of the sphere around the center that contains the box: the largest center to corner distance (half the
  // space diagonal of a box)
  float radius_sq = 0.0f;
  for (int k = 0; k < 8; ++k) {
    const iou_box3d::Point<float> d = corners[k] - center;
    radius_sq = fmax(radius_sq, d.x * d.x + d.y * d.y + d.z * d.z);
  }
  meta[0] = center.x;
  meta[1] = center.y;
  meta[2] = center.z;
  meta[3] = sqrt(radius_sq);
}

// Returns true if the center distance exceeds distance_threshold times the sum of the half diagonals of the boxes. For
// distance_threshold >= 1 the enclosing spheres are disjoint, the boxes cannot overlap and skipping the IoU is exact;
// smaller values also skip overlapping pairs (faster, but duplicates may survive).
IOU_HOST_DEVICE bool ExceedsDistance(const IOU_GLOBAL float *meta_i, const IOU_GLOBAL float *meta_j,
                                     const float distance_threshold) {
  if (distance_threshold < 0.0f) {
    return true;
  }
  const float dx = meta_i[0] - meta_j[0];
  const float dy = meta_i[1] - meta_j[1];
  const float dz = meta_i[2] - meta_j[2];
  const float limit = distance_threshold * (meta_i[3] + meta_j[3]);
  return dx * dx + dy * dy + dz * dz > limit * limit;
}
