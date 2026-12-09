// Visualization of the camera stream and of the keyframe gate.
#pragma once

#include <opencv2/core.hpp>

#include "mono_odometry.h"

namespace cslam {

// The frame (downscaled to `width`), the displacement vectors of the verified
// keypoints (last keyframe -> this frame) in green, and a light in the top left
// corner: green = this frame is a keyframe, red = it is not.
// Returns BGRA, which is the memory layout of Android's ARGB_8888 ints.
cv::Mat renderPreview(const cv::Mat& gray, const FrameResult& result, int width = 480);

}  // namespace cslam
