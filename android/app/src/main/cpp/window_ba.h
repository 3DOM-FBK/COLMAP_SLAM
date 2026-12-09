// Sliding-window bundle adjustment for the "window_ba" solver (Ceres).
//
// The last X keyframes (poses), the 3D points they observe and the 2D observations are
// refined together. Observations are undistorted, normalized image coordinates (the lens
// model is applied before, so any distortion model works); the residual is the
// reprojection error in pixels, f * (X/Z - x, Y/Z - y). The intrinsics are fixed.
//
// Gauge: the monocular scale is fixed by keeping the first `num_fixed` poses of the
// window constant (the two oldest: they were already refined in the previous windows).
// Points seen in fewer than two window frames are not refined.
#pragma once

#include <vector>

#include <opencv2/core.hpp>

namespace cslam {

struct WindowObs {
    int frame = 0;        // index into WindowInput::T_cw
    int point = 0;        // index into WindowInput::points
    double x = 0, y = 0;  // undistorted normalized coordinates
};

struct WindowInput {
    std::vector<cv::Matx44d> T_cw;    // world -> camera, oldest first
    int num_fixed = 2;                // the first num_fixed poses are held constant
    std::vector<cv::Point3d> points;  // world frame
    std::vector<WindowObs> observations;
    double focal = 1.0;      // pixels: converts normalized residuals to pixels
    double huber_px = 1.5;   // robust loss scale
    int max_iterations = 15;
};

struct WindowResult {
    bool ok = false;
    std::vector<cv::Matx44d> T_cw;    // refined poses (same order)
    std::vector<cv::Point3d> points;  // refined points
    double rmse_before = 0, rmse_after = 0;  // reprojection RMSE (px)
    int iterations = 0;
};

WindowResult solveWindow(const WindowInput& input);

}  // namespace cslam
