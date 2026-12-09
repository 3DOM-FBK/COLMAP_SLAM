// Self-calibration of the focal length by bundle adjustment (Ceres).
//
// Cameras (poses), 3D tie points and one shared focal length are refined by
// minimizing the reprojection error of the 2D observations. Pinhole model:
//   u = f * X/Z + cx,  v = f * Y/Z + cy,  (X, Y, Z) = R * P + t
// The principal point (cx, cy) is fixed (not refined) and there is no lens
// distortion. fx = fy = f. The first camera is held fixed; the scale of a
// monocular reconstruction is free (the damped Levenberg-Marquardt steps handle
// that gauge freedom).
#pragma once

#include <string>
#include <vector>

#include <opencv2/core.hpp>

namespace cslam {

struct BaObservation {
    int frame = 0;  // index into BaInput::T_cw
    int point = 0;  // index into BaInput::points
    double u = 0, v = 0;  // pixels
};

struct BaInput {
    std::vector<cv::Matx44d> T_cw;      // world -> camera, one per frame (the first is held fixed)
    std::vector<cv::Point3d> points;    // world frame
    std::vector<BaObservation> observations;
    double focal0 = 0;                  // initial focal length (pixels)
    double cx = 0, cy = 0;              // principal point (pixels), kept fixed
};

struct BaResult {
    bool ok = false;
    double focal = 0;  // refined focal length (pixels)
    double rmse_before = 0, rmse_after = 0;  // reprojection RMSE (pixels)
    int num_frames = 0, num_points = 0, num_observations = 0;  // what was used
    int iterations = 0;
    std::string message;
};

// Only points seen in at least two frames are used. The focal length is
// constrained to [0.2, 5] times focal0. ok is false if the problem is too small
// or the solver did not produce a usable solution.
BaResult refineFocal(const BaInput& input);

}  // namespace cslam
