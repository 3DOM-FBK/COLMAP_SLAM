// Self-calibration of the focal length and radial distortion by bundle adjustment (Ceres).
//
// Cameras (poses), 3D tie points and one shared intrinsics set are refined by
// minimizing the reprojection error of the (raw, distorted) 2D observations.
// COLMAP "RADIAL" model:
//   (x, y) = (X/Z, Y/Z),  r2 = x^2 + y^2,  d = 1 + k1 r2 + k2 r2^2
//   u = f * x * d + cx,   v = f * y * d + cy,   (X, Y, Z) = R * P + t
// The principal point (cx, cy) is fixed (not refined), fx = fy = f. The first
// camera is held fixed; the scale of a monocular reconstruction is free (the
// damped Levenberg-Marquardt steps handle that gauge freedom).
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
    double k1_0 = 0, k2_0 = 0;          // initial radial distortion
    bool refine_distortion = true;      // false: k1, k2 stay at their initial values
    bool refine_focal = true;           // false: f, k1, k2 all stay at their initial values
    double cx = 0, cy = 0;              // principal point (pixels), kept fixed
};

struct BaResult {
    bool ok = false;
    double focal = 0;  // refined focal length (pixels)
    double k1 = 0, k2 = 0;  // refined radial distortion
    double rmse_before = 0, rmse_after = 0;  // reprojection RMSE (pixels)
    int num_frames = 0, num_points = 0, num_observations = 0;  // what was used
    int iterations = 0;
    std::string message;
};

// Only points seen in at least two frames are used. The focal length is
// constrained to [0.2, 5] times focal0, k1 and k2 to [-1.5, 1.5]. ok is false if
// the problem is too small or the solver did not produce a usable solution.
BaResult refineFocal(const BaInput& input);

}  // namespace cslam
