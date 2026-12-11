// Visual-inertial sliding-window bundle adjustment (Ceres).
//
// Extends window_ba.h with the IMU: every keyframe of the window also has a velocity and
// gyro / accelerometer biases, consecutive keyframes are linked by a preintegrated IMU factor
// (Forster et al., first-order bias correction) and by a bias random walk, and the window
// shares a scale (metric = scale * map units) and the gravity direction (norm fixed). The
// visual residuals are the same as in window_ba.h.
//
// Gauge: the first `num_fixed` poses of the window are constant (the two oldest, already
// refined in earlier windows), which fixes the arbitrary scale of the visual map; the scale
// variable then expresses the metric size of that map. A weak prior holds the biases of the
// oldest keyframe near zero.
#pragma once

#include <vector>

#include <Eigen/Dense>

#include "imu.h"
#include "window_ba.h"

namespace cslam {

struct ViWindowInput {
    std::vector<cv::Matx44d> T_cw;  // world -> camera, oldest first
    std::vector<Eigen::Vector3d> v, bg, ba;  // per keyframe: velocity (metric, world), biases
    std::vector<Preintegration> pre;  // pre[k]: keyframe k -> k+1 (size n - 1), all valid
    ImuExtrinsics ext;
    ImuNoise noise;
    double scale = 1;
    Eigen::Vector3d gravity_dir = Eigen::Vector3d(0, 1, 0);  // unit
    double gravity_norm = 9.81;
    int num_fixed = 2;
    // Metric map: the scale stays at `scale` (1 after the map was made metric at the IMU init).
    bool fix_scale = false;
    // Prior on the biases of the oldest keyframe, centred on their current values (std dev).
    double prior_sigma_bg = 2e-3;  // rad/s
    double prior_sigma_ba = 2e-2;  // m/s^2
    std::vector<cv::Point3d> points;
    std::vector<WindowObs> observations;
    double focal = 1.0;
    double huber_px = 1.5;
    int max_iterations = 15;
};

struct ViWindowResult {
    bool ok = false;
    std::vector<cv::Matx44d> T_cw;
    std::vector<Eigen::Vector3d> v, bg, ba;
    std::vector<cv::Point3d> points;
    double scale = 1;
    Eigen::Vector3d gravity_dir = Eigen::Vector3d(0, 1, 0);
    double rmse_before = 0, rmse_after = 0;  // visual reprojection RMSE (px)
    double imu_rmse = 0;  // RMS of the whitened IMU residuals after the solve (~1 if the noise is right)
    int iterations = 0;
};

ViWindowResult solveViWindow(const ViWindowInput& input);

}  // namespace cslam
