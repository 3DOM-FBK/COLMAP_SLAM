// Constant-velocity Kalman filter of the camera pose (error-state, 12 states).
//
// State: position p (3), linear velocity v (3), orientation error phi (3) and angular
// velocity w (3), with a nominal rotation R_wc. Time is counted in processed frames, so the
// velocities are per frame (keyframes are not equally spaced). Prediction: p += v dt,
// R <- R Exp(w dt) (white-noise acceleration). The measurement is the full pose of a keyframe
// from the odometry (PnP or window bundle adjustment).
//
// The scale of a monocular map is arbitrary, so the position noises are relative: they are
// fractions of the typical step length (metric-free units), estimated from the measurements.
//
// A measurement whose normalized innovation (Mahalanobis distance, 6 dof) exceeds a gate is
// rejected as an outlier: the prediction is returned instead. After max_rejects rejections
// in a row the filter is restarted from the measurement.
#pragma once

#include <memory>

#include <opencv2/core.hpp>

namespace cslam {

struct PoseFilterOptions {
    double accel_noise = 0.2;      // std of the acceleration, fraction of the step per frame^2
    double pos_noise = 0.3;        // measurement std of the position, fraction of the step
    double ang_accel_noise = 0.005;  // std of the angular acceleration (rad / frame^2)
    double rot_noise = 0.01;       // measurement std of the orientation (rad)
    double gate_chi2 = 22.5;       // 6 dof, ~99.9 %
    int max_rejects = 3;
};

class PoseFilter {
public:
    explicit PoseFilter(const PoseFilterOptions& options);
    ~PoseFilter();

    struct Output {
        cv::Matx44d T_wc = cv::Matx44d::eye();  // filtered pose (camera to world)
        bool accepted = true;                   // false: measurement rejected, prediction
        double nis = 0;                         // normalized innovation squared
    };

    void reset();
    // measured: T_world_cam of a keyframe, frame: index of the processed frame.
    Output update(const cv::Matx44d& measured, int frame);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace cslam
