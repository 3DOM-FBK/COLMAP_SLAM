// IMU support for the visual-inertial window bundle adjustment.
//
// Conventions (as Forster et al., "On-manifold preintegration"):
//   body frame b = IMU frame, world frame w = frame of the first camera of the map (arbitrary
//   orientation, so gravity is a state), measurement
//     gyro  = w_b + bg + noise,   acc = R_wb^T (a_w - g) + ba + noise,
//   g = gravity acceleration vector in w (points down, norm 9.81).
//   Between two keyframes i -> j, with the preintegrated dR, dv, dp:
//     R_j = R_i dR,  v_j = v_i + g dt + R_i dv,  p_j = p_i + v_i dt + 0.5 g dt^2 + R_i dp.
//   The camera frame c is related to the body by T_bc (EuRoC: T_BS of cam0): x_b = R_bc x_c + t_bc.
//   Positions of the visual map are in map units, metric position = scale * map position.
#pragma once

#include <deque>
#include <string>
#include <vector>

#include <Eigen/Dense>
#include <opencv2/core.hpp>

namespace cslam {

struct ImuSample {
    double t = 0;  // seconds
    Eigen::Vector3d gyro = Eigen::Vector3d::Zero();  // rad/s
    Eigen::Vector3d acc = Eigen::Vector3d::Zero();   // m/s^2
};

// Continuous-time noise densities (EuRoC imu0: 1.7e-4, 1.9e-5, 2.0e-3, 3.0e-3), already
// inflated by the caller if wanted.
struct ImuNoise {
    // EuRoC values inflated ~3x (gyro, gyro walk, accel) and 1/3 for the accel walk: tuned on
    // EuRoC MH_01_easy; 10x inflation was too loose, the plain datasheet values unstable.
    double gyro = 5.0e-4;        // rad/s/sqrt(Hz)
    double gyro_walk = 6.0e-5;   // rad/s^2/sqrt(Hz)
    double acc = 6.0e-3;         // m/s^2/sqrt(Hz)
    double acc_walk = 1.0e-3;    // m/s^3/sqrt(Hz)
};

struct Preintegration {
    bool valid = false;
    double dt = 0;
    Eigen::Matrix3d dR = Eigen::Matrix3d::Identity();
    Eigen::Vector3d dv = Eigen::Vector3d::Zero(), dp = Eigen::Vector3d::Zero();
    Eigen::Matrix3d J_R_bg = Eigen::Matrix3d::Zero();
    Eigen::Matrix3d J_v_bg = Eigen::Matrix3d::Zero(), J_v_ba = Eigen::Matrix3d::Zero();
    Eigen::Matrix3d J_p_bg = Eigen::Matrix3d::Zero(), J_p_ba = Eigen::Matrix3d::Zero();
    Eigen::Matrix<double, 9, 9> cov = Eigen::Matrix<double, 9, 9>::Zero();  // [dR, dv, dp]
    Eigen::Vector3d bg = Eigen::Vector3d::Zero(), ba = Eigen::Vector3d::Zero();  // linearization
};

// Integrates the samples of `buf` (sorted by time) over [t0, t1] with the biases bg, ba. The
// buffer must cover the interval (valid = false otherwise).
Preintegration preintegrate(const std::deque<ImuSample>& buf, double t0, double t1,
                            const Eigen::Vector3d& bg, const Eigen::Vector3d& ba,
                            const ImuNoise& noise);

// Camera-from-body transform and its pieces: T_cb = T_bc^-1.
struct ImuExtrinsics {
    Eigen::Matrix3d R_cb = Eigen::Matrix3d::Identity();
    Eigen::Vector3d t_cb = Eigen::Vector3d::Zero();
    static ImuExtrinsics fromBodyToCamera(const cv::Matx44d& T_bc);  // T_bc: camera pose in body
};

struct ImuInitInput {
    std::vector<cv::Matx44d> T_cw;  // keyframe poses of the visual map (map units), oldest first
    std::vector<double> t;          // keyframe times (s)
    ImuExtrinsics ext;
    // Minimum excitation: standard deviation (m/s^2) of the world-frame specific force over the
    // intervals (VINS-Mono uses 0.25). 0 = no check.
    double min_excitation = 0.0;
};

struct ImuInitResult {
    bool ok = false;
    double scale = 1;  // metric = scale * map units
    Eigen::Vector3d gravity = Eigen::Vector3d::Zero();  // in the world (first camera) frame
    Eigen::Vector3d gyro_bias = Eigen::Vector3d::Zero();
    std::vector<Eigen::Vector3d> velocity;  // metric, world frame, per keyframe
    double excitation = 0;  // see ImuInitInput::min_excitation
    std::string message;
};

// Gyro bias, then a linear least squares for the velocities, gravity and scale of the visual
// map (Mur-Artal & Tardos / VINS-Mono style). Fails (ok = false, message) with too little
// motion or an implausible result.
ImuInitResult initializeImu(const ImuInitInput& in, const std::deque<ImuSample>& buf,
                            const ImuNoise& noise);

}  // namespace cslam
