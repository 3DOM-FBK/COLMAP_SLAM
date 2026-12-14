// Monocular visual odometry with ORB features, for Android.
//
// Port of the monocular path of the desktop odometry module (c++/src/odometry):
//   1. ORB features per frame (OpenCV), keypoints kept raw (distorted) and
//      mapped to normalized coordinates with the OPENCV camera model.
//   2. Initialization: essential matrix between a reference frame and a later
//      frame with enough parallax, pose recovery, triangulation. The baseline
//      is 1, so the scale is arbitrary (and drifts, as in any mono VO).
//   3. Tracking: temporal matching (ratio test + mutual check), PnP RANSAC with
//      PoseLib on the 3D points of the previous frame, then two-view
//      triangulation of the new matches for the next frame.
//   4. Constant-velocity check: a pose that is far from the prediction is
//      replaced by the prediction (and flagged as not updated).
//   5. Keyframe gate (every frame, ORB only): the frame is matched to the last
//      keyframe, the matches are verified with an essential matrix (RANSAC), and
//      the median length of the keypoint displacement vectors of the verified
//      matches decides: >= kf_min_median_px (10 px) makes the frame a keyframe.
//      Only keyframes go through steps 2-4, the other frames keep the last pose.
//   6. Focal length self-calibration: the first calib_num_keyframes tracked
//      keyframes, with their 3D tie points and 2D observations, go through a
//      bundle adjustment (Ceres, see focal_calibration.h) that refines the poses,
//      the points and one focal length (principal point fixed at the image
//      centre, no distortion). The estimated focal length is then used to restart
//      the odometry: the trajectory is reset and the initialization starts again.
//
// Poses are T_world_cam (camera-to-world), the world frame being the camera
// frame of the first reference image.
#pragma once

#include <array>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <opencv2/core.hpp>

#include "imu.h"
#include "pose_filter.h"

namespace cslam {

struct Calibration {
    double fx = 0, fy = 0, cx = 0, cy = 0;
    std::array<double, 4> dist{};  // OPENCV model: k1 k2 p1 p2 (all 0 = pinhole)
    int width = 0, height = 0;     // of the images the intrinsics refer to
};

// Which solver estimates the pose of a tracked keyframe:
//  - MinSolver: minimal solver only, PnP RANSAC (PoseLib) against the 3D points of the
//    previous keyframe, which are triangulated from the last two keyframes.
//  - WindowBa: the same PnP gives the initial pose, then a bundle adjustment over the
//    last window_size keyframes (poses and 3D points, intrinsics fixed, see window_ba.h)
//    refines it. 3D points are tracked over several keyframes (a local map).
enum class Solver { MinSolver = 0, WindowBa = 1 };

// Features computed outside the library (ALIKED, run by the app): keypoints in pixels of the
// processed image (the image times OdometryOptions::scale) and one float descriptor per
// keypoint (CV_32F, N x D, L2 normalized). Matching then uses the L2 distance.
struct ExternalFeatures {
    std::vector<cv::Point2f> points;
    cv::Mat descriptors;
};

struct OdometryOptions {
    Solver solver = Solver::MinSolver;
    int window_size = 10;  // WindowBa: keyframes in the window (at least 3)
    double scale = 1.0;  // images are resized by this, intrinsics follow
    // ORB
    int num_features = 1000;
    float orb_scale_factor = 1.2f;
    int orb_levels = 8;
    int fast_threshold = 7;  // low: synthetic / low-texture scenes give few corners
    float match_ratio = 0.9f;
    bool use_sift = false;  // OpenCV SIFT instead of ORB (float descriptors, L2)
  float match_ratio_sift = 0.8f;  // ratio test on SIFT descriptors
  float match_ratio_float = 0.9f;  // ratio test on float (ALIKED) descriptors, L2
    // initialization
    int init_min_matches = 30;
    int init_min_points = 20;
    int init_max_gap = 30;  // frames before the reference image is replaced
    double init_ransac_px = 1.0;
    double init_min_tri_angle_deg = 0.1;  // as init_min_tri_angle in config/config_*.yaml
    // |t_z| of the unit translation above which initialization is refused. 1 = never:
    // a car driving straight has |t_z| ~ 1 on every frame, the triangulation angle
    // check is what rejects a bad baseline.
    double init_max_forward_motion = 1.0;
    // tracking
    double pnp_max_error_px = 2.0;
    int pnp_min_inliers = 8;  // as abs_pose_min_num_inliers in config/config_*.yaml
    int max_lost_frames = 5;  // then the map is re-initialized
    double tri_max_error_px = 2.0;
    int track_max_obs = 30;  // keyframes a feature without 3D point is followed (0: off)
    double tri_min_angle_deg = 1.5;  // as filter_min_tri_angle in config/config_*.yaml
    // constant-velocity check
    bool motion_check = true;
    double cv_max_rotation_deg = 10.0;
    double cv_max_translation = 0.7;  // fraction of the predicted step length
    // Visual-inertial window adjustment (Solver::WindowBa only): needs IMU samples (addImu)
    // and image timestamps. T_bc: pose of the camera in the IMU (body) frame, i.e. EuRoC's T_BS.
    // Until the IMU is initialized (scale, gravity, biases from a full window) the visual-only
    // adjustment runs.
    bool use_imu = false;
    // At the IMU initialization the whole map is scaled to metres and the scale is kept fixed
    // (a metric map keeps the IMU consistent), instead of a free scale per window.
    bool imu_metric = true;
    // Camera-IMU extrinsics unknown: imu_T_bc is ignored, the rotation between the two is
    // estimated from the visual and gyro rotations (hand-eye, as VINS-Mono) before the IMU
    // initialization; the translation (lever arm) is taken as zero.
    bool imu_extrinsics_unknown = false;
    int ext_min_pairs = 25;     // keyframe pairs needed
    double ext_min_sv = 0.25;   // second smallest singular value: rotation excitation
    double imu_min_excitation = 0.25;  // m/s^2, see ImuInitInput
    double imu_prior_sigma_bg = 2e-3;  // rad/s, prior of the oldest keyframe's biases
    double imu_prior_sigma_ba = 2e-2;  // m/s^2
    // With the IMU: a keyframe at least every kf_max_dt seconds (0: only the parallax gate).
    double kf_max_dt = 0.5;
    ImuNoise imu_noise;
    cv::Matx44d imu_T_bc = cv::Matx44d::eye();
    // Constant-velocity Kalman filter of the output pose (see pose_filter.h). The filtered
    // pose is reported, the map is built from the unfiltered poses.
    bool kalman = false;
    PoseFilterOptions kalman_filter;
    // focal length self-calibration by bundle adjustment
    bool self_calibrate = true;
    bool calib_distortion = true;  // also refine the radial distortion k1, k2
    int calib_num_keyframes = 10;  // keyframes used (the initialization pair counts as 2)
    // keyframe gate
    double kf_min_median_px = 10.0;  // median verified keypoint displacement (processed image px)
    int kf_min_matches = 8;          // fewer matches with the last keyframe: overlap lost -> keyframe
};

struct FrameResult {
    cv::Matx44d T_world_cam = cv::Matx44d::eye();
    bool pose_updated = false;  // false: pose only kept or predicted
    bool initialized = false;
    bool is_keyframe = false;
    int num_keypoints = 0;
    int num_matches = 0;
    int num_points = 0;   // 2D-3D correspondences given to PnP
    int num_inliers = 0;  // PnP inliers (or initialization inliers)
    double time_ms = 0;
    std::string status;

    // Keyframe gate. The verified keypoints (essential matrix inliers) of the last
    // keyframe and of this frame, in pixels of the processed (resized) image of
    // image_width x image_height: vectors[i] = {position in the keyframe, position here}.
    double median_disp_px = 0;
    int num_verified = 0;
    int image_width = 0, image_height = 0;
    std::vector<std::pair<cv::Point2f, cv::Point2f>> vectors;

    // Focal length in use (processed-image pixels). When calibration_updated is
    // true the bundle adjustment of this frame replaced it, the odometry was
    // restarted (T_world_cam is the identity again) and the ba_* fields describe it.
    double focal_px = 0;
    // Number of the current map: it increases at every (re)initialization, and each map has
    // its own arbitrary scale. 0 until the first initialization.
    int map_id = 0;
    bool calibration_updated = false;
    // IMU: true once initialized; imu_scale: metric = imu_scale * map units (0 until then).
    bool imu_ready = false;
    double imu_scale = 0;
    double ba_rmse_before = 0, ba_rmse_after = 0;  // reprojection RMSE (px)
    int ba_num_points = 0;
};

// Result of MonoOdometry::calibrate(): focal length (fx = fy), radial distortion, principal
// point (image centre, not refined) of the images that were processed.
struct CalibrationEstimate {
    bool ok = false;
    double focal = 0, k1 = 0, k2 = 0, cx = 0, cy = 0;
    double rmse_before = 0, rmse_after = 0;  // reprojection RMSE (px)
    int num_keyframes = 0, num_points = 0, num_observations = 0, iterations = 0;
    std::string message;
};

class MonoOdometry {
public:
    MonoOdometry(const Calibration& calibration, const OdometryOptions& options);
    ~MonoOdometry();

    // `gray` is an 8-bit single channel image of the calibrated size
    // (calibration.width x height; any size if those are 0, intrinsics are then
    // used as given). Not thread safe.
    // timestamp: time of the image in seconds, same clock as the IMU samples (-1: unknown,
    // the IMU is not used for this frame).
    // features: if given, they replace the ORB extraction (gray is then only used for display).
    FrameResult process(const cv::Mat& gray, double timestamp = -1.0,
                        const ExternalFeatures* features = nullptr);
    // IMU sample (gyro rad/s, accelerometer m/s^2 incl. gravity), in increasing time order.
    void addImu(const ImuSample& sample);
    // Camera pose in the IMU (body) frame, T_bc: the given one, or the one estimated at the start
    // (rotation only, lever arm 0). False while it is still being estimated / without IMU.
    bool imuExtrinsics(cv::Matx44d& T_bc) const;
    void reset();

    // Camera calibration from the keyframes recorded since the last (re)initialization: bundle
    // adjustment of the poses, the tie points and the intrinsics (f, k1, k2). The recording needs
    // OdometryOptions::self_calibrate with a large calib_num_keyframes, so that the automatic
    // self-calibration never triggers. With apply, a successful estimate becomes the intrinsics
    // of the odometry and the tracking restarts with them (the next round: one adjustment over a
    // long run started with wrong intrinsics can settle on wrong ones, so the calibration is done
    // in rounds); without it nothing in the odometry changes.
    CalibrationEstimate calibrate(bool apply = false);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace cslam
