// Camera calibration from a set of still images (a small structure-from-motion + bundle adjustment).
//
//  1. Local features of every image (ORB computed here, or float descriptors such as ALIKED given
//     by the caller).
//  2. Exhaustive matching: all image pairs, not only consecutive ones (mutual nearest neighbour +
//     ratio test), verified with an essential matrix. The verified matches are merged into tracks
//     (union-find), so one 3D point can be observed by many images.
//  3. Reconstruction with the current intrinsics: the best pair initializes (essential matrix,
//     triangulation), the other images are registered with PnP (PoseLib, OPENCV camera model
//     including the radial distortion) and new tracks are triangulated.
//  4. Ceres bundle adjustment of poses, points and intrinsics (focal length fx = fy, radial k1
//     and k2; principal point fixed at the image centre, see focal_calibration.h).
//  5. Steps 3-4 are repeated with the new intrinsics (the reconstruction built with wrong
//     intrinsics is not the best start for the adjustment), up to `rounds` times.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

namespace cslam {

struct SfmCalibrationOptions {
    int image_width = 0, image_height = 0;
    double focal0 = 0;           // initial focal length (px)
    double k1_0 = 0, k2_0 = 0;   // initial radial distortion
    int rounds = 3;
    // true: f, k1, k2 are not refined, they stay at the starting values (the adjustment then only
    // measures the reprojection error of the reconstruction with those intrinsics).
    bool fix_intrinsics = false;
    float match_ratio_binary = 0.8f;  // ORB
    float match_ratio_float = 0.85f;  // float descriptors (L2)
    int min_pair_inliers = 30;        // verified matches for a pair to be kept
    double verify_px = 3.0;           // essential matrix inlier threshold
};

struct SfmCalibrationResult {
    bool ok = false;
    double focal = 0, k1 = 0, k2 = 0, cx = 0, cy = 0;
    double rmse_before = 0, rmse_after = 0;  // reprojection RMSE (px), first and last adjustment
    int num_images = 0, num_registered = 0, num_pairs = 0, num_verified_pairs = 0;
    int num_tracks = 0, num_points = 0, num_observations = 0, rounds_done = 0;
    std::string message;
};

class CalibrationSfm {
public:
    explicit CalibrationSfm(const SfmCalibrationOptions& options);
    ~CalibrationSfm();

    // ORB features of an 8-bit grayscale image.
    // sift = true: OpenCV SIFT instead (float descriptors).
    void addImageOrb(const cv::Mat& gray, int num_features, bool sift = false);
    // Features computed outside: pixel coordinates and float descriptors (CV_32F, N x D).
    void addImageFeatures(const std::vector<cv::Point2f>& points, const cv::Mat& descriptors);

    // Runs the whole calibration, blocks. Needs at least 4 images.
    SfmCalibrationResult run();

    // What run() is doing (thread safe, for a progress display).
    std::string progress() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace cslam
