// Data exchanged between the COLMAP-SLAM modules.
//
//   odometry ──Keyframe──┬──> vloop-detector ──LoopCandidate──> pose-graph
//                        └───────────────────────────────────> pose-graph
//   pose-graph ──OptimizedPoses──> (output, and back to odometry later)
//
// Poses are 4x4 transforms T_a_b with p_a = T_a_b * p_b. A keyframe pose
// T_world_cam is the pose of cam0 in the world frame (the cam0 frame of the
// first image), in metres for stereo and in arbitrary units for mono.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

namespace cslam {

using KeyframeId = std::uint32_t;

// Published by the odometry module. Read-only once published (shared between
// threads), so the modules pass KeyframePtr around.
struct Keyframe {
    KeyframeId id = 0;            // 0, 1, 2, ... in publication order
    std::size_t frame_index = 0;  // index of the image in the sequence
    std::string name;             // image file name, e.g. "0012.jpg"
    std::string image_path;       // cam0 image on disk
    double image_scale = 1.0;     // images, keypoints and K are scaled by this

    cv::Matx44d T_world_cam = cv::Matx44d::eye();  // odometry pose of cam0
    cv::Matx33d K = cv::Matx33d::eye();            // cam0 intrinsics (scaled)
    cv::Size image_size;                           // scaled image size

    // cam0 features from the odometry, reused by the loop detector.
    std::vector<cv::KeyPoint> keypoints;
    cv::Mat descriptors;  // one row per keypoint (ORB: CV_8U, 32 bytes)

    // Scaled grayscale cam0 image. Not saved to disk (reload it from image_path).
    cv::Mat image;
};

using KeyframePtr = std::shared_ptr<const Keyframe>;

// Published by the vloop-detector: `query` (the newer keyframe) sees the same
// place as `match` (an older one).
struct LoopCandidate {
    KeyframeId query = 0;
    KeyframeId match = 0;
    double score = 0.0;  // global-descriptor similarity (cosine, higher = more similar)
    // false = tentative: found by image retrieval only. Set by a geometric
    // verification, together with the relative pose and its inliers.
    bool verified = false;
    cv::Matx44d T_query_match = cv::Matx44d::eye();
    int num_inliers = 0;
};

// Published by the pose-graph module after each optimization.
struct OptimizedPoses {
    std::vector<KeyframeId> ids;
    std::vector<cv::Matx44d> T_world_cam;  // same order as ids
};

}  // namespace cslam
