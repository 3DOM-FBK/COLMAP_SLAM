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
    std::vector<double> dist;                      // cam0 OPENCV distortion k1 k2 p1 p2 (empty = PINHOLE);
                                                   // keypoints are raw (distorted) pixels
    cv::Size image_size;                           // scaled image size

    // cam0 features from the odometry, reused by the loop detector.
    std::vector<cv::KeyPoint> keypoints;
    cv::Mat descriptors;  // one row per keypoint (ORB: CV_8U, 32 bytes; SIFT: CV_32F, 128 floats)

    // Stereo only: the points colmap-odometry triangulated from cam0 and cam1 of
    // this keyframe, in its cam0 frame (metres). points3d[i] is seen at
    // keypoints[point_keypoints[i]]. Empty in mono mode.
    std::vector<cv::Point3d> points3d;
    std::vector<int> point_keypoints;

    // Scaled grayscale cam0 image. Not saved to disk (reload it from image_path).
    cv::Mat image;
};

using KeyframePtr = std::shared_ptr<const Keyframe>;

// Published by the vloop-detector: `query` (the newer keyframe) sees the same
// place as `match` (an older one).
struct LoopCandidate {
    KeyframeId query = 0;
    KeyframeId match = 0;
    std::size_t query_frame = 0;  // Keyframe::frame_index of query and match
    std::size_t match_frame = 0;
    double score = 0.0;  // global-descriptor similarity (cosine, higher = more similar)
    // false = tentative: found by image retrieval only. true = geometrically
    // verified: cam0 of `query` was resected on the 3D points of `match` with
    // at least the minimum number of inliers, giving the relative pose
    // T_query_match (p_query = T_query_match * p_match, cam0 frames, metres).
    // This is the loop edge for the pose graph.
    bool verified = false;
    cv::Matx44d T_query_match = cv::Matx44d::eye();
    int num_matches = 0;  // local-feature matches used by the resection
    int num_inliers = 0;
};

// Published by the pose-graph module after each optimization.
struct OptimizedPoses {
    std::vector<KeyframeId> ids;
    std::vector<cv::Matx44d> T_world_cam;  // same order as ids
};

}  // namespace cslam
