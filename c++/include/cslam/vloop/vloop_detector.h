// Module 2: vloop-detector. For each keyframe it keeps in memory:
//   - a NetVLAD global descriptor (image retrieval),
//   - the cam0 keypoints and ORB descriptors (local features),
//   - the 3D points colmap-odometry triangulated for it (stereo, cam0 frame).
// The keyframe itself is released by the caller after process().
//
// For each new keyframe it looks for the most similar older keyframe, skipping
// the most recent ones. Above the similarity threshold it is a tentative loop.
// The tentative loop is then verified: the local features of the new keyframe
// are matched to the 3D points of the old one, and cam0 of the new keyframe is
// resected on them (PoseLib P3P LO-RANSAC + refinement). With enough inliers
// the loop is verified and keeps the relative pose, for the pose graph.
//
// Like the odometry module, it knows nothing about threads: call process() from
// whatever thread consumes the keyframes.
#pragma once

#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "cslam/types.h"

namespace cslam {

struct VLoopOptions {
    // Global descriptor (NetVLAD)
    std::string model_path = "models/netvlad_pitts30k.onnx";
    std::string device = "cuda";   // cuda (falls back to cpu if not available) | cpu
    // NetVLAD input = keyframe image (already at the odometry scale) resized by
    // this factor, e.g. 960 x 540 keyframes -> 480 x 270 with 0.5.
    double image_scale = 0.5;
    int num_threads = 4;           // CPU threads, when running on the CPU (0 = all cores)
    // Use the colour image from Keyframe::image_path instead of the grayscale
    // Keyframe::image in memory (NetVLAD was trained on colour images).
    bool color_from_disk = false;

    // Retrieval
    // Cosine similarity for a tentative loop. 0.45 is calibrated on the CARLA
    // sequence (frames 100-1500): true loops 0.33-0.59, wrong matches <= 0.435.
    double min_similarity = 0.45;
    int exclude_recent = 30;       // never match the last N keyframes

    // Geometric verification of tentative loops
    bool verify = true;
    int min_inliers = 20;          // resection inliers for a verified loop
    double max_reproj_error = 2.0; // RANSAC threshold, pixels (keyframe image)
    double ratio_test = 0.8;       // Lowe's ratio for the local-feature matching
};

struct VLoopResult {
    KeyframeId id = 0;
    std::optional<KeyframeId> best_match;  // most similar keyframe searched (if any)
    double best_similarity = 0.0;
    // Set when best_similarity >= min_similarity. loop->verified tells if the
    // geometric verification succeeded (then T_query_match is set).
    std::optional<LoopCandidate> loop;
    double time_ms = 0.0;                  // descriptor + search + verification
    double verify_ms = 0.0;                // verification only
};

class VLoopDetector {
public:
    explicit VLoopDetector(const VLoopOptions& options);
    ~VLoopDetector();
    VLoopDetector(const VLoopDetector&) = delete;
    VLoopDetector& operator=(const VLoopDetector&) = delete;

    // Keyframes must arrive in id order (0, 1, 2, ...).
    VLoopResult process(const Keyframe& kf);

    std::size_t size() const;  // keyframes in the database

    // Every verified loop so far, with its relative pose (input of the pose graph).
    const std::vector<LoopCandidate>& verifiedLoops() const;

    // Memory used by the database (global + local features + 3D points), bytes.
    std::size_t memoryBytes() const;

    // Runs NetVLAD on a blank keyframe-sized image, so the first real keyframe
    // is not slowed down by initialisation (GPU, memory allocation). Optional.
    void warmUp(cv::Size keyframe_size);

    const std::string& device() const;  // "cuda" or "cpu"

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace cslam
