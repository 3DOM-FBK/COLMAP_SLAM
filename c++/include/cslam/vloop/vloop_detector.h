// Module 2: vloop-detector. Receives keyframes, computes a NetVLAD global
// descriptor for each one and keeps only the descriptor in memory (the
// keyframe itself is released by the caller after process()). For each new
// keyframe it looks for the most similar older keyframe, skipping the most
// recent ones, and reports a tentative loop when the similarity is high enough.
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
    std::string model_path = "models/netvlad_pitts30k.onnx";
    std::string device = "cuda";   // cuda (falls back to cpu if not available) | cpu
    // NetVLAD input = keyframe image (already at the odometry scale) resized by
    // this factor, e.g. 960 x 540 keyframes -> 480 x 270 with 0.5.
    double image_scale = 0.5;
    int num_threads = 4;           // CPU threads, when running on the CPU (0 = all cores)
    // Cosine similarity for a tentative loop. 0.45 is calibrated on the CARLA
    // sequence (frames 100-1500): true loops 0.33-0.59, wrong matches <= 0.435.
    double min_similarity = 0.45;
    int exclude_recent = 30;       // never match the last N keyframes
    // Use the colour image from Keyframe::image_path instead of the grayscale
    // Keyframe::image in memory (NetVLAD was trained on colour images).
    bool color_from_disk = false;
};

struct VLoopResult {
    KeyframeId id = 0;
    std::optional<KeyframeId> best_match;  // most similar keyframe searched (if any)
    double best_similarity = 0.0;
    std::optional<LoopCandidate> loop;     // set when best_similarity >= min_similarity
    double time_ms = 0.0;                  // descriptor + search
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

    // Runs NetVLAD on a blank keyframe-sized image, so the first real keyframe
    // is not slowed down by initialisation (GPU, memory allocation). Optional.
    void warmUp(cv::Size keyframe_size);

    const std::string& device() const;  // "cuda" or "cpu"

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace cslam
