// NetVLAD global image descriptor (VGG16 + NetVLAD + PCA whitening, Pitts30k
// weights), run with ONNX Runtime. Export the model with
// models/export_netvlad.py (see README.md).
#pragma once

#include <memory>
#include <string>

#include <opencv2/core.hpp>

namespace cslam {

class NetVLAD {
public:
    // device: "cuda" (GPU, falls back to CPU with a warning if CUDA is not
    // available) or "cpu". num_threads: CPU threads (0 = all cores).
    NetVLAD(const std::string& model_path, const std::string& device = "cuda", int num_threads = 0);
    ~NetVLAD();
    NetVLAD(const NetVLAD&) = delete;
    NetVLAD& operator=(const NetVLAD&) = delete;

    // Descriptor of an 8-bit image (grayscale or BGR), resized to `size`
    // (empty = as it is). Returns a 1 x 4096 CV_32F row, L2-normalized, so the
    // dot product of two descriptors is their cosine similarity.
    cv::Mat compute(const cv::Mat& image, cv::Size size = {}) const;

    // Device actually used: "cuda" or "cpu".
    const std::string& device() const;

    static constexpr int kDim = 4096;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace cslam
