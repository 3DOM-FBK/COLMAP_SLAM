#include "cslam/vloop/vloop_detector.h"

#include <stdexcept>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

#include "cslam/vloop/netvlad.h"

namespace cslam {

struct VLoopDetector::Impl {
    explicit Impl(const VLoopOptions& o)
        : options(o), netvlad(o.model_path, o.device, o.num_threads) {}

    VLoopOptions options;
    NetVLAD netvlad;
    cv::Mat database;  // one descriptor per row; row i = keyframe i
};

VLoopDetector::VLoopDetector(const VLoopOptions& options)
    : impl_(std::make_unique<Impl>(options)) {}

VLoopDetector::~VLoopDetector() = default;

std::size_t VLoopDetector::size() const { return static_cast<std::size_t>(impl_->database.rows); }

const std::string& VLoopDetector::device() const { return impl_->netvlad.device(); }

namespace {
cv::Size scaled(cv::Size s, double scale) {
    return {std::max(1, cvRound(s.width * scale)), std::max(1, cvRound(s.height * scale))};
}
}  // namespace

void VLoopDetector::warmUp(cv::Size keyframe_size) {
    const cv::Mat blank(keyframe_size, CV_8UC1, cv::Scalar(128));
    for (int i = 0; i < 2; ++i) {
        impl_->netvlad.compute(blank, scaled(keyframe_size, impl_->options.image_scale));
    }
}

VLoopResult VLoopDetector::process(const Keyframe& kf) {
    Impl& m = *impl_;
    if (kf.id != static_cast<KeyframeId>(m.database.rows)) {
        throw std::runtime_error("vloop-detector: keyframe " + std::to_string(kf.id) +
                                 " out of order (expected " + std::to_string(m.database.rows) + ")");
    }
    cv::TickMeter timer;
    timer.start();

    cv::Mat image = kf.image;
    if (m.options.color_from_disk || image.empty()) {
        image = cv::imread(kf.image_path, cv::IMREAD_COLOR);
        if (image.empty()) throw std::runtime_error("vloop-detector: cannot read " + kf.image_path);
    }
    // Same input size whatever the source: the keyframe size times image_scale.
    const cv::Size keyframe_size = kf.image_size.area() > 0 ? kf.image_size
                                   : !kf.image.empty()      ? kf.image.size()
                                                            : image.size();
    const cv::Mat descriptor = m.netvlad.compute(image, scaled(keyframe_size, m.options.image_scale));

    VLoopResult r;
    r.id = kf.id;
    // Search keyframes 0 .. id - exclude_recent - 1.
    const int searchable = static_cast<int>(kf.id) - std::max(m.options.exclude_recent, 0);
    if (searchable > 0) {
        const cv::Mat similarities = m.database.rowRange(0, searchable) * descriptor.t();  // N x 1
        double max_value;
        cv::Point max_loc;
        cv::minMaxLoc(similarities, nullptr, &max_value, nullptr, &max_loc);
        r.best_match = static_cast<KeyframeId>(max_loc.y);
        r.best_similarity = max_value;
        if (max_value >= m.options.min_similarity) {
            LoopCandidate loop;
            loop.query = kf.id;
            loop.match = *r.best_match;
            loop.score = max_value;
            r.loop = loop;
        }
    }
    m.database.push_back(descriptor);

    timer.stop();
    r.time_ms = timer.getTimeMilli();
    return r;
}

}  // namespace cslam
