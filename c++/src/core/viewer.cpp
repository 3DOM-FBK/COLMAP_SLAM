#include "cslam/viewer.h"

#include <algorithm>

#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>

namespace cslam {

namespace {
// BGR colours
const cv::Scalar kBackground(30, 30, 30);
const cv::Scalar kPath(0, 110, 0);
const cv::Scalar kFrame(0, 220, 0);
const cv::Scalar kKeyframe(0, 165, 255);
const cv::Scalar kLoop(0, 0, 255);
const cv::Scalar kVerifiedLoop(0, 230, 255);
const cv::Scalar kOptimized(255, 150, 40);
const cv::Scalar kGnss(255, 0, 255);
const cv::Scalar kConstantVelocity(255, 255, 0);  // cyan
const cv::Scalar kCurrent(255, 255, 255);
const cv::Scalar kText(230, 230, 230);
}  // namespace

Viewer::Viewer(std::string window, int size) : window_(std::move(window)), size_(size) {}

void Viewer::addFrame(const FrameResult& r) {
    std::lock_guard<std::mutex> lock(mutex_);
    frame_ms_ = (frame_ms_ == 0.0) ? r.time_ms : 0.9 * frame_ms_ + 0.1 * r.time_ms;
    // First frame (origin), every frame whose pose was estimated, and (mono)
    // every pose predicted by the constant-velocity model.
    if (!r.pose_updated && !r.constant_velocity && !frames_.empty()) return;
    const cv::Point2d xz(r.T_world_cam(0, 3), r.T_world_cam(2, 3));
    frames_.push_back(xz);
    constant_velocity_.push_back(r.constant_velocity);
    num_constant_velocity_ += r.constant_velocity;
    if (r.is_keyframe) keyframes_[r.keyframe_id] = xz;
}

void Viewer::addLoop(const LoopCandidate& loop) {
    std::lock_guard<std::mutex> lock(mutex_);
    loops_.push_back(loop);
}

void Viewer::setOptimized(const std::vector<cv::Matx44d>& T_world_cam) {
    std::vector<cv::Point2d> xz;
    xz.reserve(T_world_cam.size());
    for (const auto& T : T_world_cam) xz.emplace_back(T(0, 3), T(2, 3));
    std::lock_guard<std::mutex> lock(mutex_);
    optimized_ = std::move(xz);
}

void Viewer::setGnss(const std::vector<cv::Vec3d>& world_positions) {
    std::vector<cv::Point2d> xz;
    xz.reserve(world_positions.size());
    for (const auto& p : world_positions) xz.emplace_back(p[0], p[2]);
    std::lock_guard<std::mutex> lock(mutex_);
    gnss_ = std::move(xz);
}

void Viewer::setStatus(const std::string& key, const std::string& text) {
    std::lock_guard<std::mutex> lock(mutex_);
    status_[key] = text;
}

cv::Mat Viewer::render() const {
    std::lock_guard<std::mutex> lock(mutex_);
    const int legend_h = 30;
    cv::Mat canvas(size_ + legend_h, size_, CV_8UC3, kBackground);

    double min_x = 0, max_x = 0, min_z = 0, max_z = 0;
    for (const auto* points : {&frames_, &optimized_}) {
        for (const auto& p : *points) {
            min_x = std::min(min_x, p.x); max_x = std::max(max_x, p.x);
            min_z = std::min(min_z, p.y); max_z = std::max(max_z, p.y);
        }
    }
    const double span = std::max({max_x - min_x, max_z - min_z, 1.0});
    const double scale = 0.85 * size_ / span;
    const cv::Point2d center((min_x + max_x) / 2, (min_z + max_z) / 2);
    auto px = [&](const cv::Point2d& p) {
        return cv::Point(cvRound(size_ / 2 + (p.x - center.x) * scale),
                         cvRound(size_ / 2 - (p.y - center.y) * scale));
    };

    // Segments into a constant-velocity pose, and the pose itself, in cyan.
    for (size_t i = 1; i < frames_.size(); ++i) {
        const bool cv_pose = constant_velocity_[i];
        cv::line(canvas, px(frames_[i - 1]), px(frames_[i]), cv_pose ? kConstantVelocity : kPath,
                 cv_pose ? 2 : 1, cv::LINE_AA);
    }
    for (size_t i = 0; i < frames_.size(); ++i) {
        if (!constant_velocity_[i]) cv::circle(canvas, px(frames_[i]), 1, kFrame, -1, cv::LINE_AA);
    }
    for (const auto& [id, p] : keyframes_) cv::circle(canvas, px(p), 4, kKeyframe, 1, cv::LINE_AA);
    for (size_t i = 0; i < frames_.size(); ++i) {  // on top of the keyframes
        if (constant_velocity_[i]) cv::circle(canvas, px(frames_[i]), 3, kConstantVelocity, -1, cv::LINE_AA);
    }
    // Tentative loops first, so verified ones are drawn on top.
    size_t num_verified = 0;
    for (const bool verified : {false, true}) {
        for (const auto& loop : loops_) {
            if (loop.verified != verified) continue;
            num_verified += verified;
            const auto a = keyframes_.find(loop.query), b = keyframes_.find(loop.match);
            if (a == keyframes_.end() || b == keyframes_.end()) continue;
            cv::line(canvas, px(a->second), px(b->second), verified ? kVerifiedLoop : kLoop,
                     verified ? 2 : 1, cv::LINE_AA);
        }
    }
    for (const auto& p : gnss_) cv::drawMarker(canvas, px(p), kGnss, cv::MARKER_CROSS, 5, 1);
    for (size_t i = 1; i < optimized_.size(); ++i) {
        cv::line(canvas, px(optimized_[i - 1]), px(optimized_[i]), kOptimized, 2, cv::LINE_AA);
    }
    if (!frames_.empty()) cv::circle(canvas, px(frames_.back()), 5, kCurrent, -1, cv::LINE_AA);

    // Header: scale, counts, timing, status lines.
    int y = 22;
    auto text = [&](const std::string& s, const cv::Scalar& colour) {
        cv::putText(canvas, s, {10, y}, cv::FONT_HERSHEY_SIMPLEX, 0.5, colour, 1, cv::LINE_AA);
        y += 20;
    };
    text(cv::format("top view (x, z)  span %.1f", span), kText);
    text(cv::format("frames %zu  keyframes %zu  loops %zu (verified %zu)  odometry %.1f ms/frame",
                    frames_.size(), keyframes_.size(), loops_.size(), num_verified, frame_ms_),
         kText);
    for (const auto& [key, s] : status_) text(key + ": " + s, kText);
    if (!gnss_.empty()) text(cv::format("magenta crosses: %zu GNSS positions", gnss_.size()), kGnss);
    if (num_constant_velocity_ > 0) {
        text(cv::format("cyan: %zu poses from the constant-velocity model (odometry rejected)",
                        num_constant_velocity_),
             kConstantVelocity);
    }

    // Legend
    const int ly = size_ + legend_h / 2;
    cv::line(canvas, {0, size_}, {size_, size_}, {70, 70, 70}, 1);
    cv::circle(canvas, {20, ly}, 2, kFrame, -1, cv::LINE_AA);
    cv::putText(canvas, "frame", {30, ly + 5}, cv::FONT_HERSHEY_SIMPLEX, 0.5, kText, 1, cv::LINE_AA);
    cv::circle(canvas, {110, ly}, 4, kKeyframe, 1, cv::LINE_AA);
    cv::putText(canvas, "keyframe", {122, ly + 5}, cv::FONT_HERSHEY_SIMPLEX, 0.5, kText, 1, cv::LINE_AA);
    cv::line(canvas, {220, ly}, {245, ly}, kLoop, 1, cv::LINE_AA);
    cv::putText(canvas, "tentative loop", {252, ly + 5}, cv::FONT_HERSHEY_SIMPLEX, 0.5, kText, 1,
                cv::LINE_AA);
    cv::line(canvas, {390, ly}, {415, ly}, kVerifiedLoop, 2, cv::LINE_AA);
    cv::putText(canvas, "verified loop", {422, ly + 5}, cv::FONT_HERSHEY_SIMPLEX, 0.5, kText, 1,
                cv::LINE_AA);
    cv::line(canvas, {545, ly}, {570, ly}, kOptimized, 2, cv::LINE_AA);
    cv::putText(canvas, "optimized", {577, ly + 5}, cv::FONT_HERSHEY_SIMPLEX, 0.5, kText, 1,
                cv::LINE_AA);
    return canvas;
}

void Viewer::show() { cv::imshow(window_, render()); }

}  // namespace cslam
