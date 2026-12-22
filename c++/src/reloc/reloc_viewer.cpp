#include "cslam/reloc/reloc_viewer.h"

#include <algorithm>
#include <cmath>

#include <opencv2/imgproc.hpp>

namespace cslam::reloc {

namespace {
// BGR colours
const cv::Scalar kCam0(0, 220, 0);
const cv::Scalar kCam1(220, 220, 0);
const cv::Scalar kCandidate(0, 165, 255);
const cv::Scalar kBest(0, 230, 255);
const cv::Scalar kQuery(255, 255, 255);
const cv::Scalar kDirection(0, 0, 255);
const cv::Scalar kTruth(255, 0, 255);
const cv::Scalar kText(230, 230, 230);
const cv::Scalar kInlier(0, 220, 0);
const cv::Scalar kOutlier(0, 0, 200);
}  // namespace

RelocViewer::RelocViewer(const PointCloud& cloud, const std::vector<GalleryImage>& gallery, int size)
    : gallery_(gallery), size_(size) {
    // Area: the gallery cameras plus a margin, square.
    double min_x = 1e18, max_x = -1e18, min_y = 1e18, max_y = -1e18;
    for (const auto& g : gallery) {
        min_x = std::min(min_x, g.T_world_cam(0, 3)); max_x = std::max(max_x, g.T_world_cam(0, 3));
        min_y = std::min(min_y, g.T_world_cam(1, 3)); max_y = std::max(max_y, g.T_world_cam(1, 3));
    }
    const double margin = 15.0;
    const double span = std::max(max_x - min_x, max_y - min_y) + 2 * margin;
    const double cx = (min_x + max_x) / 2, cy = (min_y + max_y) / 2;
    min_x_ = cx - span / 2;
    max_y_ = cy + span / 2;
    scale_ = size_ / span;

    // Cloud density, log scale.
    cv::Mat count = cv::Mat::zeros(size_, size_, CV_32F);
    for (const auto& p : cloud.points) {
        const cv::Point px = toPixel(p[0], p[1]);
        if (px.x >= 0 && px.y >= 0 && px.x < size_ && px.y < size_) count.at<float>(px) += 1.f;
    }
    cv::log(count + 1.f, count);
    double max_v = 0;
    cv::minMaxLoc(count, nullptr, &max_v);
    count.convertTo(background_, CV_8U, max_v > 0 ? 200.0 / max_v : 1.0, 20);
    cv::cvtColor(background_, background_, cv::COLOR_GRAY2BGR);
}

cv::Point RelocViewer::toPixel(double east, double north) const {
    return {cvRound((east - min_x_) * scale_), cvRound((max_y_ - north) * scale_)};
}

cv::Mat RelocViewer::renderMap(const RelocResult& r, const cv::Matx44d* ground_truth,
                               const std::string& status) const {
    const int legend_h = 30;
    cv::Mat canvas(size_ + legend_h, size_, CV_8UC3, cv::Scalar(30, 30, 30));
    background_.copyTo(canvas(cv::Rect(0, 0, size_, size_)));

    auto position = [](const cv::Matx44d& T) { return cv::Point2d(T(0, 3), T(1, 3)); };
    // Viewing direction: camera z axis on the ground plane.
    auto arrow = [&](const cv::Matx44d& T, const cv::Scalar& colour) {
        const cv::Point2d p = position(T);
        const cv::Point2d d(T(0, 2), T(1, 2));
        const double n = std::hypot(d.x, d.y);
        if (n < 1e-6) return;
        const double length = 40.0 / scale_;  // 40 px
        cv::arrowedLine(canvas, toPixel(p.x, p.y), toPixel(p.x + d.x / n * length, p.y + d.y / n * length),
                        colour, 2, cv::LINE_AA, 0, 0.25);
    };

    for (const auto& g : gallery_) {
        const cv::Point2d p = position(g.T_world_cam);
        cv::circle(canvas, toPixel(p.x, p.y), 2, g.camera == 0 ? kCam0 : kCam1, -1, cv::LINE_AA);
    }
    for (const auto& [index, sim] : r.ranking) {
        const cv::Point2d p = position(gallery_.at(index).T_world_cam);
        cv::circle(canvas, toPixel(p.x, p.y), 6, kCandidate, 1, cv::LINE_AA);
    }
    if (r.gallery_index >= 0) {
        const cv::Point2d p = position(gallery_.at(r.gallery_index).T_world_cam);
        cv::circle(canvas, toPixel(p.x, p.y), 9, kBest, 2, cv::LINE_AA);
    }
    if (ground_truth) {
        const cv::Point2d p = position(*ground_truth);
        cv::drawMarker(canvas, toPixel(p.x, p.y), kTruth, cv::MARKER_CROSS, 16, 2);
        arrow(*ground_truth, kTruth);
    }
    if (r.success) {
        const cv::Point2d p = position(r.T_world_cam);
        arrow(r.T_world_cam, kDirection);
        cv::circle(canvas, toPixel(p.x, p.y), 5, kQuery, -1, cv::LINE_AA);
    }

    // Header and legend.
    int y = 22;
    auto text = [&](const std::string& s, const cv::Scalar& colour) {
        cv::putText(canvas, s, {10, y}, cv::FONT_HERSHEY_SIMPLEX, 0.5, colour, 1, cv::LINE_AA);
        y += 20;
    };
    text(cv::format("top view (east, north), %.0f m across", size_ / scale_), kText);
    if (r.gallery_index >= 0) {
        text(cv::format("%s: %s, NetVLAD %.2f, %d matches, %d inliers, %.0f ms",
                        r.success ? "localized" : "NOT localized", gallery_[r.gallery_index].name.c_str(),
                        r.similarity, r.num_matches, r.num_inliers, r.time_ms),
             r.success ? kText : kOutlier);
    }
    if (!status.empty()) text(status, kText);
    const int ly = size_ + legend_h / 2;
    struct Item { const char* label; cv::Scalar colour; };
    int x = 10;
    for (const Item& item : {Item{"cam0", kCam0}, Item{"cam1", kCam1}, Item{"candidates", kCandidate},
                             Item{"chosen", kBest}, Item{"query", kQuery}, Item{"truth", kTruth}}) {
        cv::circle(canvas, {x + 5, ly}, 5, item.colour, -1, cv::LINE_AA);
        cv::putText(canvas, item.label, {x + 15, ly + 5}, cv::FONT_HERSHEY_SIMPLEX, 0.5, kText, 1, cv::LINE_AA);
        x += 25 + 9 * static_cast<int>(std::string(item.label).size());
    }
    return canvas;
}

cv::Mat RelocViewer::renderMatches(const cv::Mat& query, const cv::Mat& gallery_image, const RelocResult& r,
                                   int height) {
    auto toColour = [](const cv::Mat& m) {
        cv::Mat c;
        if (m.channels() == 1) cv::cvtColor(m, c, cv::COLOR_GRAY2BGR);
        else c = m.clone();
        return c;
    };
    const double sq = static_cast<double>(height) / query.rows;
    const double sg = static_cast<double>(height) / gallery_image.rows;
    cv::Mat a, b;
    cv::resize(toColour(query), a, {}, sq, sq, cv::INTER_AREA);
    cv::resize(toColour(gallery_image), b, {}, sg, sg, cv::INTER_AREA);
    cv::Mat canvas(height + 40, a.cols + b.cols, CV_8UC3, cv::Scalar(30, 30, 30));
    a.copyTo(canvas(cv::Rect(0, 40, a.cols, a.rows)));
    b.copyTo(canvas(cv::Rect(a.cols, 40, b.cols, b.rows)));
    for (int pass = 0; pass < 2; ++pass) {  // outliers first, inliers on top
        for (size_t i = 0; i < r.query_points.size(); ++i) {
            const bool inlier = i < r.inliers.size() && r.inliers[i];
            if (inlier != (pass == 1)) continue;
            const cv::Point p(cvRound(r.query_points[i].x * sq), cvRound(r.query_points[i].y * sq) + 40);
            const cv::Point q(cvRound(r.gallery_points[i].x * sg) + a.cols, cvRound(r.gallery_points[i].y * sg) + 40);
            cv::line(canvas, p, q, inlier ? kInlier : kOutlier, 1, cv::LINE_AA);
            cv::circle(canvas, p, 2, inlier ? kInlier : kOutlier, -1);
            cv::circle(canvas, q, 2, inlier ? kInlier : kOutlier, -1);
        }
    }
    cv::putText(canvas, cv::format("query | gallery: %d matches, %d inliers (green)", r.num_matches, r.num_inliers),
                {10, 26}, cv::FONT_HERSHEY_SIMPLEX, 0.6, kText, 1, cv::LINE_AA);
    return canvas;
}

}  // namespace cslam::reloc
