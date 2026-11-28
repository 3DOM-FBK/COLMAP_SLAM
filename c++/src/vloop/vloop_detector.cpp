#include "cslam/vloop/vloop_detector.h"

#include <stdexcept>

#include <PoseLib/poselib.h>
#include <opencv2/core.hpp>
#include <opencv2/features2d.hpp>
#include <opencv2/imgcodecs.hpp>

#include "cslam/vloop/netvlad.h"

namespace cslam {

namespace {

cv::Size scaled(cv::Size s, double scale) {
    return {std::max(1, cvRound(s.width * scale)), std::max(1, cvRound(s.height * scale))};
}

// What is kept in memory for each keyframe (the image is not).
struct KeyframeEntry {
    std::vector<cv::Point2f> keypoints;  // cam0, keyframe image pixels
    cv::Mat descriptors;                 // one row per keypoint
    std::vector<cv::Point3d> points3d;   // cam0 frame of this keyframe
    cv::Mat point_descriptors;           // descriptor of each 3D point's keypoint
    cv::Matx33d K;
    std::vector<double> dist;  // OPENCV k1 k2 p1 p2, empty = PINHOLE
    cv::Size image_size;
    std::size_t frame_index = 0;

    std::size_t bytes() const {
        return keypoints.size() * sizeof(cv::Point2f) + descriptors.total() * descriptors.elemSize() +
               points3d.size() * sizeof(cv::Point3d) +
               point_descriptors.total() * point_descriptors.elemSize();
    }
};

KeyframeEntry makeEntry(const Keyframe& kf) {
    KeyframeEntry e;
    e.keypoints.reserve(kf.keypoints.size());
    for (const auto& k : kf.keypoints) e.keypoints.push_back(k.pt);
    e.descriptors = kf.descriptors.clone();  // own copy: the keyframe is released
    e.K = kf.K;
    e.dist = kf.dist;
    e.image_size = kf.image_size;
    e.frame_index = kf.frame_index;
    for (size_t i = 0; i < kf.points3d.size() && i < kf.point_keypoints.size(); ++i) {
        const int k = kf.point_keypoints[i];
        if (k < 0 || k >= kf.descriptors.rows) continue;
        e.points3d.push_back(kf.points3d[i]);
        e.point_descriptors.push_back(kf.descriptors.row(k));
    }
    return e;
}

// Matches the 3D points of `match` (query side of the matcher) to the keypoints
// of `query`, then resects cam0 of `query` on them.
void verifyLoop(const KeyframeEntry& query, const KeyframeEntry& match, const VLoopOptions& o,
                LoopCandidate& loop) {
    if (match.points3d.empty() || query.keypoints.empty() || query.descriptors.empty()) return;

    const int norm = match.point_descriptors.depth() == CV_8U ? cv::NORM_HAMMING : cv::NORM_L2;
    cv::BFMatcher matcher(norm);
    std::vector<std::vector<cv::DMatch>> knn;
    matcher.knnMatch(match.point_descriptors, query.descriptors, knn, 2);

    std::vector<Eigen::Vector3d> points3D;
    std::vector<Eigen::Vector2d> points2D;
    for (const auto& m : knn) {
        if (m.size() == 2 && m[0].distance < o.ratio_test * m[1].distance) {
            const cv::Point3d& X = match.points3d[m[0].queryIdx];
            const cv::Point2f& x = query.keypoints[m[0].trainIdx];
            points3D.emplace_back(X.x, X.y, X.z);
            points2D.emplace_back(x.x, x.y);
        }
    }
    loop.num_matches = static_cast<int>(points3D.size());
    if (loop.num_matches < o.min_inliers) return;

    // Keypoints are raw pixels: same camera model as colmap-odometry (OPENCV
    // with distortion, or PINHOLE).
    const cv::Matx33d& K = query.K;
    std::vector<double> params{K(0, 0), K(1, 1), K(0, 2), K(1, 2)};
    params.insert(params.end(), query.dist.begin(), query.dist.end());
    const poselib::Camera camera(query.dist.empty() ? "PINHOLE" : "OPENCV", params,
                                 query.image_size.width, query.image_size.height);
    poselib::RansacOptions ransac;
    ransac.max_reproj_error = o.max_reproj_error;
    ransac.max_iterations = 1000;
    ransac.success_prob = 0.999;
    poselib::BundleOptions refinement;
    refinement.loss_scale = 0.5 * o.max_reproj_error;

    poselib::CameraPose pose;
    std::vector<char> inliers;
    const poselib::RansacStats stats =
        poselib::estimate_absolute_pose(points2D, points3D, camera, ransac, refinement, &pose, &inliers);
    loop.num_inliers = static_cast<int>(stats.num_inliers);
    if (loop.num_inliers < o.min_inliers) return;

    // PoseLib: x_query = R * X_match + t
    const Eigen::Matrix3d R = pose.R();
    cv::Matx44d T = cv::Matx44d::eye();
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) T(r, c) = R(r, c);
        T(r, 3) = pose.t(r);
    }
    loop.T_query_match = T;
    loop.verified = true;
}

}  // namespace

struct VLoopDetector::Impl {
    explicit Impl(const VLoopOptions& o)
        : options(o), netvlad(o.model_path, o.device, o.num_threads) {}

    VLoopOptions options;
    NetVLAD netvlad;
    cv::Mat database;                     // global descriptors, row i = keyframe i
    std::vector<KeyframeEntry> entries;   // local features, entry i = keyframe i
    std::vector<LoopCandidate> verified;  // verified loops so far
    std::size_t entry_bytes = 0;
};

VLoopDetector::VLoopDetector(const VLoopOptions& options)
    : impl_(std::make_unique<Impl>(options)) {}

VLoopDetector::~VLoopDetector() = default;

std::size_t VLoopDetector::size() const { return static_cast<std::size_t>(impl_->database.rows); }

const std::string& VLoopDetector::device() const { return impl_->netvlad.device(); }

const std::vector<LoopCandidate>& VLoopDetector::verifiedLoops() const { return impl_->verified; }

std::size_t VLoopDetector::memoryBytes() const {
    return impl_->database.total() * impl_->database.elemSize() + impl_->entry_bytes;
}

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

    KeyframeEntry entry = makeEntry(kf);
    if (entry.image_size.area() == 0) entry.image_size = keyframe_size;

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
            loop.query_frame = kf.frame_index;
            loop.match_frame = m.entries[loop.match].frame_index;
            loop.score = max_value;
            if (m.options.verify) {
                cv::TickMeter verify_timer;
                verify_timer.start();
                verifyLoop(entry, m.entries[loop.match], m.options, loop);
                verify_timer.stop();
                r.verify_ms = verify_timer.getTimeMilli();
                if (loop.verified) m.verified.push_back(loop);
            }
            r.loop = loop;
        }
    }
    m.database.push_back(descriptor);
    m.entry_bytes += entry.bytes();
    m.entries.push_back(std::move(entry));

    timer.stop();
    r.time_ms = timer.getTimeMilli();
    return r;
}

}  // namespace cslam
