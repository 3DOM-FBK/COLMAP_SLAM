#include "cslam/pgo/pose_graph.h"

#include <map>
#include <stdexcept>

#include <gtsam/geometry/Pose3.h>
#include <gtsam/linear/NoiseModel.h>
#include <gtsam/nonlinear/ISAM2.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/nonlinear/PriorFactor.h>
#include <gtsam/nonlinear/Values.h>
#include <gtsam/slam/BetweenFactor.h>
#include <opencv2/core.hpp>

namespace cslam {

namespace {

gtsam::Pose3 toPose3(const cv::Matx44d& T) {
    gtsam::Matrix3 R;
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) R(r, c) = T(r, c);
    // Odometry rotations are orthonormal up to rounding: project to be safe.
    return gtsam::Pose3(gtsam::Rot3::ClosestTo(R), gtsam::Point3(T(0, 3), T(1, 3), T(2, 3)));
}

cv::Matx44d toMatx(const gtsam::Pose3& P) {
    const gtsam::Matrix4 M = P.matrix();
    cv::Matx44d T;
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c) T(r, c) = M(r, c);
    return T;
}

// GTSAM Pose3 tangent order: rotation (3), then translation (3).
gtsam::SharedNoiseModel sigmas(double rot, double trans) {
    return gtsam::noiseModel::Diagonal::Sigmas(
        (gtsam::Vector6() << rot, rot, rot, trans, trans, trans).finished());
}

gtsam::Key key(std::size_t frame_index) { return static_cast<gtsam::Key>(frame_index); }

}  // namespace

struct PoseGraph::Impl {
    explicit Impl(const PoseGraphOptions& o) : options(o) {
        gtsam::ISAM2Params params;
        params.relinearizeThreshold = 0.01;
        params.relinearizeSkip = 1;
        isam = std::make_unique<gtsam::ISAM2>(params);

        odom_noise = sigmas(o.odom_sigma_rot, o.odom_sigma_trans);
        lost_noise = sigmas(o.lost_sigma_rot, o.lost_sigma_trans);
        const auto loop_gaussian = sigmas(o.loop_sigma_rot, o.loop_sigma_trans);
        loop_noise = o.loop_cauchy > 0
            ? gtsam::noiseModel::Robust::Create(
                  gtsam::noiseModel::mEstimator::Cauchy::Create(o.loop_cauchy), loop_gaussian)
            : loop_gaussian;
    }

    bool hasFrame(std::size_t f) const { return frames.count(f) > 0; }

    PoseGraphOptions options;
    std::unique_ptr<gtsam::ISAM2> isam;
    gtsam::SharedNoiseModel odom_noise, lost_noise, loop_noise;

    gtsam::NonlinearFactorGraph new_factors;
    gtsam::Values new_values;
    std::map<std::size_t, bool> frames;      // frame indices in the graph (value unused)
    bool has_last = false;
    std::size_t last_frame = 0;
    cv::Matx44d last_odometry;               // odometry pose of last_frame
    gtsam::Pose3 last_estimate;              // current estimate of last_frame
    std::vector<LoopCandidate> pending_loops;  // waiting for their frames
    std::size_t num_loops = 0;
    std::size_t new_loops = 0;
    double last_update_ms = 0.0;
};

PoseGraph::PoseGraph(const PoseGraphOptions& options) : impl_(std::make_unique<Impl>(options)) {}

PoseGraph::~PoseGraph() = default;

void PoseGraph::addFrame(std::size_t frame_index, const cv::Matx44d& T_world_cam, bool pose_updated) {
    Impl& m = *impl_;
    if (m.has_last && frame_index <= m.last_frame) {
        throw std::runtime_error("pose graph: frames must be added in increasing order");
    }
    const gtsam::Pose3 odometry = toPose3(T_world_cam);
    if (!m.has_last) {
        // The first frame defines the world frame.
        m.new_factors.addPrior(key(frame_index), odometry, sigmas(1e-6, 1e-6));
        m.new_values.insert(key(frame_index), odometry);
        m.last_estimate = odometry;
    } else {
        const gtsam::Pose3 relative = toPose3(m.last_odometry).between(odometry);  // T_prev_curr
        m.new_factors.emplace_shared<gtsam::BetweenFactor<gtsam::Pose3>>(
            key(m.last_frame), key(frame_index), relative, pose_updated ? m.odom_noise : m.lost_noise);
        // Initial guess: the corrected previous pose plus the odometry step, so
        // new frames continue from the loop-corrected trajectory.
        m.last_estimate = m.last_estimate.compose(relative);
        m.new_values.insert(key(frame_index), m.last_estimate);
    }
    m.frames[frame_index] = true;
    m.has_last = true;
    m.last_frame = frame_index;
    m.last_odometry = T_world_cam;
}

void PoseGraph::addLoop(const LoopCandidate& loop) {
    if (!loop.verified) return;
    impl_->pending_loops.push_back(loop);
}

bool PoseGraph::update() {
    Impl& m = *impl_;
    cv::TickMeter timer;
    timer.start();

    // Loop edges whose two frames are in the graph: T_query_match, i.e. the pose
    // of match seen from query (p_query = T * p_match).
    std::vector<LoopCandidate> still_pending;
    for (const auto& loop : m.pending_loops) {
        if (m.hasFrame(loop.query_frame) && m.hasFrame(loop.match_frame)) {
            m.new_factors.emplace_shared<gtsam::BetweenFactor<gtsam::Pose3>>(
                key(loop.query_frame), key(loop.match_frame), toPose3(loop.T_query_match),
                m.loop_noise);
            ++m.num_loops;
            ++m.new_loops;
        } else {
            still_pending.push_back(loop);
        }
    }
    m.pending_loops.swap(still_pending);

    const bool loops_added = m.new_loops > 0;
    if (!m.new_factors.empty() || !m.new_values.empty()) {
        m.isam->update(m.new_factors, m.new_values);
        // A loop moves many poses at once: a few more iterations to converge.
        if (loops_added) {
            for (int i = 0; i < 3; ++i) m.isam->update();
        }
        m.new_factors.resize(0);
        m.new_values.clear();
        if (m.has_last) m.last_estimate = m.isam->calculateEstimate<gtsam::Pose3>(key(m.last_frame));
    }
    m.new_loops = 0;

    timer.stop();
    m.last_update_ms = timer.getTimeMilli();
    return loops_added;
}

std::vector<std::pair<std::size_t, cv::Matx44d>> PoseGraph::estimate() const {
    std::vector<std::pair<std::size_t, cv::Matx44d>> poses;
    if (impl_->frames.empty()) return poses;
    const gtsam::Values values = impl_->isam->calculateEstimate();
    poses.reserve(impl_->frames.size());
    for (const auto& [frame, unused] : impl_->frames) {
        if (values.exists(key(frame))) {
            poses.emplace_back(frame, toMatx(values.at<gtsam::Pose3>(key(frame))));
        }
    }
    return poses;
}

std::size_t PoseGraph::numFrames() const { return impl_->frames.size(); }

std::size_t PoseGraph::numLoops() const { return impl_->num_loops; }

double PoseGraph::lastUpdateMs() const { return impl_->last_update_ms; }

}  // namespace cslam
