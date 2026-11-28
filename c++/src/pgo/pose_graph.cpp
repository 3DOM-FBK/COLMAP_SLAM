#include "cslam/pgo/pose_graph.h"

#include <cmath>
#include <map>
#include <stdexcept>

#include <gtsam/geometry/Pose3.h>
#include <gtsam/geometry/Similarity3.h>
#include <gtsam/inference/Symbol.h>
#include <gtsam/linear/NoiseModel.h>
#include <gtsam/nonlinear/ISAM2.h>
#include <gtsam/nonlinear/NonlinearFactor.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/nonlinear/PriorFactor.h>
#include <gtsam/nonlinear/Values.h>
#include <gtsam/slam/BetweenFactor.h>
#include <opencv2/core.hpp>

namespace cslam {

namespace {

using gtsam::Point3;
using gtsam::Pose3;
using gtsam::Similarity3;

// ------------------------------------------------------------ conversions --
// Stereo nodes are Pose3: p_world = R * p_cam + t.
// Mono nodes are Similarity3. GTSAM's action is p_world = s * (R * p_cam + t),
// so the camera centre is s * t.

Pose3 toPose3(const cv::Matx44d& T) {
    gtsam::Matrix3 R;
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) R(r, c) = T(r, c);
    // Odometry rotations are orthonormal up to rounding: project to be safe.
    return Pose3(gtsam::Rot3::ClosestTo(R), Point3(T(0, 3), T(1, 3), T(2, 3)));
}

Similarity3 toSim3(const cv::Matx44d& T) {
    const Pose3 P = toPose3(T);
    return Similarity3(P.rotation(), P.translation(), 1.0);
}

cv::Matx44d rigid(const gtsam::Rot3& R, const Point3& centre) {
    const gtsam::Matrix3 M = R.matrix();
    cv::Matx44d T = cv::Matx44d::eye();
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) T(r, c) = M(r, c);
        T(r, 3) = centre(r);
    }
    return T;
}

cv::Matx44d toMatx(const Pose3& P) { return rigid(P.rotation(), P.translation()); }

// Rigid pose of a Similarity3 node: rotation and camera centre (scale applied).
cv::Matx44d toMatx(const Similarity3& S) {
    return rigid(S.rotation(), S.transformFrom(Point3::Zero()));
}

Point3 centre(const Pose3& P) { return P.translation(); }
Point3 centre(const Similarity3& S) { return S.transformFrom(Point3::Zero()); }

// ----------------------------------------------------------------- noise --
// Pose3 tangent order: rotation (3), translation (3).
gtsam::SharedNoiseModel sigmas(double rot, double trans) {
    return gtsam::noiseModel::Diagonal::Sigmas(
        (gtsam::Vector6() << rot, rot, rot, trans, trans, trans).finished());
}

// Similarity3 tangent order: rotation (3), translation (3), log-scale (1).
gtsam::SharedNoiseModel sigmas7(double rot, double trans, double scale) {
    return gtsam::noiseModel::Diagonal::Sigmas(
        (gtsam::Vector7() << rot, rot, rot, trans, trans, trans, scale).finished());
}

gtsam::SharedNoiseModel robust(const gtsam::SharedNoiseModel& gaussian,
                               const gtsam::noiseModel::mEstimator::Base::shared_ptr& kernel) {
    return kernel ? gtsam::noiseModel::Robust::Create(kernel, gaussian) : gaussian;
}

gtsam::Key key(std::size_t frame_index) { return static_cast<gtsam::Key>(frame_index); }

// Key of T_enu_world. gtsam::Symbol('A', 0) is a large integer (the character
// is stored in the top byte), so it never collides with a frame index.
const gtsam::Key kAlignmentKey = gtsam::Symbol('A', 0).key();

// ------------------------------------------------------------ GNSS factor --
// GNSS position of a frame, measured in ENU, while the frame is in the
// odometry world: error = T_enu_world * centre(frame) - gnss.
// T = Pose3 (stereo) or Similarity3 (mono, then T_enu_world has a scale too).
template <typename T>
class GnssFactor : public gtsam::NoiseModelFactor2<T, T> {
public:
    using Base = gtsam::NoiseModelFactor2<T, T>;

    GnssFactor(gtsam::Key alignment, gtsam::Key frame, const Point3& enu,
               const gtsam::SharedNoiseModel& model)
        : Base(model, alignment, frame), enu_(enu) {}

    gtsam::Vector evaluateError(const T& T_enu_world, const T& T_world_cam,
                                boost::optional<gtsam::Matrix&> H_alignment = boost::none,
                                boost::optional<gtsam::Matrix&> H_frame = boost::none) const override {
        constexpr int D = gtsam::traits<T>::dimension;
        Eigen::Matrix<double, 3, D> H_c_frame, H_p_alignment;
        gtsam::Matrix33 H_p_c;
        const Point3 c = frameCentre(T_world_cam, H_frame ? &H_c_frame : nullptr);
        const Point3 p = T_enu_world.transformFrom(c, H_alignment ? &H_p_alignment : nullptr,
                                                   H_frame ? &H_p_c : nullptr);
        if (H_alignment) *H_alignment = H_p_alignment;
        if (H_frame) *H_frame = H_p_c * H_c_frame;
        return p - enu_;
    }

    gtsam::NonlinearFactor::shared_ptr clone() const override {
        return boost::static_pointer_cast<gtsam::NonlinearFactor>(
            gtsam::NonlinearFactor::shared_ptr(new GnssFactor(*this)));
    }

private:
    static Point3 frameCentre(const Pose3& P, gtsam::OptionalJacobian<3, 6> H) {
        return P.translation(H);
    }
    static Point3 frameCentre(const Similarity3& S, gtsam::OptionalJacobian<3, 7> H) {
        return S.transformFrom(Point3::Zero(), H);
    }

    Point3 enu_;
};

// -------------------------------------------------------------- alignment --
// enu ≈ c * R * world + t, by SVD (Umeyama). With_scale = false gives the rigid
// alignment (c = 1, Kabsch). The rotation is proper (det = +1), also for
// planar points.
struct Alignment {
    gtsam::Rot3 R;
    Point3 t;
    double scale = 1.0;
};

Alignment align(const std::vector<Point3>& world, const std::vector<Point3>& enu, bool with_scale) {
    const double n = static_cast<double>(world.size());
    Point3 mw = Point3::Zero(), me = Point3::Zero();
    for (size_t i = 0; i < world.size(); ++i) { mw += world[i]; me += enu[i]; }
    mw /= n;
    me /= n;
    gtsam::Matrix3 H = gtsam::Matrix3::Zero();
    double var_w = 0.0;
    for (size_t i = 0; i < world.size(); ++i) {
        H += (world[i] - mw) * (enu[i] - me).transpose();
        var_w += (world[i] - mw).squaredNorm();
    }
    const Eigen::JacobiSVD<gtsam::Matrix3> svd(H, Eigen::ComputeFullU | Eigen::ComputeFullV);
    gtsam::Matrix3 D = gtsam::Matrix3::Identity();
    D(2, 2) = (svd.matrixV() * svd.matrixU().transpose()).determinant() < 0 ? -1.0 : 1.0;
    const gtsam::Matrix3 R = svd.matrixV() * D * svd.matrixU().transpose();
    Alignment a;
    a.R = gtsam::Rot3(R);
    if (with_scale && var_w > 0) {
        a.scale = (svd.singularValues().asDiagonal() * D).trace() / var_w;
    }
    a.t = me - a.scale * (R * mw);
    return a;
}

// Spread of the points across their main direction: the square root of the
// second eigenvalue of their covariance (0 when they are all on a line).
double secondarySpread(const std::vector<Point3>& points) {
    Point3 mean = Point3::Zero();
    for (const auto& p : points) mean += p;
    mean /= static_cast<double>(points.size());
    gtsam::Matrix3 C = gtsam::Matrix3::Zero();
    for (const auto& p : points) C += (p - mean) * (p - mean).transpose();
    C /= static_cast<double>(points.size());
    const Eigen::SelfAdjointEigenSolver<gtsam::Matrix3> eig(C);  // ascending eigenvalues
    return std::sqrt(std::max(eig.eigenvalues()(1), 0.0));
}

}  // namespace

// ================================================================ PoseGraph ==
struct PoseGraph::Impl {
    explicit Impl(const PoseGraphOptions& o) : options(o), sim(o.similarity) {
        gtsam::ISAM2Params params;
        params.relinearizeThreshold = 0.01;
        params.relinearizeSkip = 1;
        // Mono: translation sigmas follow the (tiny, drifting) step lengths and
        // the scale is weakly constrained, so the Hessian is badly conditioned
        // (eigenvalues ~1e-4 to ~1e10): Cholesky fails ("indeterminant linear
        // system"), QR does not. Stereo keeps the faster Cholesky.
        if (o.similarity) params.factorization = gtsam::ISAM2Params::QR;
        isam = std::make_unique<gtsam::ISAM2>(params);

        namespace mest = gtsam::noiseModel::mEstimator;
        odom_noise = sigmas(o.odom_sigma_rot, o.odom_sigma_trans);
        lost_noise = sigmas(o.lost_sigma_rot, o.lost_sigma_trans);
        loop_noise = robust(sigmas(o.loop_sigma_rot, o.loop_sigma_trans),
                            o.loop_cauchy > 0 ? mest::Cauchy::Create(o.loop_cauchy) : nullptr);
        gnss_noise = robust(gtsam::noiseModel::Isotropic::Sigma(3, o.gnss_sigma),
                            o.gnss_huber > 0 ? mest::Huber::Create(o.gnss_huber) : nullptr);
    }

    bool hasFrame(std::size_t f) const { return frames.count(f) > 0; }

    Point3 centreOf(std::size_t frame) const {
        return sim ? centre(isam->calculateEstimate<Similarity3>(key(frame)))
                   : centre(isam->calculateEstimate<Pose3>(key(frame)));
    }

    // Moves the GNSS positions whose frame is in iSAM2 to `ready`.
    std::vector<std::pair<std::size_t, Point3>> takeReadyGnss() {
        std::vector<std::pair<std::size_t, Point3>> ready, waiting;
        for (const auto& g : pending_gnss) {
            (isam->valueExists(key(g.first)) ? ready : waiting).push_back(g);
        }
        pending_gnss.swap(waiting);
        return ready;
    }

    void addGnssFactors(const std::vector<std::pair<std::size_t, Point3>>& gnss) {
        for (const auto& [frame, enu] : gnss) {
            if (sim) {
                new_factors.emplace_shared<GnssFactor<Similarity3>>(kAlignmentKey, key(frame), enu,
                                                                    gnss_noise);
            } else {
                new_factors.emplace_shared<GnssFactor<Pose3>>(kAlignmentKey, key(frame), enu, gnss_noise);
            }
            ++num_gnss;
        }
    }

    // First alignment of the odometry world to ENU, from the current estimate
    // of the frames with GNSS (with a scale in the mono mode). Returns false
    // (and keeps the GNSS for later) if there are too few or all on a line.
    bool tryAlign() {
        std::vector<std::pair<std::size_t, Point3>> ready = takeReadyGnss();
        std::vector<Point3> world, enu;
        for (const auto& [frame, p] : ready) {
            world.push_back(centreOf(frame));
            enu.push_back(p);
        }
        if (static_cast<int>(ready.size()) < options.gnss_min_points ||
            secondarySpread(enu) < options.gnss_min_spread) {
            pending_gnss.insert(pending_gnss.end(), ready.begin(), ready.end());
            return false;
        }
        const Alignment a = align(world, enu, sim);
        if (sim) {
            // GTSAM: p_enu = s * (R * p + t), so t = a.t / s.
            new_values.insert(kAlignmentKey, Similarity3(a.R, a.t / a.scale, a.scale));
        } else {
            new_values.insert(kAlignmentKey, Pose3(a.R, a.t));
        }
        addGnssFactors(ready);
        aligned = true;
        return true;
    }

    PoseGraphOptions options;
    bool sim;  // Similarity3 nodes (mono)
    std::unique_ptr<gtsam::ISAM2> isam;
    gtsam::SharedNoiseModel odom_noise, lost_noise, loop_noise, gnss_noise;

    gtsam::NonlinearFactorGraph new_factors;
    gtsam::Values new_values;
    std::map<std::size_t, bool> frames;  // frame indices in the graph (value unused)
    bool has_last = false;
    std::size_t last_frame = 0;
    cv::Matx44d last_odometry;           // odometry pose of last_frame
    Pose3 last_pose;                     // current estimate of last_frame (stereo)
    Similarity3 last_sim;                // current estimate of last_frame (mono)
    double typical_step = 0.0;           // mono: recent odometry step length (lost frames)
    std::vector<LoopCandidate> pending_loops;  // waiting for their frames
    std::size_t num_loops = 0;
    std::size_t new_loops = 0;
    std::vector<std::pair<std::size_t, Point3>> pending_gnss;  // not in the graph yet
    bool aligned = false;                // T_enu_world in the graph
    std::size_t num_gnss = 0;
    double last_update_ms = 0.0;
};

PoseGraph::PoseGraph(const PoseGraphOptions& options) : impl_(std::make_unique<Impl>(options)) {}

PoseGraph::~PoseGraph() = default;

void PoseGraph::addFrame(std::size_t frame_index, const cv::Matx44d& T_world_cam, bool pose_updated) {
    Impl& m = *impl_;
    if (m.has_last && frame_index <= m.last_frame) {
        throw std::runtime_error("pose graph: frames must be added in increasing order");
    }
    const gtsam::Key k = key(frame_index);
    if (!m.sim) {
        const Pose3 odometry = toPose3(T_world_cam);
        if (!m.has_last) {
            // The first frame defines the world frame.
            m.new_factors.addPrior(k, odometry, sigmas(1e-6, 1e-6));
            m.last_pose = odometry;
        } else {
            const Pose3 relative = toPose3(m.last_odometry).between(odometry);  // T_prev_curr
            m.new_factors.emplace_shared<gtsam::BetweenFactor<Pose3>>(
                key(m.last_frame), k, relative, pose_updated ? m.odom_noise : m.lost_noise);
            // Initial guess: the corrected previous pose plus the odometry step, so
            // new frames continue from the loop-corrected trajectory.
            m.last_pose = m.last_pose.compose(relative);
        }
        m.new_values.insert(k, m.last_pose);
    } else {
        const Similarity3 odometry = toSim3(T_world_cam);
        if (!m.has_last) {
            // The first frame defines the world frame and its units (scale 1).
            // Looser than in stereo, so it does not worsen the conditioning.
            m.new_factors.addPrior(k, odometry, sigmas7(1e-3, 1e-3, 1e-3));
            m.last_sim = odometry;
        } else {
            // Relative motion in the units of the previous frame, scale ratio 1.
            const Similarity3 relative = toSim3(m.last_odometry).between(odometry);
            const double step = relative.translation().norm();
            gtsam::SharedNoiseModel noise;
            if (pose_updated && step > 0) {
                // Translation sigma relative to the step: the units are arbitrary
                // and shrink or grow with the scale drift.
                noise = sigmas7(m.options.odom_sigma_rot, std::max(m.options.odom_rel_trans * step, 1e-9),
                                m.options.odom_sigma_scale);
                m.typical_step = (m.typical_step == 0.0) ? step : 0.9 * m.typical_step + 0.1 * step;
            } else {
                // Tracking lost: the motion is unknown (about a few steps).
                noise = sigmas7(m.options.lost_sigma_rot, std::max(10.0 * m.typical_step, 1e-6),
                                m.options.odom_sigma_scale);
            }
            m.new_factors.emplace_shared<gtsam::BetweenFactor<Similarity3>>(key(m.last_frame), k,
                                                                            relative, noise);
            m.last_sim = m.last_sim.compose(relative);
        }
        m.new_values.insert(k, m.last_sim);
    }
    m.frames[frame_index] = true;
    m.has_last = true;
    m.last_frame = frame_index;
    m.last_odometry = T_world_cam;
}

void PoseGraph::addLoop(const LoopCandidate& loop) {
    // Mono: loops are never verified (no stereo 3D points) and their relative
    // pose would be metric, so loop edges are only used with Pose3 nodes.
    if (!loop.verified || impl_->sim) return;
    impl_->pending_loops.push_back(loop);
}

void PoseGraph::addGnss(std::size_t frame_index, const cv::Vec3d& enu) {
    impl_->pending_gnss.emplace_back(frame_index, Point3(enu[0], enu[1], enu[2]));
}

bool PoseGraph::gnssAligned() const { return impl_->aligned; }

cv::Matx44d PoseGraph::T_enu_world() const {
    if (!impl_->aligned) return cv::Matx44d::eye();
    if (!impl_->sim) return toMatx(impl_->isam->calculateEstimate<Pose3>(kAlignmentKey));
    // p_enu = s * (R * p + t) = (s R) p + s t
    const Similarity3 A = impl_->isam->calculateEstimate<Similarity3>(kAlignmentKey);
    cv::Matx44d T = rigid(A.rotation(), A.scale() * A.translation());
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) T(r, c) *= A.scale();
    return T;
}

std::size_t PoseGraph::numGnss() const { return impl_->num_gnss; }

bool PoseGraph::update() {
    Impl& m = *impl_;
    cv::TickMeter timer;
    timer.start();

    // Loop edges whose two frames are in the graph: T_query_match, i.e. the pose
    // of match seen from query (p_query = T * p_match).
    std::vector<LoopCandidate> still_pending;
    for (const auto& loop : m.pending_loops) {
        if (m.hasFrame(loop.query_frame) && m.hasFrame(loop.match_frame)) {
            m.new_factors.emplace_shared<gtsam::BetweenFactor<Pose3>>(
                key(loop.query_frame), key(loop.match_frame), toPose3(loop.T_query_match),
                m.loop_noise);
            ++m.num_loops;
            ++m.new_loops;
        } else {
            still_pending.push_back(loop);
        }
    }
    m.pending_loops.swap(still_pending);

    // GNSS of frames already optimized (once aligned).
    if (m.aligned) m.addGnssFactors(m.takeReadyGnss());

    // Runs iSAM2 on the queued factors and values. A loop or the GNSS alignment
    // moves many poses at once: a few more iterations to converge.
    auto run = [&](bool big_change) {
        if (m.new_factors.empty() && m.new_values.empty()) return;
        m.isam->update(m.new_factors, m.new_values);
        if (big_change) {
            for (int i = 0; i < 3; ++i) m.isam->update();
        }
        m.new_factors.resize(0);
        m.new_values.clear();
    };

    const bool loops_added = m.new_loops > 0;
    run(loops_added);
    // First alignment to ENU: needs the frames optimized above.
    const bool just_aligned = !m.aligned && !m.pending_gnss.empty() && m.tryAlign();
    run(just_aligned);
    if (m.has_last) {
        if (m.sim) m.last_sim = m.isam->calculateEstimate<Similarity3>(key(m.last_frame));
        else m.last_pose = m.isam->calculateEstimate<Pose3>(key(m.last_frame));
    }
    m.new_loops = 0;

    timer.stop();
    m.last_update_ms = timer.getTimeMilli();
    return loops_added || just_aligned;
}

std::vector<std::pair<std::size_t, cv::Matx44d>> PoseGraph::estimate() const {
    std::vector<std::pair<std::size_t, cv::Matx44d>> poses;
    if (impl_->frames.empty()) return poses;
    const gtsam::Values values = impl_->isam->calculateEstimate();
    poses.reserve(impl_->frames.size());
    for (const auto& [frame, unused] : impl_->frames) {
        if (!values.exists(key(frame))) continue;
        poses.emplace_back(frame, impl_->sim ? toMatx(values.at<Similarity3>(key(frame)))
                                             : toMatx(values.at<Pose3>(key(frame))));
    }
    return poses;
}

std::vector<std::pair<std::size_t, cv::Matx44d>> PoseGraph::estimateEnu() const {
    std::vector<std::pair<std::size_t, cv::Matx44d>> poses;
    if (!impl_->aligned) return poses;
    const gtsam::Values values = impl_->isam->calculateEstimate();
    for (const auto& [frame, unused] : impl_->frames) {
        if (!values.exists(key(frame))) continue;
        if (impl_->sim) {
            const Similarity3 A = values.at<Similarity3>(kAlignmentKey);
            const Similarity3 S = values.at<Similarity3>(key(frame));
            poses.emplace_back(frame, rigid(A.rotation() * S.rotation(), A.transformFrom(centre(S))));
        } else {
            const Pose3 A = values.at<Pose3>(kAlignmentKey);
            poses.emplace_back(frame, toMatx(A.compose(values.at<Pose3>(key(frame)))));
        }
    }
    return poses;
}

std::size_t PoseGraph::numFrames() const { return impl_->frames.size(); }

std::size_t PoseGraph::numLoops() const { return impl_->num_loops; }

double PoseGraph::lastUpdateMs() const { return impl_->last_update_ms; }

}  // namespace cslam
