#include "mono_odometry.h"

#include "focal_calibration.h"
#include "pose_filter.h"
#include "vi_window_ba.h"
#include "window_ba.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <deque>
#include <optional>
#include <stdexcept>
#include <unordered_map>

#include <PoseLib/poselib.h>
#include <opencv2/calib3d.hpp>
#include <opencv2/features2d.hpp>
#include <opencv2/imgproc.hpp>

namespace cslam {

namespace {

constexpr double kRad2Deg = 180.0 / CV_PI;

double rotationAngleDeg(const cv::Matx44d& T) {
    const double c = std::clamp((T(0, 0) + T(1, 1) + T(2, 2) - 1.0) / 2.0, -1.0, 1.0);
    return std::acos(c) * kRad2Deg;
}

double translationNorm(const cv::Matx44d& T) {
    return std::sqrt(T(0, 3) * T(0, 3) + T(1, 3) * T(1, 3) + T(2, 3) * T(2, 3));
}

cv::Matx44d makePose(const cv::Mat& R, const cv::Mat& t) {
    cv::Matx44d T = cv::Matx44d::eye();
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) T(i, j) = R.at<double>(i, j);
        T(i, 3) = t.at<double>(i);
    }
    return T;
}

// Pose of a frame, kept as world -> camera: x_cam = R * X_world + t.
struct Frame {
    std::vector<cv::KeyPoint> kp;  // raw (distorted) pixels, resized image
    cv::Mat desc;
    std::vector<cv::Point2f> norm;  // undistorted, normalized image coordinates
    std::vector<cv::Point3d> pt3d;  // world frame, valid where has3d
    std::vector<char> has3d;
    // Self-calibration: id of the tie point of each keypoint (-1: none), and the index of
    // this frame in the bundle adjustment window (-1: not in it).
    std::vector<int> pt_id;
    int slot = -1;
    // Solver::WindowBa: id of the map point of each keypoint (-1: none) and of this frame.
    std::vector<int> wid;
    // Track (Impl::tracks) of each keypoint that has no 3D point yet (-1: none).
    std::vector<int> tid;
    int uid = -1;
    double t = -1;  // timestamp (s) of the image, -1 unknown
    cv::Matx44d T_cw = cv::Matx44d::eye();
};

// A feature followed over several keyframes whose 3D point could not be triangulated yet
// (triangulation angle too small): triangulated from the oldest observation as soon as the
// camera has moved enough.
struct Track {
    cv::Matx44d T0 = cv::Matx44d::eye();  // pose (world -> camera) of the first observation
    std::vector<std::pair<int, cv::Point2f>> obs;  // (frame uid, normalized point), oldest first
};

// Solver::WindowBa: a keyframe of the window with its observations (normalized coordinates).
struct WinObs {
    int id;
    double x, y;
};
struct WinFrame {
    int uid = -1;
    cv::Matx44d T_cw = cv::Matx44d::eye();
    std::vector<WinObs> obs;
    double t = -1;  // time (s), -1 unknown
    // Visual-inertial: velocity (metric, world frame) and IMU biases.
    Eigen::Vector3d v = Eigen::Vector3d::Zero(), bg = Eigen::Vector3d::Zero(),
                    ba = Eigen::Vector3d::Zero();
};

}  // namespace

struct MonoOdometry::Impl {
    Impl(const Calibration& c, const OdometryOptions& o)
        : calib(c), opt(o), kf(o.kalman_filter) {
        if (opt.scale <= 0.0) throw std::invalid_argument("scale must be > 0");
        if (opt.num_features <= 0) throw std::invalid_argument("num_features must be > 0");
        // Intrinsics of the (resized) images the frames are processed at.
        calib.fx *= opt.scale;
        calib.fy *= opt.scale;
        calib.cx *= opt.scale;
        calib.cy *= opt.scale;
        calib.width = static_cast<int>(std::lround(calib.width * opt.scale));
        calib.height = static_cast<int>(std::lround(calib.height * opt.scale));
        focal = 0.5 * (calib.fx + calib.fy);
        K = (cv::Mat_<double>(3, 3) << calib.fx, 0, calib.cx, 0, calib.fy, calib.cy, 0, 0, 1);
        distCoeffs = (cv::Mat_<double>(1, 4) << calib.dist[0], calib.dist[1], calib.dist[2],
                      calib.dist[3]);
        orb = cv::ORB::create(opt.num_features, opt.orb_scale_factor, opt.orb_levels, 31, 0, 2,
                              cv::ORB::HARRIS_SCORE, 31, opt.fast_threshold);
        if (opt.use_sift) sift = cv::SIFT::create(opt.num_features);
        matcher = cv::BFMatcher::create(cv::NORM_HAMMING, false);
        matcher_l2 = cv::BFMatcher::create(cv::NORM_L2, false);
        ba_recording = opt.self_calibrate;
        imu_ext = ImuExtrinsics::fromBodyToCamera(opt.imu_T_bc);
        ext_ready = !opt.imu_extrinsics_unknown;
        if (opt.imu_extrinsics_unknown) imu_ext = ImuExtrinsics();  // identity until estimated
        imu_noise = opt.imu_noise;
    }

    // ------------------------------------------------------------ features --
    // ORB, or the features computed outside (ALIKED: pixels of the processed image, float
    // descriptors).
    Frame extract(const cv::Mat& gray, const ExternalFeatures* ext) {
        Frame f;
        if (ext) {
            const std::size_t m = ext->points.size();
            f.kp.resize(m);
            for (std::size_t i = 0; i < m; ++i) f.kp[i] = cv::KeyPoint(ext->points[i], 1.f);
            f.desc = ext->descriptors.clone();
        } else {
            cv::Mat img = gray;
            if (opt.scale != 1.0) cv::resize(gray, img, cv::Size(), opt.scale, opt.scale, cv::INTER_AREA);
            if (sift) {
                sift->detectAndCompute(img, cv::noArray(), f.kp, f.desc);
            } else {
                orb->detectAndCompute(img, cv::noArray(), f.kp, f.desc);
            }
        }
        const std::size_t n = f.kp.size();
        f.has3d.assign(n, 0);
        f.pt3d.resize(n);
        f.pt_id.assign(n, -1);
        f.wid.assign(n, -1);
        f.tid.assign(n, -1);
        if (n > 0) {
            std::vector<cv::Point2f> raw(n);
            for (std::size_t i = 0; i < n; ++i) raw[i] = f.kp[i].pt;
            cv::undistortPoints(raw, f.norm, K, distCoeffs);
        }
        return f;
    }

    // Ratio test a -> b, kept only if b -> a agrees (mutual nearest neighbour).
    // DMatch: queryIdx in a, trainIdx in b.
    std::vector<cv::DMatch> match(const Frame& a, const Frame& b) const {
        std::vector<cv::DMatch> out;
        if (a.desc.rows < 2 || b.desc.rows < 2) return out;
        std::vector<std::vector<cv::DMatch>> ab, ba;
        const bool is_float = a.desc.type() == CV_32F;  // ALIKED: L2, ORB: Hamming
        const cv::Ptr<cv::BFMatcher>& bf = is_float ? matcher_l2 : matcher;
        const float ratio = is_float ? (sift ? opt.match_ratio_sift : opt.match_ratio_float)
                                     : opt.match_ratio;
        bf->knnMatch(a.desc, b.desc, ab, 2);
        bf->knnMatch(b.desc, a.desc, ba, 1);
        out.reserve(ab.size());
        for (const auto& m : ab) {
            if (m.size() < 2 || m[0].distance >= ratio * m[1].distance) continue;
            const auto& back = ba[m[0].trainIdx];
            if (back.empty() || back[0].trainIdx != m[0].queryIdx) continue;
            out.push_back(m[0]);
        }
        return out;
    }

    // ------------------------------------------------------- triangulation --
    // Linear (DLT) triangulation of the matches `sel` of (a, b), a and b with
    // their T_cw set. Writes the points that pass the cheirality, reprojection
    // and angle checks into b. Returns how many. While the self-calibration window
    // is being recorded, every new point gets an id and its observations in the frames
    // of the window are stored.
    int triangulate(const Frame& a, Frame& b, const std::vector<cv::DMatch>& matches,
                    const std::vector<int>& sel, double min_angle_deg) {
        const cv::Matx33d Ra = a.T_cw.get_minor<3, 3>(0, 0), Rb = b.T_cw.get_minor<3, 3>(0, 0);
        const cv::Vec3d ta(a.T_cw(0, 3), a.T_cw(1, 3), a.T_cw(2, 3));
        const cv::Vec3d tb(b.T_cw(0, 3), b.T_cw(1, 3), b.T_cw(2, 3));
        const cv::Vec3d Ca = -(Ra.t() * ta), Cb = -(Rb.t() * tb);
        const double thr = opt.tri_max_error_px / focal;
        const double cos_max = std::cos(min_angle_deg / kRad2Deg);

        int count = 0;
        for (int i : sel) {
            const cv::DMatch& m = matches[i];
            const cv::Point2f& xa = a.norm[m.queryIdx];
            const cv::Point2f& xb = b.norm[m.trainIdx];
            // Rows: u * P3 - P1, v * P3 - P2 for each view (P = [R | t], K = I).
            cv::Matx44d A;
            for (int j = 0; j < 4; ++j) {
                A(0, j) = xa.x * a.T_cw(2, j) - a.T_cw(0, j);
                A(1, j) = xa.y * a.T_cw(2, j) - a.T_cw(1, j);
                A(2, j) = xb.x * b.T_cw(2, j) - b.T_cw(0, j);
                A(3, j) = xb.y * b.T_cw(2, j) - b.T_cw(1, j);
            }
            cv::Mat w, u, vt;
            cv::SVD::compute(cv::Mat(A), w, u, vt);
            const double* h = vt.ptr<double>(3);
            if (std::abs(h[3]) < 1e-12) continue;
            const cv::Vec3d X(h[0] / h[3], h[1] / h[3], h[2] / h[3]);

            const cv::Vec3d pa = Ra * X + ta, pb = Rb * X + tb;
            if (pa[2] <= 1e-9 || pb[2] <= 1e-9) continue;
            if (std::hypot(pa[0] / pa[2] - xa.x, pa[1] / pa[2] - xa.y) > thr) continue;
            if (std::hypot(pb[0] / pb[2] - xb.x, pb[1] / pb[2] - xb.y) > thr) continue;
            const cv::Vec3d ra = X - Ca, rb = X - Cb;
            const double cosang = ra.dot(rb) / (cv::norm(ra) * cv::norm(rb) + 1e-18);
            if (cosang > cos_max) continue;  // angle too small

            b.pt3d[m.trainIdx] = cv::Point3d(X[0], X[1], X[2]);
            b.has3d[m.trainIdx] = 1;
            if (ba_recording) {
                const int id = static_cast<int>(ba_landmarks.size());
                ba_landmarks.push_back(b.pt3d[m.trainIdx]);
                b.pt_id[m.trainIdx] = id;
                recordObservation(b.slot, id, b.kp[m.trainIdx].pt);
                recordObservation(a.slot, id, a.kp[m.queryIdx].pt);
            }
            if (windowMode()) {
                const int id = next_wid++;
                wlandmarks[id] = b.pt3d[m.trainIdx];
                b.wid[m.trainIdx] = id;
                recordWin(b.uid, id, b.norm[m.trainIdx]);
                recordWin(a.uid, id, a.norm[m.queryIdx]);
            }
            ++count;
        }
        return count;
    }

    // ------------------------------------------------- triangulation of tracks --
    // Pose of the first observation of a track (the refined one while it is in the window).
    cv::Matx44d anchorPose(const Track& tr) const {
        const int uid = tr.obs.front().first;
        if (uid >= 0) {
            for (auto it = window.rbegin(); it != window.rend(); ++it) {
                if (it->uid == uid) return it->T_cw;
            }
        }
        return tr.T0;
    }

    // 0: triangulated (X), 1: angle too small (keep the track), 2: rejected.
    int triangulateTrack(const Track& tr, const Frame& cur, int t, cv::Vec3d& X) const {
        const cv::Matx44d Ta = anchorPose(tr);
        const cv::Matx44d& Tb = cur.T_cw;
        const cv::Point2f& xa = tr.obs.front().second;
        const cv::Point2f& xb = cur.norm[t];
        cv::Matx44d A;
        for (int j = 0; j < 4; ++j) {
            A(0, j) = xa.x * Ta(2, j) - Ta(0, j);
            A(1, j) = xa.y * Ta(2, j) - Ta(1, j);
            A(2, j) = xb.x * Tb(2, j) - Tb(0, j);
            A(3, j) = xb.y * Tb(2, j) - Tb(1, j);
        }
        cv::Mat w, u, vt;
        cv::SVD::compute(cv::Mat(A), w, u, vt);
        const double* h = vt.ptr<double>(3);
        if (std::abs(h[3]) < 1e-12) return 2;
        X = cv::Vec3d(h[0] / h[3], h[1] / h[3], h[2] / h[3]);
        const cv::Matx33d Ra = Ta.get_minor<3, 3>(0, 0), Rb = Tb.get_minor<3, 3>(0, 0);
        const cv::Vec3d ta(Ta(0, 3), Ta(1, 3), Ta(2, 3)), tb(Tb(0, 3), Tb(1, 3), Tb(2, 3));
        const cv::Vec3d pa = Ra * X + ta, pb = Rb * X + tb;
        if (pa[2] <= 1e-9 || pb[2] <= 1e-9) return 2;
        const double thr = opt.tri_max_error_px / focal;
        if (std::hypot(pa[0] / pa[2] - xa.x, pa[1] / pa[2] - xa.y) > thr) return 2;
        if (std::hypot(pb[0] / pb[2] - xb.x, pb[1] / pb[2] - xb.y) > thr) return 2;
        const cv::Vec3d ra = X - (-(Ra.t() * ta)), rb = X - (-(Rb.t() * tb));
        const double cosang = ra.dot(rb) / (cv::norm(ra) * cv::norm(rb) + 1e-18);
        if (cosang > std::cos(opt.tri_min_angle_deg / kRad2Deg)) return 1;
        return 0;
    }

    // Replaces triangulate(prev, cur, ...) for the matches without a 3D point: a match whose
    // angle is too small keeps its track (anchored at its first observation) for the next
    // keyframes instead of being discarded.
    void triangulateWithTracks(const Frame& prev, Frame& cur, const std::vector<cv::DMatch>& ms,
                               const std::vector<int>& fresh) {
        std::unordered_map<int, Track> next;
        for (int i : fresh) {
            const int q = ms[i].queryIdx, t = ms[i].trainIdx;
            Track tr;
            const auto old = prev.tid[q] >= 0 ? tracks.find(prev.tid[q]) : tracks.end();
            if (old != tracks.end()) {
                tr = old->second;
            } else {
                tr.T0 = prev.T_cw;
                tr.obs.emplace_back(prev.uid, prev.norm[q]);
            }
            tr.obs.emplace_back(cur.uid, cur.norm[t]);
            cv::Vec3d X;
            const int res = triangulateTrack(tr, cur, t, X);
            if (res == 0) {
                cur.pt3d[t] = cv::Point3d(X[0], X[1], X[2]);
                cur.has3d[t] = 1;
                if (windowMode()) {
                    const int id = next_wid++;
                    wlandmarks[id] = cur.pt3d[t];
                    cur.wid[t] = id;
                    for (const auto& o : tr.obs) recordWin(o.first, id, o.second);
                }
            } else if (res == 1 && static_cast<int>(tr.obs.size()) <= opt.track_max_obs) {
                cur.tid[t] = next_tid;
                next[next_tid++] = std::move(tr);
            }
        }
        tracks.swap(next);
    }

    // ------------------------------------------------------ initialization --
    // `ref` has the pose of the map frame it starts from (identity at first,
    // the last known pose after a loss, so the world frame is kept).
    bool initialize(Frame& cur, FrameResult& r) {
        const Frame& ref = *ref_frame;
        const std::vector<cv::DMatch> ms = match(ref, cur);
        r.num_matches = static_cast<int>(ms.size());
        if (r.num_matches < opt.init_min_matches) {
            r.status = "init: too few matches";
            return false;
        }
        std::vector<cv::Point2f> pa, pb;
        pa.reserve(ms.size());
        pb.reserve(ms.size());
        for (const auto& m : ms) {
            pa.push_back(ref.norm[m.queryIdx]);
            pb.push_back(cur.norm[m.trainIdx]);
        }
        cv::Mat mask;
        const cv::Mat E = cv::findEssentialMat(pa, pb, 1.0, cv::Point2d(0, 0), cv::RANSAC, 0.999,
                                               opt.init_ransac_px / focal, mask);
        if (E.empty() || E.rows != 3) {
            r.status = "init: essential matrix failed";
            return false;
        }
        cv::Mat R, t;
        const int n = cv::recoverPose(E, pa, pb, R, t, 1.0, cv::Point2d(0, 0), mask);
        if (n < opt.init_min_points) {
            r.status = "init: pose recovery failed";
            return false;
        }
        if (std::abs(t.at<double>(2)) > opt.init_max_forward_motion) {
            r.status = "init: forward motion, no parallax";
            return false;
        }
        cur.T_cw = makePose(R, t) * ref.T_cw;  // unit baseline

        std::vector<int> sel;
        for (std::size_t i = 0; i < ms.size(); ++i) {
            if (mask.at<uchar>(static_cast<int>(i))) sel.push_back(static_cast<int>(i));
        }
        if (ba_recording) {
            // The window of the self-calibration starts with the initialization pair.
            resetWindow();
            ref_frame->slot = 0;
            cur.slot = 1;
            ba_T = {ref.T_cw, cur.T_cw};
        }
        if (windowMode()) {
            clearWindowMap();
            ref_frame->uid = next_uid++;
            cur.uid = next_uid++;
            pushWin(ref_frame->uid, ref.T_cw, ref.t);
            pushWin(cur.uid, cur.T_cw, cur.t);
        }
        tracks.clear();
        const int count = triangulate(ref, cur, ms, sel, opt.init_min_tri_angle_deg);
        if (count < opt.init_min_points) {
            r.status = "init: not enough parallax";
            return false;
        }
        r.num_inliers = count;
        return true;
    }

    // ------------------------------------------------------------ tracking --
    struct PnPResult {
        bool ok = false;
        cv::Matx44d T_cw = cv::Matx44d::eye();
        std::vector<char> inlier;  // per match
        int num_points = 0, num_inliers = 0;
    };

    PnPResult trackPnP(const Frame& prev, const Frame& cur,
                       const std::vector<cv::DMatch>& ms) const {
        PnPResult res;
        res.inlier.assign(ms.size(), 0);
        std::vector<poselib::Point2D> p2;
        std::vector<poselib::Point3D> p3;
        std::vector<int> index;  // into ms
        for (std::size_t i = 0; i < ms.size(); ++i) {
            if (!prev.has3d[ms[i].queryIdx]) continue;
            const cv::Point2f& p = cur.kp[ms[i].trainIdx].pt;
            const cv::Point3d& X = prev.pt3d[ms[i].queryIdx];
            p2.emplace_back(p.x, p.y);
            p3.emplace_back(X.x, X.y, X.z);
            index.push_back(static_cast<int>(i));
        }
        res.num_points = static_cast<int>(p2.size());
        if (res.num_points < opt.pnp_min_inliers) return res;

        const poselib::Camera camera(
            "OPENCV",
            {calib.fx, calib.fy, calib.cx, calib.cy, calib.dist[0], calib.dist[1], calib.dist[2],
             calib.dist[3]},
            calib.width, calib.height);
        poselib::RansacOptions ransac;
        ransac.max_reproj_error = opt.pnp_max_error_px;
        poselib::BundleOptions bundle;
        poselib::CameraPose pose;
        std::vector<char> inliers;
        const poselib::RansacStats stats =
            poselib::estimate_absolute_pose(p2, p3, camera, ransac, bundle, &pose, &inliers);
        if (static_cast<int>(stats.num_inliers) < opt.pnp_min_inliers) return res;

        const Eigen::Matrix3d R = pose.R();
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) res.T_cw(i, j) = R(i, j);
            res.T_cw(i, 3) = pose.t(i);
        }
        for (std::size_t k = 0; k < index.size(); ++k) res.inlier[index[k]] = inliers[k];
        res.num_inliers = static_cast<int>(stats.num_inliers);
        res.ok = true;
        return res;
    }

    // Constant velocity: replaces cur.T_cw by the prediction when the PnP pose
    // is too far from it. Always updates the pose history.
    void applyMotionModel(Frame& cur, FrameResult& r) {
        cv::Matx44d T_wc = cur.T_cw.inv();
        if (opt.motion_check && pose_n1 && pose_n2) {
            const cv::Matx44d velocity = pose_n2->inv() * *pose_n1;  // n-2 -> n-1
            const cv::Matx44d predicted = *pose_n1 * velocity;
            const double step = translationNorm(velocity);
            const cv::Matx44d diff = predicted.inv() * T_wc;
            const double rotation = rotationAngleDeg(diff);
            const double translation = translationNorm(diff) / std::max(step, 1e-12);
            std::string reason;
            if (rotation > opt.cv_max_rotation_deg) {
                reason = "rotation off by " + std::to_string(static_cast<int>(rotation)) + " deg";
            } else if (translation > opt.cv_max_translation) {
                reason = "position off by " + std::to_string(translation).substr(0, 4) + " steps";
            }
            if (!reason.empty()) {
                T_wc = predicted;
                cur.T_cw = predicted.inv();
                r.pose_updated = false;  // a guess, never a keyframe
                r.status = "constant velocity (" + reason + ")";
            }
        }
        pose_n2 = pose_n1;
        pose_n1 = T_wc;
    }

    // ------------------------------------------------------- keyframe gate --
    // Is there enough innovation since the last keyframe? ORB matches between the
    // last keyframe and `cur` are verified with an essential matrix (RANSAC, on
    // normalized coordinates); the median length (pixels) of the displacement
    // vectors of the verified keypoints is compared with kf_min_median_px. Fills
    // the vectors and the median in r for the visualization.
    bool keyframeGate(const Frame& cur, FrameResult& r) {
        if (!kf_frame) {
            r.status = "first keyframe";
            return true;
        }
        const Frame& kf = *kf_frame;
        const std::vector<cv::DMatch> ms = match(kf, cur);
        r.num_matches = static_cast<int>(ms.size());
        if (r.num_matches < opt.kf_min_matches) {
            r.status = "keyframe: overlap with the last keyframe lost";
            return true;
        }

        std::vector<cv::Point2f> pa, pb;
        pa.reserve(ms.size());
        pb.reserve(ms.size());
        for (const auto& m : ms) {
            pa.push_back(kf.norm[m.queryIdx]);
            pb.push_back(cur.norm[m.trainIdx]);
        }
        cv::Mat mask;
        const cv::Mat E = cv::findEssentialMat(pa, pb, 1.0, cv::Point2d(0, 0), cv::RANSAC, 0.999,
                                               opt.init_ransac_px / focal, mask);
        const bool verified = !E.empty() && mask.rows == static_cast<int>(ms.size());

        std::vector<double> norms;
        norms.reserve(ms.size());
        r.vectors.reserve(ms.size());
        for (std::size_t i = 0; i < ms.size(); ++i) {
            if (verified && !mask.at<uchar>(static_cast<int>(i))) continue;
            const cv::Point2f& a = kf.kp[ms[i].queryIdx].pt;
            const cv::Point2f& b = cur.kp[ms[i].trainIdx].pt;
            r.vectors.emplace_back(a, b);
            norms.push_back(std::hypot(b.x - a.x, b.y - a.y));
        }
        r.num_verified = static_cast<int>(norms.size());
        if (norms.empty()) {
            r.status = "keyframe: no verified matches";
            return true;
        }
        std::nth_element(norms.begin(), norms.begin() + norms.size() / 2, norms.end());
        r.median_disp_px = norms[norms.size() / 2];
        if (opt.use_imu && opt.kf_max_dt > 0 && cur.t >= 0 && kf.t >= 0 && cur.t - kf.t > opt.kf_max_dt) {
            return true;  // long interval: the IMU preintegration gets inaccurate
        }
        return r.median_disp_px >= opt.kf_min_median_px;
    }

    void startReference(Frame&& f) {
        f.T_cw = last_T_cw;
        ref_frame = std::make_unique<Frame>(std::move(f));
        ref_age = 0;
    }

    // Pose reported for the current frame: the Kalman-filtered one if the filter is on.
    cv::Matx44d outputPose() const { return kf_pose ? *kf_pose : last_T_cw.inv(); }

    // Kalman filter: starts with the pose of the initialization, one measurement per tracked
    // keyframe afterwards (the map keeps the unfiltered poses, only the output is filtered).
    void kalmanStart() {
        if (!opt.kalman) return;
        kf.reset();
        kf_pose = kf.update(last_T_cw.inv(), frame_index).T_wc;
    }

    void kalmanUpdate(const Frame& cur, FrameResult& r) {
        const PoseFilter::Output o = kf.update(cur.T_cw.inv(), frame_index);
        kf_pose = o.T_wc;
        if (!o.accepted) r.status += " [kalman: measurement rejected]";
    }

    FrameResult process(const cv::Mat& gray, double timestamp, const ExternalFeatures* ext) {
        const int64 t0 = cv::getTickCount();
        ++frame_index;
        FrameResult r;
        if (gray.empty() || gray.type() != CV_8UC1) {
            r.status = "invalid image (need 8-bit grayscale)";
            r.T_world_cam = outputPose();
            return r;
        }
        Frame cur = extract(gray, ext);
        cur.t = timestamp;
        r.num_keypoints = static_cast<int>(cur.kp.size());
        r.image_width = static_cast<int>(std::lround(gray.cols * opt.scale));
        r.image_height = static_cast<int>(std::lround(gray.rows * opt.scale));
        img_w = r.image_width;
        img_h = r.image_height;

        // Keyframe gate: only frames with enough innovation go to the odometry.
        if (!keyframeGate(cur, r)) {
            char text[64];
            std::snprintf(text, sizeof text, "not a keyframe (median %.1f px)", r.median_disp_px);
            r.status = text;
            r.initialized = initialized;
            r.T_world_cam = outputPose();
            r.focal_px = focal;
        r.imu_ready = imu_ready;
        r.imu_scale = imu_ready ? imu_scale : 0.0;
            r.map_id = map_counter;
            r.time_ms = (cv::getTickCount() - t0) * 1000.0 / cv::getTickFrequency();
            return r;
        }
        r.is_keyframe = true;
        kf_frame = std::make_unique<Frame>(cur);  // copy: cur is handed to the odometry

        if (!initialized) {
            if (!ref_frame) {
                r.status = "reference image set";
                startReference(std::move(cur));
            } else {
                ++ref_age;
                if (initialize(cur, r)) {
                    r.pose_updated = true;
                    r.status = "initialized";
                    last_T_cw = cur.T_cw;
                    pose_n1 = pose_n2 = std::nullopt;
                    pose_n1 = cur.T_cw.inv();
                    prev_frame = std::make_unique<Frame>(std::move(cur));
                    ref_frame.reset();
                    initialized = true;
                    ++map_counter;
                    lost_frames = 0;
                    kalmanStart();
                } else if (ref_age >= opt.init_max_gap || r.num_matches < opt.init_min_matches) {
                    // The reference is too old, or too little of it is still visible.
                    startReference(std::move(cur));
                }
            }
        } else {
            track(cur, r);
        }

        r.initialized = initialized;
        r.T_world_cam = outputPose();
        r.focal_px = focal;
        r.imu_ready = imu_ready;
        r.imu_scale = imu_ready ? imu_scale : 0.0;
        r.map_id = map_counter;
        r.time_ms = (cv::getTickCount() - t0) * 1000.0 / cv::getTickFrequency();
        return r;
    }

    void track(Frame& cur, FrameResult& r) {
        const Frame& prev = *prev_frame;
        const std::vector<cv::DMatch> ms = match(prev, cur);
        r.num_matches = static_cast<int>(ms.size());
        const PnPResult pnp = trackPnP(prev, cur, ms);
        r.num_points = pnp.num_points;

        if (!pnp.ok) {
            // Keep the last pose, and try again against the same previous frame.
            r.status = "tracking lost";
            r.pose_updated = false;
            if (++lost_frames >= opt.max_lost_frames) {
                // Start a new map from the last known pose (new arbitrary scale).
                initialized = false;
                prev_frame.reset();
                clearWindowMap();
                tracks.clear();
                kf.reset();
                kf_pose.reset();
                pose_n1 = pose_n2 = std::nullopt;
                startReference(std::move(cur));
                r.status = "tracking lost, re-initializing";
            }
            return;
        }

        lost_frames = 0;
        cur.T_cw = pnp.T_cw;
        r.pose_updated = true;
        r.num_inliers = pnp.num_inliers;
        r.status = "tracking";
        applyMotionModel(cur, r);
        // Self-calibration window: tracked keyframes (not constant-velocity guesses).
        if (ba_recording && r.pose_updated &&
            static_cast<int>(ba_T.size()) < opt.calib_num_keyframes) {
            cur.slot = static_cast<int>(ba_T.size());
            ba_T.push_back(cur.T_cw);
        }

        if (windowMode() && r.pose_updated) {
            cur.uid = next_uid++;
            pushWin(cur.uid, cur.T_cw, cur.t);
        }

        // Points for the next frame: PnP inliers keep their 3D point (consistent
        // scale), everything else is triangulated from (prev, cur).
        std::vector<int> fresh;
        for (std::size_t i = 0; i < ms.size(); ++i) {
            const int q = ms[i].queryIdx, t = ms[i].trainIdx;
            if (pnp.inlier[i] && prev.has3d[q]) {
                cur.pt3d[t] = prev.pt3d[q];
                cur.has3d[t] = 1;
                if (windowMode() && prev.wid[q] >= 0 && wlandmarks.count(prev.wid[q])) {
                    cur.wid[t] = prev.wid[q];  // same map point, one more observation
                    recordWin(cur.uid, prev.wid[q], cur.norm[t]);
                }
                if (ba_recording && prev.pt_id[q] >= 0) {  // same tie point, one more observation
                    cur.pt_id[t] = prev.pt_id[q];
                    recordObservation(cur.slot, prev.pt_id[q], cur.kp[t].pt);
                }
            } else {
                fresh.push_back(static_cast<int>(i));
            }
        }
        if (ba_recording || opt.track_max_obs <= 0) {
            triangulate(prev, cur, ms, fresh, opt.tri_min_angle_deg);
        } else {
            triangulateWithTracks(prev, cur, ms, fresh);
        }
        if (windowMode() && r.pose_updated) windowAdjust(cur, r);
        if (opt.kalman && r.pose_updated) kalmanUpdate(cur, r);

        last_T_cw = cur.T_cw;
        prev_frame = std::make_unique<Frame>(std::move(cur));

        if (ba_recording && static_cast<int>(ba_T.size()) >= opt.calib_num_keyframes) {
            selfCalibrate(r);
        }
    }

    // ------------------------------------------------ Solver::WindowBa --
    bool windowMode() const { return opt.solver == Solver::WindowBa; }

    void clearWindowMap() {
        window.clear();
        wlandmarks.clear();
        imu_ready = false;  // a new map has a new scale: the IMU is initialized again
    }

    // Camera center (map units) of a world -> camera pose.
    static Eigen::Vector3d cameraCenter(const cv::Matx44d& T_cw) {
        const cv::Matx33d R = T_cw.get_minor<3, 3>(0, 0);
        const cv::Vec3d t(T_cw(0, 3), T_cw(1, 3), T_cw(2, 3));
        const cv::Vec3d c = -(R.t() * t);
        return Eigen::Vector3d(c[0], c[1], c[2]);
    }

    // Adds a keyframe to the window. With the IMU running, its velocity starts from the finite
    // difference of the camera centers (metric) and its biases from the previous keyframe.
    void pushWin(int uid, const cv::Matx44d& T_cw, double t) {
        WinFrame f;
        f.uid = uid;
        f.T_cw = T_cw;
        f.t = t;
        if (!window.empty()) {
            const WinFrame& prev = window.back();
            f.bg = prev.bg;
            f.ba = prev.ba;
            if (imu_ready && prev.t >= 0 && t > prev.t) {
                f.v = imu_scale * (cameraCenter(T_cw) - cameraCenter(prev.T_cw)) / (t - prev.t);
            } else {
                f.v = prev.v;
            }
        }
        window.push_back(f);
    }

    void recordWin(int uid, int id, const cv::Point2f& n) {
        if (uid < 0) return;
        for (auto it = window.rbegin(); it != window.rend(); ++it) {
            if (it->uid == uid) {
                it->obs.push_back({id, n.x, n.y});
                return;
            }
        }
    }

    // Bundle adjustment of the last window_size keyframes (poses and map points, fixed
    // intrinsics, the two oldest poses fixed). The refined pose of `cur` replaces the PnP
    // one and the 3D points of `cur` are updated. If the adjustment fails the PnP pose stays.
    void windowAdjust(Frame& cur, FrameResult& r) {
        const std::size_t max_frames = static_cast<std::size_t>(std::max(opt.window_size, 3));
        while (window.size() > max_frames) window.pop_front();
        if (window.size() < 3 || window.back().uid != cur.uid) return;

        std::unordered_map<int, int> count;  // observations of each map point in the window
        for (const auto& f : window) {
            for (const auto& o : f.obs) ++count[o.id];
        }
        for (auto it = wlandmarks.begin(); it != wlandmarks.end();) {  // forget what left
            it = count.count(it->first) ? std::next(it) : wlandmarks.erase(it);
        }

        WindowInput in;
        in.focal = focal;
        in.num_fixed = 2;
        std::unordered_map<int, int> index;
        std::vector<int> ids;
        for (const auto& [id, c] : count) {
            const auto lm = wlandmarks.find(id);
            if (c < 2 || lm == wlandmarks.end()) continue;
            index[id] = static_cast<int>(in.points.size());
            in.points.push_back(lm->second);
            ids.push_back(id);
        }
        if (in.points.size() < 20) return;
        for (std::size_t k = 0; k < window.size(); ++k) {
            in.T_cw.push_back(window[k].T_cw);
            for (const auto& o : window[k].obs) {
                const auto it = index.find(o.id);
                if (it != index.end()) {
                    in.observations.push_back({static_cast<int>(k), it->second, o.x, o.y});
                }
            }
        }
        if (imu_ready && viSolve(cur, r, in, ids)) return;

        const WindowResult res = solveWindow(in);
        if (!res.ok || !(res.rmse_after < 5.0)) return;
        for (std::size_t k = 0; k < window.size(); ++k) window[k].T_cw = res.T_cw[k];
        for (std::size_t j = 0; j < ids.size(); ++j) wlandmarks[ids[j]] = res.points[j];
        char text[160];
        std::snprintf(text, sizeof text, "tracking (window BA: %d frames, %d pts, RMSE %.2f -> %.2f px)",
                      static_cast<int>(window.size()), static_cast<int>(ids.size()), res.rmse_before,
                      res.rmse_after);
        commitWindow(cur, r, text);
        if (opt.use_imu && !imu_ready) {
            if (!ext_ready) {
                collectRotationPair();
                estimateExtrinsicRotation(r);
            }
            if (ext_ready) tryInitImu(cur, r);
        }
    }

    // The refined pose of `cur` replaces the PnP one, its 3D points are updated.
    void commitWindow(Frame& cur, FrameResult& r, const char* status) {
        cur.T_cw = window.back().T_cw;
        pose_n1 = cur.T_cw.inv();
        for (std::size_t i = 0; i < cur.kp.size(); ++i) {
            if (cur.wid[i] < 0) continue;
            const auto it = wlandmarks.find(cur.wid[i]);
            if (it == wlandmarks.end()) continue;
            cur.pt3d[i] = it->second;
            cur.has3d[i] = 1;
        }
        if (r.status == "tracking") r.status = status;
    }

    // ------------------------------------------------ visual-inertial --
    void addImu(const ImuSample& s) {
        if (!imu_buf.empty() && s.t <= imu_buf.back().t) return;  // keep it sorted
        imu_buf.push_back(s);
        while (imu_buf.size() > 8000) imu_buf.pop_front();
    }

    bool windowHasTimes() const {
        for (const auto& f : window) {
            if (f.t < 0) return false;
        }
        return true;
    }

    // Scale, gravity, velocities and gyro bias of the window from the visual poses and the IMU.
    // ------------------------------------- unknown camera-IMU rotation --
    static Eigen::Matrix4d quatLeft(const Eigen::Quaterniond& q) {
        Eigen::Matrix4d m;
        const double w = q.w(), x = q.x(), y = q.y(), z = q.z();
        m << w, -x, -y, -z, x, w, -z, y, y, z, w, -x, z, -y, x, w;
        return m;
    }
    static Eigen::Matrix4d quatRight(const Eigen::Quaterniond& q) {
        Eigen::Matrix4d m;
        const double w = q.w(), x = q.x(), y = q.y(), z = q.z();
        m << w, -x, -y, -z, x, w, z, -y, y, -z, w, x, z, y, -x, w;
        return m;
    }
    static Eigen::Matrix3d rotationOf(const cv::Matx44d& T) {
        Eigen::Matrix3d R;
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) R(i, j) = T(i, j);
        }
        return R;
    }

    // Stores the relative rotation of the last two window keyframes seen by the camera (visual
    // poses) and by the gyroscope (integrated, bias ignored).
    void collectRotationPair() {
        if (window.size() < 2) return;
        const WinFrame& a = window[window.size() - 2];
        const WinFrame& b = window.back();
        if (b.uid == rot_pair_uid) return;
        rot_pair_uid = b.uid;
        if (a.t < 0 || b.t <= a.t) return;
        const Preintegration pre = preintegrate(imu_buf, a.t, b.t, Eigen::Vector3d::Zero(),
                                                Eigen::Vector3d::Zero(), imu_noise);
        if (!pre.valid) return;
        const Eigen::Matrix3d dRc = rotationOf(a.T_cw) * rotationOf(b.T_cw).transpose();
        rot_pairs.push_back({Eigen::Quaterniond(dRc).normalized(), Eigen::Quaterniond(pre.dR).normalized()});
        if (rot_pairs.size() > 300) rot_pairs.erase(rot_pairs.begin());
    }

    // R_cb dR_b = dR_c R_cb for every pair -> (R(q_b) - L(q_c)) q_cb = 0, robust re-weighting.
    void estimateExtrinsicRotation(FrameResult& r) {
        const int n = static_cast<int>(rot_pairs.size());
        char note[160];
        if (n < opt.ext_min_pairs) {
            std::snprintf(note, sizeof note, " [IMU-camera rotation: %d/%d keyframe pairs]", n, opt.ext_min_pairs);
            r.status += note;
            return;
        }
        Eigen::Quaterniond q = Eigen::Quaterniond::Identity();
        Eigen::Vector4d sv = Eigen::Vector4d::Zero();
        for (int iter = 0; iter < 4; ++iter) {
            Eigen::MatrixXd A(4 * n, 4);
            const Eigen::Matrix3d Rcb = q.toRotationMatrix();
            for (int i = 0; i < n; ++i) {
                double w = 1.0;
                if (iter > 0) {
                    const Eigen::Matrix3d e = (Rcb * rot_pairs[i].qb.toRotationMatrix() * Rcb.transpose()).transpose() *
                                              rot_pairs[i].qc.toRotationMatrix();
                    const double err = Eigen::AngleAxisd(e).angle();
                    w = err < 0.087 ? 1.0 : 0.087 / err;
                }
                A.block<4, 4>(4 * i, 0) = w * (quatRight(rot_pairs[i].qb) - quatLeft(rot_pairs[i].qc));
            }
            Eigen::JacobiSVD<Eigen::MatrixXd> svd(A, Eigen::ComputeFullV);
            const Eigen::Vector4d v = svd.matrixV().col(3);
            q = Eigen::Quaterniond(v(0), v(1), v(2), v(3)).normalized();
            sv = svd.singularValues();
        }
        if (sv(2) < opt.ext_min_sv) {  // not enough rotation excitation yet
            std::snprintf(note, sizeof note, " [IMU-camera rotation: %d pairs, excitation %.2f < %.2f, rotate the phone more]",
                          n, sv(2), opt.ext_min_sv);
            r.status += note;
            return;
        }
        std::vector<double> errs;
        const Eigen::Matrix3d Rcb = q.toRotationMatrix();
        for (const auto& p : rot_pairs) {
            const Eigen::Matrix3d e = (Rcb * p.qb.toRotationMatrix() * Rcb.transpose()).transpose() *
                                      p.qc.toRotationMatrix();
            errs.push_back(Eigen::AngleAxisd(e).angle());
        }
        std::nth_element(errs.begin(), errs.begin() + errs.size() / 2, errs.end());
        const double median_deg = errs[errs.size() / 2] * kRad2Deg;
        if (median_deg > 5.0) {  // inconsistent: wait for more data
            std::snprintf(note, sizeof note, " [IMU-camera rotation: %d pairs, residual %.1f deg > 5, inconsistent]",
                          n, median_deg);
            r.status += note;
            return;
        }
        imu_ext.R_cb = Rcb;
        imu_ext.t_cb = Eigen::Vector3d::Zero();
        ext_ready = true;
        char text[160];
        std::snprintf(text, sizeof text, " [IMU-camera rotation estimated from %d pairs, residual %.2f deg, sv %.2f]",
                      n, median_deg, sv(2));
        r.status += text;
    }

    // Scales the whole map (poses, points, history) by s, about the world origin.
    void rescaleMap(Frame& cur, double s) {
        auto scaleT = [s](cv::Matx44d& T) {
            T(0, 3) *= s;
            T(1, 3) *= s;
            T(2, 3) *= s;
        };
        for (auto& f : window) scaleT(f.T_cw);
        for (auto& [id, X] : wlandmarks) X *= s;
        scaleT(cur.T_cw);
        for (std::size_t i = 0; i < cur.pt3d.size(); ++i) {
            if (cur.has3d[i]) cur.pt3d[i] *= s;
        }
        if (prev_frame) {
            scaleT(prev_frame->T_cw);
            for (std::size_t i = 0; i < prev_frame->pt3d.size(); ++i) {
                if (prev_frame->has3d[i]) prev_frame->pt3d[i] *= s;
            }
        }
        for (auto& [id, tr] : tracks) scaleT(tr.T0);
        scaleT(last_T_cw);
        for (auto* p : {&pose_n1, &pose_n2}) {
            if (*p) {
                cv::Matx44d T = **p;
                scaleT(T);
                *p = T;
            }
        }
    }

    void tryInitImu(Frame& cur, FrameResult& r) {
        if (imu_buf.size() < 10 || window.size() < static_cast<std::size_t>(std::max(opt.window_size, 4)) ||
            !windowHasTimes()) {
            return;
        }
        ImuInitInput ii;
        ii.ext = imu_ext;
        ii.min_excitation = opt.imu_min_excitation;
        for (const auto& f : window) {
            ii.T_cw.push_back(f.T_cw);
            ii.t.push_back(f.t);
        }
        const ImuInitResult res = initializeImu(ii, imu_buf, imu_noise);
        char text[200];
        if (!res.ok) {
            std::snprintf(text, sizeof text, " [IMU init failed: %s]", res.message.c_str());
            r.status += text;
            return;
        }
        imu_scale = res.scale;
        if (opt.imu_metric) {
            rescaleMap(cur, res.scale);
            imu_scale = 1.0;
        }
        imu_gdir = res.gravity.normalized();
        for (std::size_t k = 0; k < window.size(); ++k) {
            window[k].v = res.velocity[k];
            window[k].bg = res.gyro_bias;
            window[k].ba = Eigen::Vector3d::Zero();
        }
        imu_ready = true;
        std::snprintf(text, sizeof text, " [IMU initialized: scale %.4f, |g| %.2f, gyro bias %.4f %.4f %.4f]",
                      res.scale, res.gravity.norm(), res.gyro_bias.x(), res.gyro_bias.y(),
                      res.gyro_bias.z());
        r.status += text;
    }

    // Visual-inertial window adjustment. Returns false (nothing applied) if it cannot run or
    // fails; the visual-only adjustment is then used.
    bool viSolve(Frame& cur, FrameResult& r, const WindowInput& in, const std::vector<int>& ids) {
        if (!windowHasTimes()) return false;
        ViWindowInput vin;
        vin.T_cw = in.T_cw;
        vin.points = in.points;
        vin.observations = in.observations;
        vin.focal = focal;
        vin.ext = imu_ext;
        vin.noise = imu_noise;
        vin.scale = imu_scale;
        vin.gravity_dir = imu_gdir;
        vin.num_fixed = 2;
        vin.fix_scale = opt.imu_metric;
        vin.prior_sigma_bg = opt.imu_prior_sigma_bg;
        vin.prior_sigma_ba = opt.imu_prior_sigma_ba;
        for (std::size_t k = 0; k < window.size(); ++k) {
            vin.v.push_back(window[k].v);
            vin.bg.push_back(window[k].bg);
            vin.ba.push_back(window[k].ba);
            if (k + 1 < window.size()) {
                const Preintegration pre = preintegrate(imu_buf, window[k].t, window[k + 1].t,
                                                        window[k].bg, window[k].ba, imu_noise);
                if (!pre.valid) return false;
                vin.pre.push_back(pre);
            }
        }
        const ViWindowResult res = solveViWindow(vin);
        if (!res.ok || !(res.rmse_after < 5.0) || !(res.scale > 0)) return false;
        for (std::size_t k = 0; k < window.size(); ++k) {
            window[k].T_cw = res.T_cw[k];
            window[k].v = res.v[k];
            window[k].bg = res.bg[k];
            window[k].ba = res.ba[k];
        }
        for (std::size_t j = 0; j < ids.size(); ++j) wlandmarks[ids[j]] = res.points[j];
        imu_scale = res.scale;
        imu_gdir = res.gravity_dir;
        char text[200];
        std::snprintf(text, sizeof text,
                      "tracking (VI window BA: %d frames, %d pts, RMSE %.2f -> %.2f px, IMU %.2f, scale %.4f)",
                      static_cast<int>(window.size()), static_cast<int>(ids.size()), res.rmse_before,
                      res.rmse_after, res.imu_rmse, res.scale);
        commitWindow(cur, r, text);
        return true;
    }

    // ------------------------------------------------ focal self-calibration --
    void recordObservation(int slot, int id, const cv::Point2f& p) {
        if (slot >= 0) ba_obs.push_back({slot, id, p.x, p.y});
    }

    void resetWindow() {
        ba_T.clear();
        ba_landmarks.clear();
        ba_obs.clear();
    }

    // fx = fy = f, principal point at the image centre, radial distortion k1, k2 only.
    void setIntrinsics(double f, double k1, double k2) {
        calib.fx = calib.fy = f;
        calib.cx = img_w / 2.0;
        calib.cy = img_h / 2.0;
        calib.dist = {k1, k2, 0, 0};
        calib.width = img_w;
        calib.height = img_h;
        focal = f;
        K = (cv::Mat_<double>(3, 3) << f, 0, calib.cx, 0, f, calib.cy, 0, 0, 1);
        distCoeffs = (cv::Mat_<double>(1, 4) << k1, k2, 0, 0);
    }

    // Bundle adjustment of the recorded window (poses, tie points, focal length). If it
    // succeeds the focal length is replaced and the odometry restarts: the trajectory
    // is reset and the initialization starts again.
    void selfCalibrate(FrameResult& r) {
        ba_recording = false;  // once per run (reset() re-arms it)
        BaInput in;
        in.T_cw = ba_T;
        in.points = ba_landmarks;
        in.observations = ba_obs;
        in.focal0 = focal;
        in.k1_0 = calib.dist[0];
        in.k2_0 = calib.dist[1];
        in.refine_distortion = opt.calib_distortion;
        in.cx = img_w / 2.0;
        in.cy = img_h / 2.0;
        const BaResult res = refineFocal(in);
        resetWindow();

        r.ba_rmse_before = res.rmse_before;
        r.ba_rmse_after = res.rmse_after;
        r.ba_num_points = res.num_points;
        char text[200];
        if (res.ok && res.rmse_after < 5.0) {
            std::snprintf(text, sizeof text,
                          "self-calibration: f %.1f -> %.1f px, k1 %.4f k2 %.4f (RMSE %.2f -> %.2f px, %d pts), restarting",
                          focal, res.focal, res.k1, res.k2, res.rmse_before, res.rmse_after,
                          res.num_points);
            setIntrinsics(res.focal, res.k1, res.k2);
            restart();
            r.calibration_updated = true;
        } else {
            std::snprintf(text, sizeof text, "self-calibration skipped: %s",
                          res.ok ? "reprojection error too large" : res.message.c_str());
        }
        r.status = text;
    }

    // Bundle adjustment of the recorded keyframes (see MonoOdometry::calibrate).
    CalibrationEstimate calibrateIntrinsics(bool apply) {
        CalibrationEstimate e;
        e.focal = focal;
        e.k1 = calib.dist[0];
        e.k2 = calib.dist[1];
        e.cx = img_w / 2.0;
        e.cy = img_h / 2.0;
        e.num_keyframes = static_cast<int>(ba_T.size());
        if (ba_T.size() < 8) {
            e.message = "too few keyframes (" + std::to_string(ba_T.size()) + ")";
            return e;
        }
        BaInput in;
        in.T_cw = ba_T;
        in.points = ba_landmarks;
        in.observations = ba_obs;
        in.focal0 = focal;
        in.k1_0 = calib.dist[0];
        in.k2_0 = calib.dist[1];
        in.refine_distortion = true;
        in.cx = e.cx;
        in.cy = e.cy;
        const BaResult res = refineFocal(in);
        e.num_points = res.num_points;
        e.num_observations = res.num_observations;
        e.iterations = res.iterations;
        e.rmse_before = res.rmse_before;
        e.rmse_after = res.rmse_after;
        e.message = res.message;
        if (res.ok && res.rmse_after < 5.0) {
            e.ok = true;
            e.focal = res.focal;
            e.k1 = res.k1;
            e.k2 = res.k2;
        } else if (res.ok) {
            e.message = "reprojection error too large";
        }
        if (e.ok && apply) {
            // Next round: new intrinsics, the tracking and the recording start again.
            setIntrinsics(e.focal, e.k1, e.k2);
            restart();
            resetWindow();
            ba_recording = true;
        }
        return e;
    }

    // Forget the map and the trajectory, keep the intrinsics.
    void restart() {
        initialized = false;
        ref_frame.reset();
        prev_frame.reset();
        last_T_cw = cv::Matx44d::eye();
        pose_n1 = pose_n2 = std::nullopt;
        kf_frame.reset();
        ref_age = 0;
        lost_frames = 0;
        clearWindowMap();
        kf.reset();
        kf_pose.reset();
    }

    void reset() {
        restart();
        resetWindow();
        ba_recording = opt.self_calibrate;
    }

    Calibration calib;
    OdometryOptions opt;
    double focal = 1.0;
    cv::Mat K, distCoeffs;
    cv::Ptr<cv::ORB> orb;
    std::unordered_map<int, Track> tracks;  // features waiting for a triangulation angle
    int next_tid = 0;
    cv::Ptr<cv::SIFT> sift;
    cv::Ptr<cv::BFMatcher> matcher, matcher_l2;

    bool initialized = false;
    std::unique_ptr<Frame> ref_frame;   // before initialization
    std::unique_ptr<Frame> prev_frame;  // last tracked frame, with 3D points
    int ref_age = 0;
    cv::Matx44d last_T_cw = cv::Matx44d::eye();
    std::optional<cv::Matx44d> pose_n1, pose_n2;  // T_world_cam of frames n-1, n-2
    std::unique_ptr<Frame> kf_frame;  // last keyframe (features only), reference of the gate
    int lost_frames = 0;
    int map_counter = 0;

    // Self-calibration window: poses of its frames, tie points and 2D observations.
    bool ba_recording = false;
    std::vector<cv::Matx44d> ba_T;
    std::vector<cv::Point3d> ba_landmarks;
    std::vector<BaObservation> ba_obs;
    int img_w = 0, img_h = 0;  // processed image size

    // Solver::WindowBa: the last keyframes with their observations, and the map points.
    std::deque<WinFrame> window;
    std::unordered_map<int, cv::Point3d> wlandmarks;
    int next_wid = 0, next_uid = 0;

    // IMU (visual-inertial window adjustment).
    std::deque<ImuSample> imu_buf;
    ImuExtrinsics imu_ext;
    bool ext_ready = true;  // false while the camera-IMU rotation is being estimated
    struct RotPair {
        Eigen::Quaterniond qc, qb;  // camera / gyro relative rotation between two keyframes
    };
    std::vector<RotPair> rot_pairs;
    int rot_pair_uid = -1;
    ImuNoise imu_noise;
    bool imu_ready = false;
    double imu_scale = 1.0;  // metric = imu_scale * map units
    Eigen::Vector3d imu_gdir = Eigen::Vector3d(0, 1, 0);

    // Kalman filter of the output pose.
    PoseFilter kf;
    int frame_index = 0;
    std::optional<cv::Matx44d> kf_pose;  // filtered T_world_cam, empty until the first map exists
};

MonoOdometry::MonoOdometry(const Calibration& calibration, const OdometryOptions& options)
    : impl_(std::make_unique<Impl>(calibration, options)) {}

MonoOdometry::~MonoOdometry() = default;

FrameResult MonoOdometry::process(const cv::Mat& gray, double timestamp,
                                  const ExternalFeatures* features) {
    return impl_->process(gray, timestamp, features);
}

void MonoOdometry::addImu(const ImuSample& sample) { impl_->addImu(sample); }

bool MonoOdometry::imuExtrinsics(cv::Matx44d& T_bc) const {
    if (!impl_->opt.use_imu || !impl_->ext_ready) return false;
    const Eigen::Matrix3d R_bc = impl_->imu_ext.R_cb.transpose();
    const Eigen::Vector3d t_bc = -R_bc * impl_->imu_ext.t_cb;
    T_bc = cv::Matx44d::eye();
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) T_bc(i, j) = R_bc(i, j);
        T_bc(i, 3) = t_bc(i);
    }
    return true;
}

void MonoOdometry::reset() { impl_->reset(); }

CalibrationEstimate MonoOdometry::calibrate(bool apply) { return impl_->calibrateIntrinsics(apply); }

}  // namespace cslam
