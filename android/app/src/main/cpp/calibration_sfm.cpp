#include "calibration_sfm.h"

#include "focal_calibration.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <mutex>
#include <numeric>

#include <PoseLib/poselib.h>
#include <opencv2/calib3d.hpp>
#include <opencv2/features2d.hpp>

namespace cslam {

namespace {
constexpr double kPi = 3.14159265358979323846;
}

struct CalibrationSfm::Impl {
    struct Img {
        std::vector<cv::Point2f> pts;  // raw pixels
        cv::Mat desc;
        std::vector<cv::Point2f> norm;  // undistorted normalized coordinates (current intrinsics)
    };
    struct Pair {
        int i = 0, j = 0;
        std::vector<cv::Vec2i> m;  // (keypoint in i, keypoint in j), verified
        double median_disp = 0;    // px
    };
    struct Track {
        std::vector<cv::Vec2i> obs;  // (image, keypoint)
    };
    struct Intr {
        double f = 0, k1 = 0, k2 = 0, cx = 0, cy = 0;
    };
    struct Recon {
        std::vector<char> reg;
        std::vector<cv::Matx44d> T;  // world -> camera
        std::vector<cv::Point3d> X;  // per track
        std::vector<char> hasX;
        int registered = 0;
    };

    explicit Impl(const SfmCalibrationOptions& o) : opt(o) {}

    void setProgress(const std::string& s) {
        std::lock_guard<std::mutex> lock(mtx);
        prog = s;
    }

    // ------------------------------------------------------------------ features --
    void addOrb(const cv::Mat& gray, int n, bool use_sift) {
        std::vector<cv::KeyPoint> kp;
        Img im;
        if (use_sift) {
            cv::SIFT::create(n)->detectAndCompute(gray, cv::noArray(), kp, im.desc);
        } else {
            cv::ORB::create(n, 1.2f, 8, 31, 0, 2, cv::ORB::HARRIS_SCORE, 31, 7)
                ->detectAndCompute(gray, cv::noArray(), kp, im.desc);
        }
        im.pts.reserve(kp.size());
        for (const auto& k : kp) im.pts.push_back(k.pt);
        images.push_back(std::move(im));
    }

    void addFeatures(const std::vector<cv::Point2f>& pts, const cv::Mat& desc) {
        Img im;
        im.pts = pts;
        im.desc = desc.clone();
        images.push_back(std::move(im));
    }

    void computeNorm(const Intr& in) {
        const cv::Mat K = (cv::Mat_<double>(3, 3) << in.f, 0, in.cx, 0, in.f, in.cy, 0, 0, 1);
        const cv::Mat dist = (cv::Mat_<double>(1, 4) << in.k1, in.k2, 0, 0);
        for (auto& im : images) {
            im.norm.clear();
            if (!im.pts.empty()) cv::undistortPoints(im.pts, im.norm, K, dist);
        }
    }

    // ------------------------------------------------------------------- matching --
    std::vector<cv::Vec2i> matchRaw(const Img& a, const Img& b) const {
        std::vector<cv::Vec2i> out;
        if (a.desc.rows < 2 || b.desc.rows < 2 || a.desc.type() != b.desc.type()) return out;
        const bool is_float = a.desc.type() == CV_32F;
        const cv::Ptr<cv::BFMatcher> bf =
            cv::BFMatcher::create(is_float ? cv::NORM_L2 : cv::NORM_HAMMING, false);
        const float ratio = is_float ? opt.match_ratio_float : opt.match_ratio_binary;
        std::vector<std::vector<cv::DMatch>> ab, ba;
        bf->knnMatch(a.desc, b.desc, ab, 2);
        bf->knnMatch(b.desc, a.desc, ba, 1);
        for (const auto& m : ab) {
            if (m.size() < 2 || m[0].distance >= ratio * m[1].distance) continue;
            const auto& back = ba[static_cast<std::size_t>(m[0].trainIdx)];
            if (back.empty() || back[0].trainIdx != m[0].queryIdx) continue;
            out.emplace_back(m[0].queryIdx, m[0].trainIdx);
        }
        return out;
    }

    // Keeps the matches that agree with an essential matrix.
    bool verify(Pair& p, double f) {
        if (p.m.size() < 15) return false;
        std::vector<cv::Point2f> pa, pb;
        for (const auto& m : p.m) {
            pa.push_back(images[static_cast<std::size_t>(p.i)].norm[static_cast<std::size_t>(m[0])]);
            pb.push_back(images[static_cast<std::size_t>(p.j)].norm[static_cast<std::size_t>(m[1])]);
        }
        cv::Mat mask;
        cv::Mat E = cv::findEssentialMat(pa, pb, 1.0, cv::Point2d(0, 0), cv::RANSAC, 0.999,
                                         opt.verify_px / f, mask);
        if (E.empty() || mask.rows != static_cast<int>(p.m.size())) return false;
        std::vector<cv::Vec2i> kept;
        std::vector<double> disp;
        for (std::size_t k = 0; k < p.m.size(); ++k) {
            if (!mask.at<uchar>(static_cast<int>(k))) continue;
            kept.push_back(p.m[k]);
            const cv::Point2f& u = images[static_cast<std::size_t>(p.i)].pts[static_cast<std::size_t>(p.m[k][0])];
            const cv::Point2f& v = images[static_cast<std::size_t>(p.j)].pts[static_cast<std::size_t>(p.m[k][1])];
            disp.push_back(std::hypot(u.x - v.x, u.y - v.y));
        }
        if (static_cast<int>(kept.size()) < opt.min_pair_inliers) return false;
        std::nth_element(disp.begin(), disp.begin() + disp.size() / 2, disp.end());
        p.median_disp = disp[disp.size() / 2];
        p.m = std::move(kept);
        return true;
    }

    // ---------------------------------------------------------------------- tracks --
    int findRoot(std::vector<int>& parent, int x) const {
        while (parent[static_cast<std::size_t>(x)] != x) {
            parent[static_cast<std::size_t>(x)] = parent[static_cast<std::size_t>(parent[static_cast<std::size_t>(x)])];
            x = parent[static_cast<std::size_t>(x)];
        }
        return x;
    }

    void buildTracks() {
        std::vector<int> base(images.size() + 1, 0);
        for (std::size_t i = 0; i < images.size(); ++i) base[i + 1] = base[i] + static_cast<int>(images[i].pts.size());
        const int total = base.back();
        std::vector<int> parent(static_cast<std::size_t>(total));
        std::iota(parent.begin(), parent.end(), 0);
        for (const auto& p : pairs) {
            for (const auto& m : p.m) {
                const int a = findRoot(parent, base[static_cast<std::size_t>(p.i)] + m[0]);
                const int b = findRoot(parent, base[static_cast<std::size_t>(p.j)] + m[1]);
                if (a != b) parent[static_cast<std::size_t>(a)] = b;
            }
        }
        std::map<int, std::vector<int>> groups;
        for (int n = 0; n < total; ++n) groups[findRoot(parent, n)].push_back(n);
        tracks.clear();
        track_of.assign(images.size(), {});
        for (std::size_t i = 0; i < images.size(); ++i) track_of[i].assign(images[i].pts.size(), -1);
        for (const auto& [root, nodes] : groups) {
            if (nodes.size() < 2) continue;
            Track t;
            std::vector<char> seen(images.size(), 0);
            bool ok = true;
            for (int n : nodes) {
                const int img = static_cast<int>(std::upper_bound(base.begin(), base.end(), n) - base.begin()) - 1;
                if (seen[static_cast<std::size_t>(img)]) {  // two keypoints of one image: inconsistent
                    ok = false;
                    break;
                }
                seen[static_cast<std::size_t>(img)] = 1;
                t.obs.emplace_back(img, n - base[static_cast<std::size_t>(img)]);
            }
            if (!ok) continue;
            const int id = static_cast<int>(tracks.size());
            for (const auto& o : t.obs) track_of[static_cast<std::size_t>(o[0])][static_cast<std::size_t>(o[1])] = id;
            tracks.push_back(std::move(t));
        }
    }

    // -------------------------------------------------------------- reconstruction --
    // Multi-view DLT triangulation of a track from its registered observations.
    bool triangulate(const Track& t, const Recon& rc, const Intr& in, cv::Point3d& out) const {
        std::vector<int> use;
        for (std::size_t k = 0; k < t.obs.size(); ++k) {
            if (rc.reg[static_cast<std::size_t>(t.obs[k][0])]) use.push_back(static_cast<int>(k));
        }
        if (use.size() < 2) return false;
        cv::Mat A(static_cast<int>(2 * use.size()), 4, CV_64F);
        for (std::size_t r = 0; r < use.size(); ++r) {
            const cv::Vec2i& o = t.obs[static_cast<std::size_t>(use[r])];
            const cv::Point2f& x = images[static_cast<std::size_t>(o[0])].norm[static_cast<std::size_t>(o[1])];
            const cv::Matx44d& T = rc.T[static_cast<std::size_t>(o[0])];
            for (int c = 0; c < 4; ++c) {
                A.at<double>(static_cast<int>(2 * r), c) = x.x * T(2, c) - T(0, c);
                A.at<double>(static_cast<int>(2 * r + 1), c) = x.y * T(2, c) - T(1, c);
            }
        }
        cv::Mat w, u, vt;
        cv::SVD::compute(A, w, u, vt);
        const double* h = vt.ptr<double>(3);
        if (std::abs(h[3]) < 1e-12) return false;
        const cv::Vec3d X(h[0] / h[3], h[1] / h[3], h[2] / h[3]);
        cv::Vec3d ray0;
        double max_angle = 0;
        for (std::size_t r = 0; r < use.size(); ++r) {
            const cv::Vec2i& o = t.obs[static_cast<std::size_t>(use[r])];
            const cv::Point2f& x = images[static_cast<std::size_t>(o[0])].norm[static_cast<std::size_t>(o[1])];
            const cv::Matx44d& T = rc.T[static_cast<std::size_t>(o[0])];
            const cv::Matx33d R = T.get_minor<3, 3>(0, 0);
            const cv::Vec3d tr(T(0, 3), T(1, 3), T(2, 3));
            const cv::Vec3d p = R * X + tr;
            if (p[2] <= 1e-9) return false;
            if (std::hypot(p[0] / p[2] - x.x, p[1] / p[2] - x.y) * in.f > 4.0) return false;
            const cv::Vec3d ray = X + R.t() * tr;  // X - camera centre
            if (r == 0) {
                ray0 = ray;
            } else {
                const double c = ray0.dot(ray) / (cv::norm(ray0) * cv::norm(ray) + 1e-18);
                max_angle = std::max(max_angle, std::acos(std::clamp(c, -1.0, 1.0)) * 180.0 / kPi);
            }
        }
        if (max_angle < 1.0) return false;
        out = cv::Point3d(X[0], X[1], X[2]);
        return true;
    }

    void triangulateAll(Recon& rc, const Intr& in) const {
        for (std::size_t t = 0; t < tracks.size(); ++t) {
            if (rc.hasX[t]) continue;
            cv::Point3d X;
            if (triangulate(tracks[t], rc, in, X)) {
                rc.X[t] = X;
                rc.hasX[t] = 1;
            }
        }
    }

    bool initPair(Recon& rc, const Intr& in, const Pair& p) const {
        std::vector<cv::Point2f> pa, pb;
        for (const auto& m : p.m) {
            pa.push_back(images[static_cast<std::size_t>(p.i)].norm[static_cast<std::size_t>(m[0])]);
            pb.push_back(images[static_cast<std::size_t>(p.j)].norm[static_cast<std::size_t>(m[1])]);
        }
        cv::Mat mask;
        const cv::Mat E = cv::findEssentialMat(pa, pb, 1.0, cv::Point2d(0, 0), cv::RANSAC, 0.999,
                                               opt.verify_px / in.f, mask);
        if (E.empty() || E.rows != 3) return false;
        cv::Mat R, t;
        const int n = cv::recoverPose(E, pa, pb, R, t, 1.0, cv::Point2d(0, 0), mask);
        if (n < 30) return false;
        rc.reg.assign(images.size(), 0);
        rc.T.assign(images.size(), cv::Matx44d::eye());
        rc.X.assign(tracks.size(), cv::Point3d());
        rc.hasX.assign(tracks.size(), 0);
        cv::Matx44d T1 = cv::Matx44d::eye();
        for (int a = 0; a < 3; ++a) {
            for (int b = 0; b < 3; ++b) T1(a, b) = R.at<double>(a, b);
            T1(a, 3) = t.at<double>(a);
        }
        rc.T[static_cast<std::size_t>(p.i)] = cv::Matx44d::eye();
        rc.T[static_cast<std::size_t>(p.j)] = T1;
        rc.reg[static_cast<std::size_t>(p.i)] = rc.reg[static_cast<std::size_t>(p.j)] = 1;
        rc.registered = 2;
        triangulateAll(rc, in);
        int count = 0;
        for (char h : rc.hasX) count += h;
        return count >= 30;
    }

    // Registers the image with the most 2D-3D correspondences until none can be added.
    void registerImages(Recon& rc, const Intr& in) const {
        std::vector<char> failed(images.size(), 0);
        while (true) {
            int best = -1, best_count = 0;
            for (std::size_t u = 0; u < images.size(); ++u) {
                if (rc.reg[u] || failed[u]) continue;
                int count = 0;
                for (int tid : track_of[u]) {
                    if (tid >= 0 && rc.hasX[static_cast<std::size_t>(tid)]) ++count;
                }
                if (count > best_count) {
                    best_count = count;
                    best = static_cast<int>(u);
                }
            }
            if (best < 0 || best_count < 12) return;
            const std::size_t u = static_cast<std::size_t>(best);
            std::vector<poselib::Point2D> p2;
            std::vector<poselib::Point3D> p3;
            for (std::size_t k = 0; k < images[u].pts.size(); ++k) {
                const int tid = track_of[u][k];
                if (tid < 0 || !rc.hasX[static_cast<std::size_t>(tid)]) continue;
                p2.emplace_back(images[u].pts[k].x, images[u].pts[k].y);
                const cv::Point3d& X = rc.X[static_cast<std::size_t>(tid)];
                p3.emplace_back(X.x, X.y, X.z);
            }
            const poselib::Camera camera("OPENCV", {in.f, in.f, in.cx, in.cy, in.k1, in.k2, 0.0, 0.0},
                                         opt.image_width, opt.image_height);
            poselib::RansacOptions ransac;
            ransac.max_reproj_error = 4.0;
            poselib::BundleOptions bundle;
            poselib::CameraPose pose;
            std::vector<char> inliers;
            const poselib::RansacStats stats =
                poselib::estimate_absolute_pose(p2, p3, camera, ransac, bundle, &pose, &inliers);
            if (stats.num_inliers < 12) {
                failed[u] = 1;
                continue;
            }
            const Eigen::Matrix3d R = pose.R();
            cv::Matx44d T = cv::Matx44d::eye();
            for (int a = 0; a < 3; ++a) {
                for (int b = 0; b < 3; ++b) T(a, b) = R(a, b);
                T(a, 3) = pose.t(a);
            }
            rc.T[u] = T;
            rc.reg[u] = 1;
            ++rc.registered;
            triangulateAll(rc, in);
        }
    }

    // One reconstruction + adjustment with the intrinsics `in`.
    bool reconstructAndAdjust(const Intr& in, Recon& rc, BaResult& ba) {
        // Pair candidates, best first: many verified matches and a visible baseline.
        std::vector<std::size_t> order(pairs.size());
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
            const double sa = pairs[a].m.size() * std::min(pairs[a].median_disp, 100.0);
            const double sb = pairs[b].m.size() * std::min(pairs[b].median_disp, 100.0);
            return sa > sb;
        });
        bool ok = false;
        for (std::size_t k = 0; k < std::min<std::size_t>(order.size(), 8) && !ok; ++k) {
            Recon trial;
            if (!initPair(trial, in, pairs[order[k]])) continue;
            registerImages(trial, in);
            if (trial.registered >= std::max(4, static_cast<int>(images.size()) / 2)) {
                rc = std::move(trial);
                ok = true;
            }
        }
        if (!ok) return false;

        // Bundle adjustment of the registered images with the intrinsics refined.
        std::vector<int> frame_of(images.size(), -1);
        BaInput bin;
        for (std::size_t u = 0; u < images.size(); ++u) {
            if (!rc.reg[u]) continue;
            frame_of[u] = static_cast<int>(bin.T_cw.size());
            bin.T_cw.push_back(rc.T[u]);
        }
        for (std::size_t t = 0; t < tracks.size(); ++t) {
            if (!rc.hasX[t]) continue;
            // Observations that are consistent with the current poses: the point in front of the
            // camera and a reprojection error below 8 px (a wrong match in a late image would
            // otherwise ruin the adjustment). A track needs two of them.
            std::vector<BaObservation> valid;
            for (const auto& o : tracks[t].obs) {
                const int fr = frame_of[static_cast<std::size_t>(o[0])];
                if (fr < 0) continue;
                const cv::Matx44d& T = rc.T[static_cast<std::size_t>(o[0])];
                const cv::Matx33d R = T.get_minor<3, 3>(0, 0);
                const cv::Vec3d p = R * cv::Vec3d(rc.X[t].x, rc.X[t].y, rc.X[t].z) + cv::Vec3d(T(0, 3), T(1, 3), T(2, 3));
                if (p[2] <= 1e-6) continue;
                const cv::Point2f& xn = images[static_cast<std::size_t>(o[0])].norm[static_cast<std::size_t>(o[1])];
                if (std::hypot(p[0] / p[2] - xn.x, p[1] / p[2] - xn.y) * in.f > 8.0) continue;
                const cv::Point2f& px = images[static_cast<std::size_t>(o[0])].pts[static_cast<std::size_t>(o[1])];
                valid.push_back({fr, 0, px.x, px.y});
            }
            if (valid.size() < 2) continue;
            const int pid = static_cast<int>(bin.points.size());
            bin.points.push_back(rc.X[t]);
            for (auto& v : valid) {
                v.point = pid;
                bin.observations.push_back(v);
            }
        }
        bin.focal0 = in.f;
        bin.k1_0 = in.k1;
        bin.k2_0 = in.k2;
        bin.refine_distortion = !opt.fix_intrinsics;
        bin.refine_focal = !opt.fix_intrinsics;
        bin.cx = in.cx;
        bin.cy = in.cy;
        ba = refineFocal(bin);
        return ba.ok;
    }

    SfmCalibrationResult run() {
        SfmCalibrationResult res;
        res.num_images = static_cast<int>(images.size());
        if (images.size() < 4) {
            res.message = "need at least 4 images";
            return res;
        }
        Intr cur;
        cur.f = opt.focal0;
        cur.k1 = opt.k1_0;
        cur.k2 = opt.k2_0;
        cur.cx = opt.image_width / 2.0;
        cur.cy = opt.image_height / 2.0;
        res.focal = cur.f;
        res.k1 = cur.k1;
        res.k2 = cur.k2;
        res.cx = cur.cx;
        res.cy = cur.cy;

        // 1. exhaustive matching, all pairs, verified with the starting intrinsics
        computeNorm(cur);
        const int n = static_cast<int>(images.size());
        const int total_pairs = n * (n - 1) / 2;
        res.num_pairs = total_pairs;
        int done = 0;
        pairs.clear();
        for (int i = 0; i < n; ++i) {
            for (int j = i + 1; j < n; ++j) {
                ++done;
                setProgress("Matching all image pairs: " + std::to_string(done) + "/" + std::to_string(total_pairs));
                Pair p;
                p.i = i;
                p.j = j;
                p.m = matchRaw(images[static_cast<std::size_t>(i)], images[static_cast<std::size_t>(j)]);
                if (verify(p, cur.f)) pairs.push_back(std::move(p));
            }
        }
        res.num_verified_pairs = static_cast<int>(pairs.size());
        if (pairs.empty()) {
            res.message = "no image pair could be matched (too little overlap or texture)";
            return res;
        }

        // 2. tracks over all the pairs
        setProgress("Building feature tracks");
        buildTracks();
        res.num_tracks = static_cast<int>(tracks.size());

        // 3. rounds of reconstruction + bundle adjustment
        std::string log;
        for (int round = 1; round <= opt.rounds; ++round) {
            setProgress("Round " + std::to_string(round) + "/" + std::to_string(opt.rounds) +
                        ": reconstruction and bundle adjustment");
            computeNorm(cur);
            Recon rc;
            BaResult ba;
            if (!reconstructAndAdjust(cur, rc, ba)) {
                if (round == 1) {
                    res.message = ba.message.empty() ? "reconstruction failed (not enough overlap between the images)"
                                                     : ba.message;
                    return res;
                }
                break;  // keep the result of the previous round
            }
            char buf[200];
            std::snprintf(buf, sizeof buf, "[round %d: f %.1f k1 %.4f k2 %.4f, RMSE %.2f -> %.2f px, %d images, %d points] ",
                          round, ba.focal, ba.k1, ba.k2, ba.rmse_before, ba.rmse_after, rc.registered,
                          ba.num_points);
            log += buf;
            // A round that does not improve (or diverges) is dropped, the previous result stays.
            if (!(ba.rmse_after < 5.0) || !(ba.rmse_after <= ba.rmse_before)) {
                log += "(rejected) ";
                if (round == 1) {
                    res.message = log;
                    return res;
                }
                break;
            }
            if (round == 1) res.rmse_before = ba.rmse_before;
            res.rmse_after = ba.rmse_after;
            res.num_registered = rc.registered;
            res.num_points = ba.num_points;
            res.num_observations = ba.num_observations;
            res.rounds_done = round;
            const double change = std::abs(ba.focal - cur.f) / cur.f;
            cur.f = ba.focal;
            cur.k1 = ba.k1;
            cur.k2 = ba.k2;
            res.focal = cur.f;
            res.k1 = cur.k1;
            res.k2 = cur.k2;
            if (round >= 2 && change < 0.002) break;
        }
        res.ok = res.rounds_done > 0 && res.rmse_after < 5.0;
        res.message = log;
        if (!res.ok) res.message += "reprojection error too large";
        return res;
    }

    SfmCalibrationOptions opt;
    std::vector<Img> images;
    std::vector<Pair> pairs;
    std::vector<Track> tracks;
    std::vector<std::vector<int>> track_of;  // [image][keypoint] -> track id or -1
    mutable std::mutex mtx;
    std::string prog;
};

CalibrationSfm::CalibrationSfm(const SfmCalibrationOptions& options) : impl_(std::make_unique<Impl>(options)) {}
CalibrationSfm::~CalibrationSfm() = default;
void CalibrationSfm::addImageOrb(const cv::Mat& gray, int n, bool sift) {
    impl_->addOrb(gray, n, sift);
}
void CalibrationSfm::addImageFeatures(const std::vector<cv::Point2f>& pts, const cv::Mat& desc) {
    impl_->addFeatures(pts, desc);
}
SfmCalibrationResult CalibrationSfm::run() { return impl_->run(); }
std::string CalibrationSfm::progress() const {
    std::lock_guard<std::mutex> lock(impl_->mtx);
    return impl_->prog;
}

}  // namespace cslam
