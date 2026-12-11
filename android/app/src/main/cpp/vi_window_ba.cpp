#include "vi_window_ba.h"

#include <array>
#include <cmath>
#include <memory>

#include <ceres/ceres.h>
#include <ceres/rotation.h>
#include <opencv2/calib3d.hpp>

namespace cslam {

namespace {

// Visual residual, same as window_ba.cpp: pose = [angle-axis, t] world -> camera.
struct VisualError {
    VisualError(double x, double y, double focal) : x_(x), y_(y), f_(focal) {}

    template <typename T>
    bool operator()(const T* pose, const T* point, T* residual) const {
        T p[3];
        ceres::AngleAxisRotatePoint(pose, point, p);
        p[0] += pose[3];
        p[1] += pose[4];
        p[2] += pose[5];
        T z = p[2];
        if (z < T(1e-6)) z = T(1e-6);
        residual[0] = T(f_) * (p[0] / z - T(x_));
        residual[1] = T(f_) * (p[1] / z - T(y_));
        return true;
    }

    double x_, y_, f_;
};

// IMU preintegration factor between keyframes i and j. Parameters: pose_i (6), velocity_i (3),
// bias_i (6: gyro, accel), pose_j (6), velocity_j (3), scale (1), gravity direction (3).
struct ImuFactor {
    ImuFactor(const Preintegration& p, const ImuExtrinsics& e, double g_norm)
        : dR_(p.dR), dv_(p.dv), dp_(p.dp), Jr_bg_(p.J_R_bg), Jv_bg_(p.J_v_bg), Jv_ba_(p.J_v_ba),
          Jp_bg_(p.J_p_bg), Jp_ba_(p.J_p_ba), bg0_(p.bg), ba0_(p.ba), dt_(p.dt), R_cb_(e.R_cb),
          t_cb_(e.t_cb), g_norm_(g_norm) {
        Eigen::LLT<Eigen::Matrix<double, 9, 9>> llt(p.cov.inverse());
        W_ = llt.matrixU();  // W^T W = cov^-1
    }

    template <typename T>
    void bodyPose(const T* pose, const T& s, Eigen::Matrix<T, 3, 3>& R_wb,
                  Eigen::Matrix<T, 3, 1>& P) const {
        T arr[9];
        ceres::AngleAxisToRotationMatrix(pose, arr);
        const Eigen::Map<const Eigen::Matrix<T, 3, 3>> R_cw(arr);
        const Eigen::Matrix<T, 3, 3> R_wc = R_cw.transpose();
        const Eigen::Matrix<T, 3, 1> t(pose[3], pose[4], pose[5]);
        const Eigen::Matrix<T, 3, 1> p_wc = -(R_wc * t);
        R_wb = R_wc * R_cb_.template cast<T>();
        P = s * p_wc + R_wc * t_cb_.template cast<T>();
    }

    template <typename T>
    bool operator()(const T* pose_i, const T* vel_i, const T* bias_i, const T* pose_j,
                    const T* vel_j, const T* scale, const T* gdir, T* res) const {
        using V3 = Eigen::Matrix<T, 3, 1>;
        using M3 = Eigen::Matrix<T, 3, 3>;
        M3 Ri, Rj;
        V3 Pi, Pj;
        bodyPose(pose_i, scale[0], Ri, Pi);
        bodyPose(pose_j, scale[0], Rj, Pj);
        const V3 vi(vel_i[0], vel_i[1], vel_i[2]), vj(vel_j[0], vel_j[1], vel_j[2]);
        const V3 dbg(bias_i[0] - T(bg0_(0)), bias_i[1] - T(bg0_(1)), bias_i[2] - T(bg0_(2)));
        const V3 dba(bias_i[3] - T(ba0_(0)), bias_i[4] - T(ba0_(1)), bias_i[5] - T(ba0_(2)));
        const V3 g = T(g_norm_) * V3(gdir[0], gdir[1], gdir[2]);

        const V3 phi = Jr_bg_.template cast<T>() * dbg;
        T dRb[9];
        ceres::AngleAxisToRotationMatrix(phi.data(), dRb);
        const M3 dR_corr = dR_.template cast<T>() * Eigen::Map<const M3>(dRb);
        const V3 dv_corr = dv_.template cast<T>() + Jv_bg_.template cast<T>() * dbg +
                           Jv_ba_.template cast<T>() * dba;
        const V3 dp_corr = dp_.template cast<T>() + Jp_bg_.template cast<T>() * dbg +
                           Jp_ba_.template cast<T>() * dba;

        const M3 E = dR_corr.transpose() * Ri.transpose() * Rj;
        T Earr[9];
        Eigen::Map<M3> Emap(Earr);
        Emap = E;
        T rot[3];
        ceres::RotationMatrixToAngleAxis(Earr, rot);
        const V3 r_v = Ri.transpose() * (vj - vi - g * T(dt_)) - dv_corr;
        const V3 r_p = Ri.transpose() * (Pj - Pi - vi * T(dt_) - g * T(0.5 * dt_ * dt_)) - dp_corr;
        Eigen::Matrix<T, 9, 1> r;
        r << rot[0], rot[1], rot[2], r_v(0), r_v(1), r_v(2), r_p(0), r_p(1), r_p(2);
        Eigen::Map<Eigen::Matrix<T, 9, 1>> out(res);
        out = W_.template cast<T>() * r;
        return true;
    }

    Eigen::Matrix3d dR_;
    Eigen::Vector3d dv_, dp_;
    Eigen::Matrix3d Jr_bg_, Jv_bg_, Jv_ba_, Jp_bg_, Jp_ba_;
    Eigen::Vector3d bg0_, ba0_;
    double dt_;
    Eigen::Matrix3d R_cb_;
    Eigen::Vector3d t_cb_;
    double g_norm_;
    Eigen::Matrix<double, 9, 9> W_;
};

// Bias random walk between consecutive keyframes.
struct BiasWalk {
    BiasWalk(double wg, double wa) : wg_(wg), wa_(wa) {}
    template <typename T>
    bool operator()(const T* bi, const T* bj, T* res) const {
        for (int k = 0; k < 3; ++k) res[k] = (bj[k] - bi[k]) * T(wg_);
        for (int k = 3; k < 6; ++k) res[k] = (bj[k] - bi[k]) * T(wa_);
        return true;
    }
    double wg_, wa_;
};

// Weak prior on the biases of the oldest keyframe.
struct BiasPrior {
    BiasPrior(const std::array<double, 6>& b0, double wg, double wa) : b0_(b0), wg_(wg), wa_(wa) {}
    template <typename T>
    bool operator()(const T* b, T* res) const {
        for (int k = 0; k < 3; ++k) res[k] = (b[k] - T(b0_[k])) * T(wg_);
        for (int k = 3; k < 6; ++k) res[k] = (b[k] - T(b0_[k])) * T(wa_);
        return true;
    }
    std::array<double, 6> b0_;
    double wg_, wa_;
};

double visualRmse(const ViWindowInput& in, const std::vector<std::array<double, 6>>& poses,
                  const std::vector<std::array<double, 3>>& pts) {
    double sum = 0;
    for (const auto& o : in.observations) {
        const auto& pose = poses[o.frame];
        double p[3];
        ceres::AngleAxisRotatePoint(pose.data(), pts[o.point].data(), p);
        p[0] += pose[3];
        p[1] += pose[4];
        const double z = std::max(p[2] + pose[5], 1e-6);
        const double dx = in.focal * (p[0] / z - o.x), dy = in.focal * (p[1] / z - o.y);
        sum += dx * dx + dy * dy;
    }
    return in.observations.empty() ? 0.0 : std::sqrt(sum / (2.0 * in.observations.size()));
}

}  // namespace

ViWindowResult solveViWindow(const ViWindowInput& in) {
    ViWindowResult res;
    const std::size_t n = in.T_cw.size();
    if (n < 3 || in.pre.size() != n - 1 || in.v.size() != n || in.bg.size() != n ||
        in.ba.size() != n || in.observations.empty()) {
        return res;
    }

    std::vector<std::array<double, 6>> poses(n);
    std::vector<std::array<double, 3>> vel(n);
    std::vector<std::array<double, 6>> bias(n);
    for (std::size_t k = 0; k < n; ++k) {
        const cv::Matx33d R = in.T_cw[k].get_minor<3, 3>(0, 0);
        cv::Vec3d rvec;
        cv::Rodrigues(R, rvec);
        poses[k] = {rvec[0], rvec[1], rvec[2], in.T_cw[k](0, 3), in.T_cw[k](1, 3), in.T_cw[k](2, 3)};
        vel[k] = {in.v[k].x(), in.v[k].y(), in.v[k].z()};
        bias[k] = {in.bg[k].x(), in.bg[k].y(), in.bg[k].z(), in.ba[k].x(), in.ba[k].y(), in.ba[k].z()};
    }
    std::vector<std::array<double, 3>> pts(in.points.size());
    for (std::size_t i = 0; i < pts.size(); ++i) {
        pts[i] = {in.points[i].x, in.points[i].y, in.points[i].z};
    }
    double scale = in.scale;
    Eigen::Vector3d gd = in.gravity_dir.normalized();
    double gdir[3] = {gd.x(), gd.y(), gd.z()};
    res.rmse_before = visualRmse(in, poses, pts);

    ceres::Problem problem;
    for (const auto& o : in.observations) {
        problem.AddResidualBlock(
            new ceres::AutoDiffCostFunction<VisualError, 2, 6, 3>(new VisualError(o.x, o.y, in.focal)),
            new ceres::HuberLoss(in.huber_px), poses[o.frame].data(), pts[o.point].data());
    }
    std::vector<ImuFactor> factors;
    factors.reserve(n - 1);
    for (std::size_t k = 0; k + 1 < n; ++k) {
        factors.emplace_back(in.pre[k], in.ext, in.gravity_norm);
        problem.AddResidualBlock(
            new ceres::AutoDiffCostFunction<ImuFactor, 9, 6, 3, 6, 6, 3, 1, 3>(
                new ImuFactor(factors.back())),
            nullptr, poses[k].data(), vel[k].data(), bias[k].data(), poses[k + 1].data(),
            vel[k + 1].data(), &scale, gdir);
        const double dt = std::max(in.pre[k].dt, 1e-3);
        const double wg = 1.0 / (in.noise.gyro_walk * std::sqrt(dt));
        const double wa = 1.0 / (in.noise.acc_walk * std::sqrt(dt));
        problem.AddResidualBlock(new ceres::AutoDiffCostFunction<BiasWalk, 6, 6, 6>(new BiasWalk(wg, wa)),
                                 nullptr, bias[k].data(), bias[k + 1].data());
    }
    problem.AddResidualBlock(new ceres::AutoDiffCostFunction<BiasPrior, 6, 6>(
                                 new BiasPrior(bias[0], 1.0 / in.prior_sigma_bg, 1.0 / in.prior_sigma_ba)),
                             nullptr, bias[0].data());
    const int fixed = std::min<int>(in.num_fixed, static_cast<int>(n));
    for (int k = 0; k < fixed; ++k) {
        if (problem.HasParameterBlock(poses[k].data())) problem.SetParameterBlockConstant(poses[k].data());
    }
    if (in.fix_scale) {
        problem.SetParameterBlockConstant(&scale);
    } else {
        problem.SetParameterLowerBound(&scale, 0, 1e-3);
    }
    problem.SetManifold(gdir, new ceres::SphereManifold<3>());

    ceres::Solver::Options options;
    options.linear_solver_type = ceres::DENSE_SCHUR;
    options.max_num_iterations = in.max_iterations;
    options.num_threads = 2;
    options.logging_type = ceres::SILENT;
    auto ordering = std::make_shared<ceres::ParameterBlockOrdering>();
    for (auto& p : pts) ordering->AddElementToGroup(p.data(), 0);
    for (std::size_t k = 0; k < n; ++k) {
        if (static_cast<int>(k) >= fixed) ordering->AddElementToGroup(poses[k].data(), 1);
        ordering->AddElementToGroup(vel[k].data(), 1);
        ordering->AddElementToGroup(bias[k].data(), 1);
    }
    ordering->AddElementToGroup(&scale, 1);
    ordering->AddElementToGroup(gdir, 1);
    options.linear_solver_ordering = ordering;

    ceres::Solver::Summary summary;
    ceres::Solve(options, &problem, &summary);
    res.iterations = static_cast<int>(summary.iterations.size());
    if (!summary.IsSolutionUsable()) return res;

    res.rmse_after = visualRmse(in, poses, pts);
    // Whitened IMU residuals with the solution.
    double imu_sum = 0;
    for (std::size_t k = 0; k + 1 < n; ++k) {
        double r[9];
        factors[k](poses[k].data(), vel[k].data(), bias[k].data(), poses[k + 1].data(),
                   vel[k + 1].data(), &scale, gdir, r);
        for (double v : r) imu_sum += v * v;
    }
    res.imu_rmse = std::sqrt(imu_sum / (9.0 * (n - 1)));

    res.T_cw.resize(n);
    res.v.resize(n);
    res.bg.resize(n);
    res.ba.resize(n);
    for (std::size_t k = 0; k < n; ++k) {
        const cv::Vec3d rvec(poses[k][0], poses[k][1], poses[k][2]);
        cv::Matx33d R;
        cv::Rodrigues(rvec, R);
        cv::Matx44d T = cv::Matx44d::eye();
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) T(i, j) = R(i, j);
            T(i, 3) = poses[k][3 + i];
        }
        res.T_cw[k] = T;
        res.v[k] = Eigen::Vector3d(vel[k][0], vel[k][1], vel[k][2]);
        res.bg[k] = Eigen::Vector3d(bias[k][0], bias[k][1], bias[k][2]);
        res.ba[k] = Eigen::Vector3d(bias[k][3], bias[k][4], bias[k][5]);
    }
    res.points.resize(pts.size());
    for (std::size_t i = 0; i < pts.size(); ++i) res.points[i] = cv::Point3d(pts[i][0], pts[i][1], pts[i][2]);
    res.scale = scale;
    res.gravity_dir = Eigen::Vector3d(gdir[0], gdir[1], gdir[2]).normalized();
    res.ok = true;
    return res;
}

}  // namespace cslam
