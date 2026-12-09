#include "window_ba.h"

#include <array>
#include <cmath>

#include <ceres/ceres.h>
#include <ceres/rotation.h>
#include <opencv2/calib3d.hpp>

namespace cslam {

namespace {

// pose = [angle-axis (3), translation (3)] world -> camera.
struct NormalizedReprojectionError {
    NormalizedReprojectionError(double x, double y, double focal) : x_(x), y_(y), f_(focal) {}

    template <typename T>
    bool operator()(const T* pose, const T* point, T* residual) const {
        T p[3];
        ceres::AngleAxisRotatePoint(pose, point, p);
        p[0] += pose[3];
        p[1] += pose[4];
        p[2] += pose[5];
        T z = p[2];
        if (z < T(1e-6)) z = T(1e-6);  // behind the camera: keep the residual finite
        residual[0] = T(f_) * (p[0] / z - T(x_));
        residual[1] = T(f_) * (p[1] / z - T(y_));
        return true;
    }

    double x_, y_, f_;
};

double rmse(const WindowInput& in, const std::vector<std::array<double, 6>>& poses,
            const std::vector<std::array<double, 3>>& pts) {
    double sum = 0;
    for (const auto& o : in.observations) {
        const auto& pose = poses[o.frame];
        double p[3];
        ceres::AngleAxisRotatePoint(pose.data(), pts[o.point].data(), p);
        p[0] += pose[3];
        p[1] += pose[4];
        const double z = std::max(p[2] + pose[5], 1e-6);
        const double dx = in.focal * ((p[0]) / z - o.x), dy = in.focal * ((p[1]) / z - o.y);
        sum += dx * dx + dy * dy;
    }
    return in.observations.empty() ? 0.0 : std::sqrt(sum / (2.0 * in.observations.size()));
}

}  // namespace

WindowResult solveWindow(const WindowInput& in) {
    WindowResult res;
    const std::size_t nf = in.T_cw.size();
    if (nf < 3 || in.observations.empty()) return res;

    std::vector<std::array<double, 6>> poses(nf);
    for (std::size_t k = 0; k < nf; ++k) {
        const cv::Matx33d R = in.T_cw[k].get_minor<3, 3>(0, 0);
        cv::Vec3d rvec;
        cv::Rodrigues(R, rvec);
        poses[k] = {rvec[0], rvec[1], rvec[2], in.T_cw[k](0, 3), in.T_cw[k](1, 3),
                    in.T_cw[k](2, 3)};
    }
    std::vector<std::array<double, 3>> pts(in.points.size());
    for (std::size_t i = 0; i < pts.size(); ++i) {
        pts[i] = {in.points[i].x, in.points[i].y, in.points[i].z};
    }
    res.rmse_before = rmse(in, poses, pts);

    ceres::Problem problem;
    for (const auto& o : in.observations) {
        problem.AddResidualBlock(
            new ceres::AutoDiffCostFunction<NormalizedReprojectionError, 2, 6, 3>(
                new NormalizedReprojectionError(o.x, o.y, in.focal)),
            new ceres::HuberLoss(in.huber_px), poses[o.frame].data(), pts[o.point].data());
    }
    for (int k = 0; k < in.num_fixed && k < static_cast<int>(nf); ++k) {
        if (problem.HasParameterBlock(poses[k].data())) {
            problem.SetParameterBlockConstant(poses[k].data());
        }
    }

    ceres::Solver::Options options;
    options.linear_solver_type = ceres::DENSE_SCHUR;
    options.max_num_iterations = in.max_iterations;
    options.num_threads = 2;
    options.logging_type = ceres::SILENT;
    ceres::Solver::Summary summary;
    ceres::Solve(options, &problem, &summary);
    res.iterations = static_cast<int>(summary.iterations.size());
    if (!summary.IsSolutionUsable()) return res;

    res.rmse_after = rmse(in, poses, pts);
    res.T_cw.resize(nf);
    for (std::size_t k = 0; k < nf; ++k) {
        const cv::Vec3d rvec(poses[k][0], poses[k][1], poses[k][2]);
        cv::Matx33d R;
        cv::Rodrigues(rvec, R);
        cv::Matx44d T = cv::Matx44d::eye();
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) T(i, j) = R(i, j);
            T(i, 3) = poses[k][3 + i];
        }
        res.T_cw[k] = T;
    }
    res.points.resize(pts.size());
    for (std::size_t i = 0; i < pts.size(); ++i) {
        res.points[i] = cv::Point3d(pts[i][0], pts[i][1], pts[i][2]);
    }
    res.ok = true;
    return res;
}

}  // namespace cslam
