#include "focal_calibration.h"

#include <array>
#include <cmath>
#include <map>
#include <set>

#include <ceres/ceres.h>
#include <ceres/rotation.h>
#include <opencv2/calib3d.hpp>

namespace cslam {

namespace {

// Residual of one observation. pose = [angle-axis (3), translation (3)] world -> camera,
// intr = [f, k1, k2].
struct ReprojectionError {
    ReprojectionError(double u, double v, double cx, double cy) : u_(u), v_(v), cx_(cx), cy_(cy) {}

    template <typename T>
    bool operator()(const T* pose, const T* point, const T* intr, T* residual) const {
        T p[3];
        ceres::AngleAxisRotatePoint(pose, point, p);
        p[0] += pose[3];
        p[1] += pose[4];
        p[2] += pose[5];
        T z = p[2];
        if (z < T(1e-6)) z = T(1e-6);  // behind the camera: keep the residual finite
        const T x = p[0] / z, y = p[1] / z;
        const T r2 = x * x + y * y;
        const T d = T(1) + intr[1] * r2 + intr[2] * r2 * r2;
        residual[0] = intr[0] * x * d + T(cx_) - T(u_);
        residual[1] = intr[0] * y * d + T(cy_) - T(v_);
        return true;
    }

    double u_, v_, cx_, cy_;
};

double reprojectionRmse(const std::vector<std::array<double, 6>>& poses,
                        const std::vector<std::array<double, 3>>& points,
                        const std::vector<BaObservation>& obs, const double* intr, double cx,
                        double cy) {
    double sum = 0;
    for (const auto& o : obs) {
        const auto& pose = poses[o.frame];
        double p[3];
        ceres::AngleAxisRotatePoint(pose.data(), points[o.point].data(), p);
        p[0] += pose[3];
        p[1] += pose[4];
        p[2] += pose[5];
        const double z = std::max(p[2], 1e-6);
        const double x = p[0] / z, y = p[1] / z;
        const double r2 = x * x + y * y;
        const double d = 1.0 + intr[1] * r2 + intr[2] * r2 * r2;
        const double du = intr[0] * x * d + cx - o.u;
        const double dv = intr[0] * y * d + cy - o.v;
        sum += du * du + dv * dv;
    }
    return obs.empty() ? 0.0 : std::sqrt(sum / (2.0 * obs.size()));
}

}  // namespace

BaResult refineFocal(const BaInput& in) {
    BaResult res;
    res.focal = in.focal0;
    res.k1 = in.k1_0;
    res.k2 = in.k2_0;
    if (in.T_cw.size() < 2 || in.focal0 <= 0) {
        res.message = "need at least 2 frames and a focal length";
        return res;
    }

    // Keep the points seen in at least two different frames, renumbered.
    std::map<int, std::set<int>> frames_of_point;
    for (const auto& o : in.observations) frames_of_point[o.point].insert(o.frame);
    std::map<int, int> new_index;
    std::vector<std::array<double, 3>> points;
    for (const auto& [id, frames] : frames_of_point) {
        if (frames.size() < 2) continue;
        new_index[id] = static_cast<int>(points.size());
        points.push_back({in.points[id].x, in.points[id].y, in.points[id].z});
    }
    std::vector<BaObservation> obs;
    for (const auto& o : in.observations) {
        const auto it = new_index.find(o.point);
        if (it == new_index.end()) continue;
        BaObservation n = o;
        n.point = it->second;
        obs.push_back(n);
    }
    res.num_frames = static_cast<int>(in.T_cw.size());
    res.num_points = static_cast<int>(points.size());
    res.num_observations = static_cast<int>(obs.size());
    if (res.num_points < 20) {
        res.message = "too few tie points (" + std::to_string(res.num_points) + ")";
        return res;
    }

    std::vector<std::array<double, 6>> poses(in.T_cw.size());
    for (std::size_t k = 0; k < in.T_cw.size(); ++k) {
        const cv::Matx33d R = in.T_cw[k].get_minor<3, 3>(0, 0);
        cv::Vec3d rvec;
        cv::Rodrigues(R, rvec);
        poses[k] = {rvec[0], rvec[1], rvec[2], in.T_cw[k](0, 3), in.T_cw[k](1, 3),
                    in.T_cw[k](2, 3)};
    }
    double intr[3] = {in.focal0, in.k1_0, in.k2_0};
    res.rmse_before = reprojectionRmse(poses, points, obs, intr, in.cx, in.cy);

    ceres::Problem problem;
    for (const auto& o : obs) {
        problem.AddResidualBlock(
            new ceres::AutoDiffCostFunction<ReprojectionError, 2, 6, 3, 3>(
                new ReprojectionError(o.u, o.v, in.cx, in.cy)),
            new ceres::HuberLoss(2.0), poses[o.frame].data(), points[o.point].data(), intr);
    }
    problem.SetParameterBlockConstant(poses[0].data());
    problem.SetParameterLowerBound(intr, 0, 0.2 * in.focal0);
    problem.SetParameterUpperBound(intr, 0, 5.0 * in.focal0);
    for (int i = 1; i <= 2; ++i) {
        problem.SetParameterLowerBound(intr, i, -1.5);
        problem.SetParameterUpperBound(intr, i, 1.5);
    }
    if (!in.refine_focal) {
        problem.SetParameterBlockConstant(intr);
    } else if (!in.refine_distortion) {
        problem.SetManifold(intr, new ceres::SubsetManifold(3, std::vector<int>{1, 2}));
    }

    ceres::Solver::Options options;
    options.linear_solver_type = ceres::DENSE_SCHUR;
    options.max_num_iterations = 100;
    options.num_threads = 4;
    options.logging_type = ceres::SILENT;
    ceres::Solver::Summary summary;
    ceres::Solve(options, &problem, &summary);

    res.iterations = static_cast<int>(summary.iterations.size());
    if (!summary.IsSolutionUsable()) {
        res.message = "solver failed: " + summary.message;
        return res;
    }
    res.focal = intr[0];
    res.k1 = intr[1];
    res.k2 = intr[2];
    res.rmse_after = reprojectionRmse(poses, points, obs, intr, in.cx, in.cy);
    res.ok = true;
    res.message = summary.message;
    return res;
}

}  // namespace cslam
