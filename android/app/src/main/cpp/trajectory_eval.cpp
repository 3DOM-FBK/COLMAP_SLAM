#include "trajectory_eval.h"

#include <algorithm>
#include <cmath>

namespace cslam {

AlignResult alignSim3(const std::vector<cv::Point3d>& est, const std::vector<cv::Point3d>& gt,
                     bool fix_scale) {
    AlignResult res;
    const std::size_t n = est.size();
    if (n < 3 || gt.size() != n) return res;
    res.count = static_cast<int>(n);

    cv::Vec3d mu_e(0, 0, 0), mu_g(0, 0, 0);
    for (std::size_t i = 0; i < n; ++i) {
        mu_e += cv::Vec3d(est[i].x, est[i].y, est[i].z);
        mu_g += cv::Vec3d(gt[i].x, gt[i].y, gt[i].z);
    }
    mu_e *= 1.0 / n;
    mu_g *= 1.0 / n;

    cv::Matx33d H = cv::Matx33d::zeros();  // sum of (gt - mu_g) * (est - mu_e)^T
    double var_e = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const cv::Vec3d e = cv::Vec3d(est[i].x, est[i].y, est[i].z) - mu_e;
        const cv::Vec3d g = cv::Vec3d(gt[i].x, gt[i].y, gt[i].z) - mu_g;
        H += g * e.t();
        var_e += e.dot(e);
    }
    if (var_e < 1e-12) return res;
    H *= 1.0 / n;
    var_e /= n;

    cv::Mat w, U, Vt;
    cv::SVD::compute(cv::Mat(H), w, U, Vt);
    cv::Matx33d S = cv::Matx33d::eye();
    if (cv::determinant(U) * cv::determinant(Vt) < 0) S(2, 2) = -1;  // proper rotation
    const cv::Matx33d R = cv::Matx33d(U) * S * cv::Matx33d(Vt);
    const double scale =
        fix_scale ? 1.0 : (w.at<double>(0) + w.at<double>(1) + S(2, 2) * w.at<double>(2)) / var_e;
    const cv::Vec3d t = mu_g - scale * (R * mu_e);

    std::vector<double> err(n);
    double sum = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const cv::Vec3d p = scale * (R * cv::Vec3d(est[i].x, est[i].y, est[i].z)) + t;
        const cv::Vec3d d = p - cv::Vec3d(gt[i].x, gt[i].y, gt[i].z);
        err[i] = cv::norm(d);
        sum += err[i] * err[i];
    }
    res.rmse = std::sqrt(sum / n);
    double total = 0;
    for (double e : err) total += e;
    res.mean = total / n;
    res.max = *std::max_element(err.begin(), err.end());
    std::nth_element(err.begin(), err.begin() + n / 2, err.end());
    res.median = err[n / 2];
    res.scale = scale;
    res.ok = true;
    return res;
}

}  // namespace cslam
