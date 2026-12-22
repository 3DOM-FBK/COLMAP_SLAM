#include "cslam/reloc/trajectory.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "cslam/io.h"
#include "cslam/reloc/point_cloud.h"

namespace cslam::reloc {

cv::Matx33d quaternionToMatrix(const cv::Vec4d& q_in) {
    const cv::Vec4d q = q_in / cv::norm(q_in);
    const double w = q[0], x = q[1], y = q[2], z = q[3];
    return {1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
            2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
            2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)};
}

cv::Vec4d matrixToQuaternion(const cv::Matx33d& R) {
    cv::Matx44d T = cv::Matx44d::eye();
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) T(r, c) = R(r, c);
    return rotationToQuaternion(T);  // cslam/io.h: [w, x, y, z], w >= 0
}

namespace {

cv::Vec4d slerp(cv::Vec4d a, const cv::Vec4d& b, double t) {
    double dot = a.dot(b);
    if (dot < 0) { a = -a; dot = -dot; }  // shortest path
    if (dot > 0.9995) {
        const cv::Vec4d q = a + t * (b - a);
        return q / cv::norm(q);
    }
    const double theta = std::acos(dot);
    return (std::sin((1 - t) * theta) * a + std::sin(t * theta) * b) / std::sin(theta);
}

}  // namespace

Trajectory Trajectory::fromLas(const std::string& path) {
    Trajectory trajectory;
    readLas(path, {"roll", "pitch", "yaw"}, [&](const LasPoint& p) {
        if (std::isnan(p.gps_time)) throw std::runtime_error(path + ": the trajectory needs GPS times");
        const double roll = p.extra[0], pitch = p.extra[1], yaw = p.extra[2];
        const double cr = std::cos(roll), sr = std::sin(roll);
        const double cp = std::cos(pitch), sp = std::sin(pitch);
        const double cy = std::cos(yaw), sy = std::sin(yaw);
        const cv::Matx33d Rz(cy, -sy, 0, sy, cy, 0, 0, 0, 1);
        const cv::Matx33d Ry(cp, 0, sp, 0, 1, 0, -sp, 0, cp);
        const cv::Matx33d Rx(1, 0, 0, 0, cr, -sr, 0, sr, cr);
        trajectory.samples_.push_back({p.gps_time, p.xyz, matrixToQuaternion(Rz * Ry * Rx)});
    });
    std::sort(trajectory.samples_.begin(), trajectory.samples_.end(),
              [](const Sample& a, const Sample& b) { return a.time < b.time; });
    if (trajectory.samples_.size() < 2) throw std::runtime_error(path + ": fewer than 2 trajectory points");
    return trajectory;
}

bool Trajectory::interpolate(double time, cv::Matx44d& T_world_body) const {
    if (time < samples_.front().time || time > samples_.back().time) return false;
    auto it = std::upper_bound(samples_.begin(), samples_.end(), time,
                               [](double t, const Sample& s) { return t < s.time; });
    if (it == samples_.end()) --it;
    const Sample& b = *it;
    const Sample& a = *(it == samples_.begin() ? it : it - 1);
    const double span = b.time - a.time;
    const double t = span > 0 ? (time - a.time) / span : 0.0;
    const cv::Matx33d R = quaternionToMatrix(slerp(a.quaternion, b.quaternion, t));
    const cv::Vec3d p = a.position + t * (b.position - a.position);
    T_world_body = cv::Matx44d::eye();
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) T_world_body(r, c) = R(r, c);
        T_world_body(r, 3) = p[r];
    }
    return true;
}

}  // namespace cslam::reloc
