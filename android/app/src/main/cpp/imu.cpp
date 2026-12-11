#include "imu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace cslam {

namespace {

using Vec3 = Eigen::Vector3d;
using Mat3 = Eigen::Matrix3d;

Mat3 skew(const Vec3& v) {
    Mat3 m;
    m << 0, -v.z(), v.y(), v.z(), 0, -v.x(), -v.y(), v.x(), 0;
    return m;
}

Mat3 expSO3(const Vec3& w) {
    const double a = w.norm();
    if (a < 1e-10) return Mat3::Identity() + skew(w);
    return Eigen::AngleAxisd(a, w / a).toRotationMatrix();
}

Vec3 logSO3(const Mat3& R) {
    const Eigen::AngleAxisd aa(R);
    return aa.axis() * aa.angle();
}

// Right Jacobian of SO(3).
Mat3 rightJacobian(const Vec3& w) {
    const double a = w.norm();
    const Mat3 W = skew(w);
    if (a < 1e-7) return Mat3::Identity() - 0.5 * W;
    return Mat3::Identity() - (1 - std::cos(a)) / (a * a) * W + (a - std::sin(a)) / (a * a * a) * W * W;
}

// Linear interpolation of the samples at time t (inside the buffer).
bool interpolate(const std::deque<ImuSample>& buf, double t, ImuSample& out) {
    if (buf.empty() || t < buf.front().t || t > buf.back().t) return false;
    const auto it = std::lower_bound(buf.begin(), buf.end(), t,
                                     [](const ImuSample& s, double v) { return s.t < v; });
    if (it == buf.begin()) {
        out = *it;
        out.t = t;
        return true;
    }
    const ImuSample& b = *it;
    const ImuSample& a = *(it - 1);
    const double span = b.t - a.t;
    const double u = span > 1e-12 ? (t - a.t) / span : 0.0;
    out.t = t;
    out.gyro = a.gyro + u * (b.gyro - a.gyro);
    out.acc = a.acc + u * (b.acc - a.acc);
    return true;
}

}  // namespace

Preintegration preintegrate(const std::deque<ImuSample>& buf, double t0, double t1, const Vec3& bg,
                            const Vec3& ba, const ImuNoise& noise) {
    Preintegration P;
    P.bg = bg;
    P.ba = ba;
    if (buf.size() < 2 || t1 <= t0) return P;
    ImuSample s0, s1;
    if (!interpolate(buf, t0, s0) || !interpolate(buf, t1, s1)) return P;

    std::vector<ImuSample> pts;
    pts.push_back(s0);
    const auto first = std::upper_bound(buf.begin(), buf.end(), t0,
                                        [](double v, const ImuSample& s) { return v < s.t; });
    for (auto it = first; it != buf.end() && it->t < t1; ++it) pts.push_back(*it);
    pts.push_back(s1);

    for (std::size_t k = 0; k + 1 < pts.size(); ++k) {
        const double dt = pts[k + 1].t - pts[k].t;
        if (dt <= 1e-9) continue;
        const Vec3 w = 0.5 * (pts[k].gyro + pts[k + 1].gyro) - bg;
        const Vec3 a = 0.5 * (pts[k].acc + pts[k + 1].acc) - ba;
        const Mat3 Rold = P.dR;
        const Mat3 dRk = expSO3(w * dt);
        const Mat3 Jr = rightJacobian(w * dt);
        const Mat3 ax = skew(a);

        Eigen::Matrix<double, 9, 9> A = Eigen::Matrix<double, 9, 9>::Identity();
        A.block<3, 3>(0, 0) = dRk.transpose();
        A.block<3, 3>(3, 0) = -Rold * ax * dt;
        A.block<3, 3>(6, 0) = -0.5 * Rold * ax * dt * dt;
        A.block<3, 3>(6, 3) = Mat3::Identity() * dt;
        Eigen::Matrix<double, 9, 6> B = Eigen::Matrix<double, 9, 6>::Zero();
        B.block<3, 3>(0, 0) = Jr * dt;
        B.block<3, 3>(3, 3) = Rold * dt;
        B.block<3, 3>(6, 3) = 0.5 * Rold * dt * dt;
        Eigen::Matrix<double, 6, 6> Cn = Eigen::Matrix<double, 6, 6>::Zero();
        Cn.diagonal().head<3>().setConstant(noise.gyro * noise.gyro / dt);
        Cn.diagonal().tail<3>().setConstant(noise.acc * noise.acc / dt);
        P.cov = A * P.cov * A.transpose() + B * Cn * B.transpose();

        P.J_p_ba += P.J_v_ba * dt - 0.5 * Rold * dt * dt;
        P.J_p_bg += P.J_v_bg * dt - 0.5 * Rold * ax * P.J_R_bg * dt * dt;
        P.J_v_ba -= Rold * dt;
        P.J_v_bg -= Rold * ax * P.J_R_bg * dt;
        P.J_R_bg = dRk.transpose() * P.J_R_bg - Jr * dt;

        P.dp += P.dv * dt + 0.5 * Rold * a * dt * dt;
        P.dv += Rold * a * dt;
        P.dR = Eigen::Quaterniond(Rold * dRk).normalized().toRotationMatrix();
        P.dt += dt;
    }
    if (P.dt <= 0) return P;
    P.cov += 1e-12 * Eigen::Matrix<double, 9, 9>::Identity();
    P.valid = true;
    return P;
}

ImuExtrinsics ImuExtrinsics::fromBodyToCamera(const cv::Matx44d& T_bc) {
    Mat3 R_bc;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) R_bc(i, j) = T_bc(i, j);
    }
    const Vec3 t_bc(T_bc(0, 3), T_bc(1, 3), T_bc(2, 3));
    ImuExtrinsics e;
    e.R_cb = R_bc.transpose();
    e.t_cb = -R_bc.transpose() * t_bc;
    return e;
}

ImuInitResult initializeImu(const ImuInitInput& in, const std::deque<ImuSample>& buf,
                            const ImuNoise& noise) {
    ImuInitResult res;
    const int n = static_cast<int>(in.T_cw.size());
    if (n < 4 || in.t.size() != in.T_cw.size()) {
        res.message = "too few keyframes";
        return res;
    }
    // Body rotation, camera position (map units) and lever arm in the world frame.
    std::vector<Mat3> R_wb(n);
    std::vector<Vec3> p(n), c(n);
    for (int i = 0; i < n; ++i) {
        Mat3 R_cw;
        for (int r = 0; r < 3; ++r) {
            for (int q = 0; q < 3; ++q) R_cw(r, q) = in.T_cw[i](r, q);
        }
        const Vec3 t(in.T_cw[i](0, 3), in.T_cw[i](1, 3), in.T_cw[i](2, 3));
        const Mat3 R_wc = R_cw.transpose();
        p[i] = -R_wc * t;
        R_wb[i] = R_wc * in.ext.R_cb;
        c[i] = R_wc * in.ext.t_cb;
    }

    // 1. gyro bias from the rotations of the visual map.
    Vec3 bg = Vec3::Zero();
    for (int iter = 0; iter < 2; ++iter) {
        Mat3 A = Mat3::Zero();
        Vec3 b = Vec3::Zero();
        for (int k = 0; k + 1 < n; ++k) {
            const Preintegration pre = preintegrate(buf, in.t[k], in.t[k + 1], bg, Vec3::Zero(), noise);
            if (!pre.valid) {
                res.message = "IMU data does not cover the keyframes";
                return res;
            }
            const Vec3 e = logSO3(pre.dR.transpose() * R_wb[k].transpose() * R_wb[k + 1]);
            A += pre.J_R_bg.transpose() * pre.J_R_bg;
            b += pre.J_R_bg.transpose() * e;
        }
        bg += A.ldlt().solve(b);
    }
    if (bg.norm() > 0.5) {
        res.message = "gyro bias implausible";
        return res;
    }

    // Excitation: the scale is only observable if the acceleration changes (VINS-Mono check).
    {
        std::vector<Vec3> a;
        for (int k = 0; k + 1 < n; ++k) {
            const Preintegration pre = preintegrate(buf, in.t[k], in.t[k + 1], bg, Vec3::Zero(), noise);
            if (pre.valid && pre.dt > 1e-3) a.push_back(R_wb[k] * pre.dv / pre.dt);
        }
        Vec3 mean = Vec3::Zero();
        for (const Vec3& v : a) mean += v;
        if (!a.empty()) mean /= static_cast<double>(a.size());
        double var = 0;
        for (const Vec3& v : a) var += (v - mean).squaredNorm();
        res.excitation = a.empty() ? 0.0 : std::sqrt(var / static_cast<double>(a.size()));
        if (res.excitation < in.min_excitation) {
            char t[96];
            std::snprintf(t, sizeof t, "not enough excitation (%.2f < %.2f m/s^2)", res.excitation,
                          in.min_excitation);
            res.message = t;
            return res;
        }
    }

    // 2. velocities, gravity and scale: linear least squares.
    const int cols = 3 * n + 4;
    Eigen::MatrixXd M = Eigen::MatrixXd::Zero(6 * (n - 1), cols);
    Eigen::VectorXd rhs = Eigen::VectorXd::Zero(6 * (n - 1));
    for (int k = 0; k + 1 < n; ++k) {
        const Preintegration pre = preintegrate(buf, in.t[k], in.t[k + 1], bg, Vec3::Zero(), noise);
        if (!pre.valid) {
            res.message = "IMU data does not cover the keyframes";
            return res;
        }
        const Mat3 Rt = R_wb[k].transpose();
        const double dt = pre.dt;
        const int r = 6 * k;
        // position: Rt (s (p_j - p_i)) - Rt dt v_i - 0.5 Rt dt^2 g = dp - Rt (c_j - c_i)
        M.block<3, 3>(r, 3 * k) = -Rt * dt;
        M.block<3, 3>(r, 3 * n) = -0.5 * Rt * dt * dt;
        M.block<3, 1>(r, 3 * n + 3) = Rt * (p[k + 1] - p[k]);
        rhs.segment<3>(r) = pre.dp - Rt * (c[k + 1] - c[k]);
        // velocity: Rt v_j - Rt v_i - Rt dt g = dv
        M.block<3, 3>(r + 3, 3 * (k + 1)) = Rt;
        M.block<3, 3>(r + 3, 3 * k) = -Rt;
        M.block<3, 3>(r + 3, 3 * n) = -Rt * dt;
        rhs.segment<3>(r + 3) = pre.dv;
    }
    Eigen::JacobiSVD<Eigen::MatrixXd> svd(M, Eigen::ComputeThinU | Eigen::ComputeThinV);
    const Eigen::VectorXd sv = svd.singularValues();
    if (sv.size() == 0 || sv(sv.size() - 1) < 1e-9 * sv(0)) {
        res.message = "not enough motion (degenerate system)";
        return res;
    }
    const Eigen::VectorXd x = svd.solve(rhs);
    res.gravity = x.segment<3>(3 * n);
    res.scale = x(3 * n + 3);
    res.gyro_bias = bg;
    res.velocity.resize(n);
    for (int i = 0; i < n; ++i) res.velocity[i] = x.segment<3>(3 * i);

    const double gn = res.gravity.norm();
    char text[160];
    if (!(res.scale > 1e-3 && res.scale < 1e3)) {
        std::snprintf(text, sizeof text, "scale implausible (%.4f)", res.scale);
        res.message = text;
        return res;
    }
    if (gn < 8.0 || gn > 11.5) {
        std::snprintf(text, sizeof text, "gravity norm implausible (%.2f)", gn);
        res.message = text;
        return res;
    }
    res.ok = true;
    return res;
}

}  // namespace cslam
