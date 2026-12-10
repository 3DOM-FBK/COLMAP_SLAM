#include "pose_filter.h"

#include <algorithm>
#include <cmath>

#include <Eigen/Dense>

namespace cslam {

namespace {

using Vec3 = Eigen::Vector3d;
using Mat3 = Eigen::Matrix3d;
using Mat12 = Eigen::Matrix<double, 12, 12>;
using Mat6x12 = Eigen::Matrix<double, 6, 12>;
using Vec6 = Eigen::Matrix<double, 6, 1>;
using Vec12 = Eigen::Matrix<double, 12, 1>;

Mat3 expSO3(const Vec3& w) {
    const double a = w.norm();
    if (a < 1e-12) return Mat3::Identity();
    return Eigen::AngleAxisd(a, w / a).toRotationMatrix();
}

Vec3 logSO3(const Mat3& R) {
    const Eigen::AngleAxisd aa(R);
    return aa.axis() * aa.angle();
}

Vec3 position(const cv::Matx44d& T) { return Vec3(T(0, 3), T(1, 3), T(2, 3)); }

Mat3 rotation(const cv::Matx44d& T) {
    Mat3 R;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) R(i, j) = T(i, j);
    }
    return R;
}

cv::Matx44d pose(const Mat3& R, const Vec3& p) {
    cv::Matx44d T = cv::Matx44d::eye();
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) T(i, j) = R(i, j);
        T(i, 3) = p(i);
    }
    return T;
}

}  // namespace

struct PoseFilter::Impl {
    explicit Impl(const PoseFilterOptions& o) : opt(o) {}

    void reset() {
        n = 0;
        rejects = 0;
    }

    // Constant-velocity prediction over dt frames.
    void predict(double dt) {
        p += v * dt;
        R = R * expSO3(w * dt);
        Mat12 F = Mat12::Identity();
        F.block<3, 3>(0, 3) = dt * Mat3::Identity();
        F.block<3, 3>(6, 9) = dt * Mat3::Identity();
        const double sa = opt.accel_noise * step, sw = opt.ang_accel_noise;
        const double dt2 = dt * dt, dt3 = dt2 * dt, dt4 = dt3 * dt;
        Mat12 Q = Mat12::Zero();
        for (int i = 0; i < 3; ++i) {
            Q(i, i) = sa * sa * dt4 / 4;
            Q(i, 3 + i) = Q(3 + i, i) = sa * sa * dt3 / 2;
            Q(3 + i, 3 + i) = sa * sa * dt2;
            Q(6 + i, 6 + i) = sw * sw * dt4 / 4;
            Q(6 + i, 9 + i) = Q(9 + i, 6 + i) = sw * sw * dt3 / 2;
            Q(9 + i, 9 + i) = sw * sw * dt2;
        }
        P = F * P * F.transpose() + Q;
    }

    Output update(const cv::Matx44d& meas, int frame) {
        Output out;
        const Vec3 pm = position(meas);
        const Mat3 Rm = rotation(meas);

        if (n == 0) {  // first measurement: take it
            p = pm;
            R = Rm;
            v.setZero();
            w.setZero();
            last_frame = frame;
            last_pm = pm;
            step = 0;
            n = 1;
            out.T_wc = meas;
            return out;
        }
        const double dt = std::max(frame - last_frame, 1);
        if (n == 1) {  // second one: velocities from the two poses
            const Vec3 dp = pm - p;
            step = std::max(dp.norm() / dt, 1e-9);
            v = dp / dt;
            w = logSO3(R.transpose() * Rm) / dt;
            p = pm;
            R = Rm;
            last_pm = pm;
            const double sp = opt.pos_noise * step, sr = opt.rot_noise;
            P.setZero();
            for (int i = 0; i < 3; ++i) {
                P(i, i) = sp * sp;
                P(3 + i, 3 + i) = 2 * sp * sp / (dt * dt);
                P(6 + i, 6 + i) = sr * sr;
                P(9 + i, 9 + i) = 2 * sr * sr / (dt * dt);
            }
            last_frame = frame;
            n = 2;
            out.T_wc = meas;
            return out;
        }

        predict(dt);
        const double sp = std::max(opt.pos_noise * step, 1e-9), sr = opt.rot_noise;
        Mat6x12 H = Mat6x12::Zero();
        H.block<3, 3>(0, 0).setIdentity();
        H.block<3, 3>(3, 6).setIdentity();
        Eigen::Matrix<double, 6, 6> Rn = Eigen::Matrix<double, 6, 6>::Zero();
        for (int i = 0; i < 3; ++i) {
            Rn(i, i) = sp * sp;
            Rn(3 + i, 3 + i) = sr * sr;
        }
        Vec6 y;
        y.head<3>() = pm - p;
        y.tail<3>() = logSO3(R.transpose() * Rm);
        const Eigen::Matrix<double, 6, 6> S = H * P * H.transpose() + Rn;
        const Eigen::Matrix<double, 6, 6> Sinv = S.inverse();
        out.nis = y.dot(Sinv * y);
        last_frame = frame;

        if (out.nis > opt.gate_chi2) {
            out.accepted = false;
            out.T_wc = pose(R, p);  // prediction
            if (++rejects >= opt.max_rejects) {
                n = 0;  // lost: restart from this measurement
                rejects = 0;
                const auto restarted = update(meas, frame);
                out.T_wc = restarted.T_wc;
            }
            return out;
        }
        rejects = 0;

        const Eigen::Matrix<double, 12, 6> K = P * H.transpose() * Sinv;
        const Vec12 dx = K * y;
        p += dx.segment<3>(0);
        v += dx.segment<3>(3);
        R = R * expSO3(dx.segment<3>(6));
        w += dx.segment<3>(9);
        const Mat12 I_KH = Mat12::Identity() - K * H;
        P = I_KH * P * I_KH.transpose() + K * Rn * K.transpose();
        step = 0.9 * step + 0.1 * std::max((pm - last_pm).norm() / dt, 1e-9);
        last_pm = pm;
        out.T_wc = pose(R, p);
        return out;
    }

    PoseFilterOptions opt;
    int n = 0;  // measurements taken: 0, 1 (position), 2+ (velocities known)
    int last_frame = 0;
    int rejects = 0;
    double step = 1e-9;  // typical displacement per frame (map units)
    Vec3 last_pm = Vec3::Zero();  // position of the last accepted measurement
    Vec3 p = Vec3::Zero(), v = Vec3::Zero(), w = Vec3::Zero();
    Mat3 R = Mat3::Identity();
    Mat12 P = Mat12::Identity();
};

PoseFilter::PoseFilter(const PoseFilterOptions& options) : impl_(std::make_unique<Impl>(options)) {}
PoseFilter::~PoseFilter() = default;
void PoseFilter::reset() { impl_->reset(); }
PoseFilter::Output PoseFilter::update(const cv::Matx44d& measured, int frame) {
    return impl_->update(measured, frame);
}

}  // namespace cslam
