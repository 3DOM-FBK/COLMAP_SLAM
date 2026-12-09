#include "colmap_ba_check.h"

#include "focal_calibration.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <random>
#include <sstream>
#include <unordered_map>
#include <vector>

namespace cslam {

namespace {

struct ColmapCamera {
    std::string model;
    int width = 0, height = 0;
    double f = 0, cx = 0, cy = 0, k1 = 0, k2 = 0;
    bool ok = false;
};

ColmapCamera readCamera(const std::string& path) {
    ColmapCamera c;
    std::ifstream in(path);
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream s(line);
        int id;
        std::vector<double> p;
        s >> id >> c.model >> c.width >> c.height;
        double v;
        while (s >> v) p.push_back(v);
        if (c.model == "RADIAL" && p.size() >= 5) {
            c = {c.model, c.width, c.height, p[0], p[1], p[2], p[3], p[4], true};
        } else if (c.model == "SIMPLE_RADIAL" && p.size() >= 4) {
            c = {c.model, c.width, c.height, p[0], p[1], p[2], p[3], 0.0, true};
        } else if (c.model == "SIMPLE_PINHOLE" && p.size() >= 3) {
            c = {c.model, c.width, c.height, p[0], p[1], p[2], 0.0, 0.0, true};
        } else if (c.model == "PINHOLE" && p.size() >= 4) {
            c = {c.model, c.width, c.height, 0.5 * (p[0] + p[1]), p[2], p[3], 0.0, 0.0, true};
        }
        break;  // first camera only
    }
    return c;
}

}  // namespace

std::string runColmapBaCheck(const std::string& dir, double f0, double k1_0, double k2_0,
                             double noise, bool refine_distortion) {
    const ColmapCamera cam = readCamera(dir + "/cameras.txt");
    if (!cam.ok) return "cannot read a supported camera from " + dir + "/cameras.txt";

    // Points: id -> index.
    std::unordered_map<long long, int> point_index;
    std::vector<cv::Point3d> points;
    {
        std::ifstream in(dir + "/points3D.txt");
        if (!in) return "cannot open " + dir + "/points3D.txt";
        std::string line;
        while (std::getline(in, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream s(line);
            long long id;
            double x, y, z;
            if (!(s >> id >> x >> y >> z)) continue;
            point_index[id] = static_cast<int>(points.size());
            points.emplace_back(x, y, z);
        }
    }

    // Images: two lines each (pose, then x y id triplets; the second may be empty).
    BaInput in;
    {
        std::ifstream f(dir + "/images.txt");
        if (!f) return "cannot open " + dir + "/images.txt";
        std::string line;
        bool pose_line = true;
        int frame = -1;
        while (std::getline(f, line)) {
            if (!line.empty() && line[0] == '#') continue;
            if (pose_line) {
                if (line.empty()) continue;
                std::istringstream s(line);
                int id, camera;
                double qw, qx, qy, qz, tx, ty, tz;
                if (!(s >> id >> qw >> qx >> qy >> qz >> tx >> ty >> tz >> camera)) continue;
                const double n = std::sqrt(qw * qw + qx * qx + qy * qy + qz * qz);
                qw /= n; qx /= n; qy /= n; qz /= n;
                cv::Matx44d T = cv::Matx44d::eye();
                T(0, 0) = 1 - 2 * (qy * qy + qz * qz);
                T(0, 1) = 2 * (qx * qy - qz * qw);
                T(0, 2) = 2 * (qx * qz + qy * qw);
                T(1, 0) = 2 * (qx * qy + qz * qw);
                T(1, 1) = 1 - 2 * (qx * qx + qz * qz);
                T(1, 2) = 2 * (qy * qz - qx * qw);
                T(2, 0) = 2 * (qx * qz - qy * qw);
                T(2, 1) = 2 * (qy * qz + qx * qw);
                T(2, 2) = 1 - 2 * (qx * qx + qy * qy);
                T(0, 3) = tx;
                T(1, 3) = ty;
                T(2, 3) = tz;
                in.T_cw.push_back(T);
                ++frame;
                pose_line = false;
            } else {
                std::istringstream s(line);
                double x, y;
                long long pid;
                while (s >> x >> y >> pid) {
                    if (pid < 0) continue;
                    const auto it = point_index.find(pid);
                    if (it == point_index.end()) continue;
                    in.observations.push_back({frame, it->second, x, y});
                }
                pose_line = true;
            }
        }
    }
    in.points = points;

    // Optional perturbation of the structure.
    if (noise > 0) {
        std::mt19937 rng(12345);
        std::normal_distribution<double> g(0.0, 1.0);
        for (auto& p : in.points) {
            p.x += 0.15 * noise * g(rng);
            p.y += 0.15 * noise * g(rng);
            p.z += 0.15 * noise * g(rng);
        }
        for (auto& T : in.T_cw) {
            // Small rotation: R <- R_noise * R (first order), translation noise.
            const double wx = 0.01 * noise * g(rng), wy = 0.01 * noise * g(rng),
                         wz = 0.01 * noise * g(rng);
            cv::Matx33d dR(1, -wz, wy, wz, 1, -wx, -wy, wx, 1);
            const cv::Matx33d R = T.get_minor<3, 3>(0, 0);
            const cv::Matx33d R2 = dR * R;
            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) T(i, j) = R2(i, j);
                T(i, 3) += 0.05 * noise * g(rng);
            }
        }
    }

    in.focal0 = f0;
    in.k1_0 = k1_0;
    in.k2_0 = k2_0;
    in.refine_distortion = refine_distortion;
    in.cx = cam.width / 2.0;
    in.cy = cam.height / 2.0;

    const auto t0 = std::chrono::steady_clock::now();
    const BaResult r = refineFocal(in);
    const double ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    char buf[1024];
    std::snprintf(buf, sizeof buf,
                  "COLMAP %s %dx%d: f %.2f, cx %.2f cy %.2f (fixed at centre %.1f %.1f), k1 %.4f k2 %.4f\n"
                  "start: f %.1f k1 %.4f k2 %.4f, distortion %s, noise %.1f\n"
                  "BA %s: %d frames, %d points, %d observations, %d iterations, %.0f ms, RMSE %.2f -> %.2f px\n"
                  "result: f %.2f (%+.2f%%), k1 %.4f (COLMAP %.4f), k2 %.4f (COLMAP %.4f)\n%s",
                  cam.model.c_str(), cam.width, cam.height, cam.f, cam.cx, cam.cy, in.cx, in.cy,
                  cam.k1, cam.k2, f0, k1_0, k2_0, refine_distortion ? "refined" : "fixed", noise,
                  r.ok ? "ok" : "FAILED", r.num_frames, r.num_points, r.num_observations,
                  r.iterations, ms, r.rmse_before, r.rmse_after, r.focal,
                  100.0 * (r.focal - cam.f) / cam.f, r.k1, cam.k1, r.k2, cam.k2,
                  r.message.c_str());
    return buf;
}

}  // namespace cslam
