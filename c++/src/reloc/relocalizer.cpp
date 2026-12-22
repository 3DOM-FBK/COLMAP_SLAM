#include "cslam/reloc/relocalizer.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <dlfcn.h>
#include <onnxruntime_cxx_api.h>
#include <PoseLib/poselib.h>
#include <opencv2/opencv.hpp>

#include "cslam/vloop/netvlad.h"

// SuperPoint (open-source weights) from colmap-odometry, used in place from the
// submodule: deep_features.h is header-only and expects its includes and the
// `fs` alias to be there.
namespace cslam::reloc::features {
namespace fs = std::filesystem;
#include "deep_features.h"
}  // namespace cslam::reloc::features

#ifndef COLMAP_ODOMETRY_MODELS_DIR
#define COLMAP_ODOMETRY_MODELS_DIR "models"
#endif

namespace fs = std::filesystem;

namespace cslam::reloc {

// ----------------------------------------------------------- calibration --
CameraCalibration loadCameraCalibration(const std::string& path, const std::string& camera) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("Cannot read " + path);
    std::stringstream buffer;
    buffer << file.rdbuf();
    std::string content = buffer.str();
    if (content.rfind("%YAML", 0) != 0) content = "%YAML:1.0\n" + content;
    cv::FileStorage fs_yaml(content, cv::FileStorage::READ | cv::FileStorage::MEMORY | cv::FileStorage::FORMAT_YAML);
    const cv::FileNode node = fs_yaml[camera];
    if (node.empty()) throw std::runtime_error(path + ": no " + camera);
    if (static_cast<std::string>(node["model"]) != "PINHOLE") {
        throw std::runtime_error(path + ": " + camera + " must be PINHOLE (undistorted images)");
    }
    std::vector<double> p, q, t;
    node["params"] >> p;
    node["body_rotation"] >> q;
    node["body_translation"] >> t;
    if (p.size() != 4 || q.size() != 4 || t.size() != 3) {
        throw std::runtime_error(path + ": " + camera + " needs params (4), body_rotation (4), body_translation (3)");
    }
    CameraCalibration c;
    c.name = camera;
    c.K = cv::Matx33d(p[0], 0, p[2], 0, p[1], p[3], 0, 0, 1);
    c.size = cv::Size(static_cast<int>(node["width"]), static_cast<int>(node["height"]));
    const cv::Matx33d R = quaternionToMatrix({q[3], q[0], q[1], q[2]});
    for (int r = 0; r < 3; ++r) {
        for (int col = 0; col < 3; ++col) c.T_body_cam(r, col) = R(r, col);
        c.T_body_cam(r, 3) = t[r];
    }
    return c;
}

std::vector<GalleryImage> listCameraImages(const std::string& dir, int camera,
                                           const CameraCalibration& calibration,
                                           const Trajectory& trajectory, const cv::Vec3d& origin) {
    // Image files by the number in their name (left_00012.jpg -> 12).
    std::map<long, fs::path> by_index;
    fs::path times_file;
    const std::regex number(R"((\d+)\.(jpg|jpeg|png)$)", std::regex::icase);
    for (const auto& entry : fs::directory_iterator(dir)) {
        const std::string name = entry.path().filename().string();
        std::smatch m;
        if (std::regex_search(name, m, number)) by_index[std::stol(m[1])] = entry.path();
        else if (name.size() > 11 && name.compare(name.size() - 11, 11, "ImgTime.txt") == 0) times_file = entry.path();
    }
    if (times_file.empty()) throw std::runtime_error(dir + ": no *ImgTime.txt (image times)");
    std::ifstream times(times_file);
    std::vector<GalleryImage> images;
    long index;
    double time;
    size_t skipped = 0;
    while (times >> index >> time) {
        const auto it = by_index.find(index);
        cv::Matx44d T_world_body;
        if (it == by_index.end() || !trajectory.interpolate(time, T_world_body)) { ++skipped; continue; }
        GalleryImage g;
        g.name = it->second.filename().string();
        g.path = it->second.string();
        g.camera = camera;
        g.time = time;
        g.T_world_cam = T_world_body * calibration.T_body_cam;
        for (int r = 0; r < 3; ++r) g.T_world_cam(r, 3) -= origin[r];
        images.push_back(g);
    }
    if (skipped) std::cerr << dir << ": " << skipped << " images without file or outside the trajectory, skipped\n";
    return images;
}

// --------------------------------------------------------------- helpers --
namespace {

// K of an image resized by `scale` (pixel centres at integer coordinates, as in
// colmap-odometry).
cv::Matx33d scaledK(const cv::Matx33d& K, double sx, double sy) {
    return {K(0, 0) * sx, 0, (K(0, 2) + 0.5) * sx - 0.5, 0, K(1, 1) * sy, (K(1, 2) + 0.5) * sy - 0.5, 0, 0, 1};
}

cv::Mat resizeGray(const cv::Mat& image, double scale) {
    cv::Mat gray = image;
    if (gray.channels() == 3) cv::cvtColor(gray, gray, cv::COLOR_BGR2GRAY);
    if (scale == 1.0) return gray;
    cv::Mat out;
    cv::resize(gray, out, {}, scale, scale, cv::INTER_AREA);
    return out;
}

struct GalleryFeatures {
    std::vector<cv::Point2f> keypoints;  // with a 3D point, pixels of the resized image
    cv::Mat descriptors;                 // one row each
    std::vector<cv::Vec3d> points3d;     // world, relative to the cloud origin
    cv::Size size;                       // resized image
};

}  // namespace

// ----------------------------------------------------------------- Impl --
struct Relocalizer::Impl {
    explicit Impl(const RelocOptions& o)
        : options(o),
          netvlad(o.netvlad_model, o.device, 0),
          superpoint(o.models_dir.empty() ? std::string(COLMAP_ODOMETRY_MODELS_DIR) : o.models_dir,
                     o.num_features, o.device) {}

    // Grayscale, resized by image_scale. JPEG decoding at 1/2, 1/4 or 1/8 of
    // the size when possible (much faster for 50 MP images).
    cv::Mat loadResized(const std::string& path) const {
        int flag = cv::IMREAD_GRAYSCALE, factor = 1;
        if (options.image_scale <= 0.125) { flag = cv::IMREAD_REDUCED_GRAYSCALE_8; factor = 8; }
        else if (options.image_scale <= 0.25) { flag = cv::IMREAD_REDUCED_GRAYSCALE_4; factor = 4; }
        else if (options.image_scale <= 0.5) { flag = cv::IMREAD_REDUCED_GRAYSCALE_2; factor = 2; }
        cv::Mat image = cv::imread(path, flag);
        if (image.empty()) throw std::runtime_error("Cannot read " + path);
        // The camera matrix is scaled from the size this returns, so it does not
        // matter that a reduced decode may round the size.
        const double rest = options.image_scale * factor;
        if (rest != 1.0) cv::resize(image, image, {}, rest, rest, cv::INTER_AREA);
        return image;
    }

    void features(const cv::Mat& resized, std::vector<cv::KeyPoint>& kp, cv::Mat& desc) const {
        std::lock_guard<std::mutex> lock(gpu);
        superpoint.detectAndCompute(resized, cv::noArray(), kp, desc);
    }

    cv::Mat globalDescriptor(const cv::Mat& resized) const {
        std::lock_guard<std::mutex> lock(gpu);
        const cv::Size size(cvRound(resized.cols * options.netvlad_scale), cvRound(resized.rows * options.netvlad_scale));
        return netvlad.compute(resized, size);
    }

    // 3D point of each keypoint: the cloud projected into the image with a
    // depth buffer (each point covers 3x3 pixels, so the background shows less
    // through gaps), then the nearest point within depth_search_px of the
    // keypoint. Keeps only the keypoints that get one.
    GalleryFeatures assign3d(const std::vector<cv::KeyPoint>& kp, const cv::Mat& desc, const cv::Size& size,
                             const cv::Matx33d& K, const cv::Matx44d& T_world_cam, const PointCloud& cloud) const {
        const cv::Matx44d T = T_world_cam.inv();  // camera <- world
        const cv::Matx33f R(static_cast<float>(T(0, 0)), static_cast<float>(T(0, 1)), static_cast<float>(T(0, 2)),
                            static_cast<float>(T(1, 0)), static_cast<float>(T(1, 1)), static_cast<float>(T(1, 2)),
                            static_cast<float>(T(2, 0)), static_cast<float>(T(2, 1)), static_cast<float>(T(2, 2)));
        const cv::Vec3f t(static_cast<float>(T(0, 3)), static_cast<float>(T(1, 3)), static_cast<float>(T(2, 3)));
        const float fx = static_cast<float>(K(0, 0)), fy = static_cast<float>(K(1, 1));
        const float cx = static_cast<float>(K(0, 2)), cy = static_cast<float>(K(1, 2));
        const int w = size.width, h = size.height;
        std::vector<float> depth(static_cast<size_t>(w) * h, std::numeric_limits<float>::infinity());
        std::vector<int> index(depth.size(), -1);
        const float max_depth = static_cast<float>(options.max_depth);
        for (size_t i = 0; i < cloud.points.size(); ++i) {
            const cv::Vec3f p = R * cloud.points[i] + t;
            if (p[2] < 0.3f || p[2] > max_depth) continue;
            const int u = cvRound(fx * p[0] / p[2] + cx), v = cvRound(fy * p[1] / p[2] + cy);
            if (u < -1 || v < -1 || u > w || v > h) continue;
            for (int dv = -1; dv <= 1; ++dv) {
                const int y = v + dv;
                if (y < 0 || y >= h) continue;
                for (int du = -1; du <= 1; ++du) {
                    const int x = u + du;
                    if (x < 0 || x >= w) continue;
                    const size_t k = static_cast<size_t>(y) * w + x;
                    if (p[2] < depth[k]) { depth[k] = p[2]; index[k] = static_cast<int>(i); }
                }
            }
        }
        GalleryFeatures g;
        g.size = size;
        const int r = options.depth_search_px;
        for (size_t i = 0; i < kp.size(); ++i) {
            const int u = cvRound(kp[i].pt.x), v = cvRound(kp[i].pt.y);
            float best = std::numeric_limits<float>::infinity();
            int best_index = -1;
            for (int y = std::max(0, v - r); y <= std::min(h - 1, v + r); ++y) {
                for (int x = std::max(0, u - r); x <= std::min(w - 1, u + r); ++x) {
                    const size_t k = static_cast<size_t>(y) * w + x;
                    if (index[k] >= 0 && depth[k] < best) { best = depth[k]; best_index = index[k]; }
                }
            }
            if (best_index < 0) continue;
            g.keypoints.push_back(kp[i].pt);
            g.descriptors.push_back(desc.row(static_cast<int>(i)));
            g.points3d.emplace_back(cloud.points[best_index]);
        }
        return g;
    }

    RelocOptions options;
    NetVLAD netvlad;
    mutable features::SuperPointFeature2D superpoint;
    mutable std::mutex gpu;  // one network at a time on the GPU

    std::vector<GalleryImage> gallery;
    std::vector<GalleryFeatures> gallery_features;
    cv::Mat gallery_netvlad;  // one row per gallery image
};

Relocalizer::Relocalizer(const RelocOptions& options) : impl_(std::make_unique<Impl>(options)) {}

Relocalizer::~Relocalizer() = default;

const std::vector<GalleryImage>& Relocalizer::gallery() const { return impl_->gallery; }

size_t Relocalizer::numGalleryPoints(int index) const { return impl_->gallery_features.at(index).points3d.size(); }

cv::Mat Relocalizer::loadResized(const std::string& path) const { return impl_->loadResized(path); }

const std::string& Relocalizer::device() const { return impl_->netvlad.device(); }

void Relocalizer::buildGallery(std::vector<GalleryImage> images, const std::vector<CameraCalibration>& cameras,
                               const PointCloud& cloud) {
    Impl& m = *impl_;
    m.gallery = std::move(images);
    const size_t n = m.gallery.size();
    m.gallery_features.assign(n, {});
    m.gallery_netvlad = cv::Mat(static_cast<int>(n), NetVLAD::kDim, CV_32F);

    // Features on the GPU, one image at a time; the depth buffers of finished
    // images on CPU threads meanwhile.
    std::atomic<size_t> next_depth{0};
    std::vector<std::vector<cv::KeyPoint>> keypoints(n);
    std::vector<cv::Mat> descriptors(n);
    std::vector<cv::Size> image_sizes(n);
    std::atomic<size_t> extracted{0};
    std::vector<std::thread> workers;
    const unsigned threads = std::max(1u, std::thread::hardware_concurrency() - 1);
    for (unsigned w = 0; w < threads; ++w) {
        workers.emplace_back([&] {
            for (;;) {
                const size_t i = next_depth.fetch_add(1);
                if (i >= n) return;
                while (extracted.load() <= i) std::this_thread::sleep_for(std::chrono::milliseconds(5));
                const GalleryImage& g = m.gallery[i];
                const CameraCalibration& cam = cameras.at(g.camera);
                const double sx = static_cast<double>(image_sizes[i].width) / cam.size.width;
                const double sy = static_cast<double>(image_sizes[i].height) / cam.size.height;
                m.gallery_features[i] = m.assign3d(keypoints[i], descriptors[i], image_sizes[i],
                                                   scaledK(cam.K, sx, sy), g.T_world_cam, cloud);
                keypoints[i].clear();
                descriptors[i].release();
            }
        });
    }
    const int64 start = cv::getTickCount();
    for (size_t i = 0; i < n; ++i) {
        const cv::Mat image = m.loadResized(m.gallery[i].path);
        image_sizes[i] = image.size();
        m.features(image, keypoints[i], descriptors[i]);
        m.globalDescriptor(image).copyTo(m.gallery_netvlad.row(static_cast<int>(i)));
        extracted.store(i + 1);
        if ((i + 1) % 20 == 0 || i + 1 == n) {
            std::cout << "Gallery: " << i + 1 << "/" << n << " images ("
                      << cv::format("%.1f s", (cv::getTickCount() - start) / cv::getTickFrequency()) << ")\n";
        }
    }
    for (auto& w : workers) w.join();
}

RelocResult Relocalizer::localize(const cv::Mat& image, const CameraCalibration& camera) const {
    const Impl& m = *impl_;
    if (m.gallery.empty()) throw std::runtime_error("relocalization: empty gallery");
    const int64 start = cv::getTickCount();
    RelocResult result;
    const cv::Mat query = resizeGray(image, m.options.image_scale);
    const cv::Matx33d K = scaledK(camera.K, static_cast<double>(query.cols) / camera.size.width,
                                  static_cast<double>(query.rows) / camera.size.height);

    // Retrieval: cosine similarity of the NetVLAD descriptors.
    const cv::Mat q = m.globalDescriptor(query);
    const cv::Mat similarity = m.gallery_netvlad * q.t();  // n x 1
    std::vector<int> order(m.gallery.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = static_cast<int>(i);
    const size_t top = std::min(order.size(), static_cast<size_t>(std::max(1, m.options.top_k)));
    std::partial_sort(order.begin(), order.begin() + top, order.end(), [&](int a, int b) {
        return similarity.at<float>(a) > similarity.at<float>(b);
    });
    for (size_t i = 0; i < top; ++i) result.ranking.emplace_back(order[i], similarity.at<float>(order[i]));

    std::vector<cv::KeyPoint> kp;
    cv::Mat desc;
    m.features(query, kp, desc);

    // Match with each candidate and resect on its 3D points; keep the best.
    cv::BFMatcher matcher(cv::NORM_L2);
    const poselib::Camera pl_camera("PINHOLE", {K(0, 0), K(1, 1), K(0, 2), K(1, 2)}, query.cols, query.rows);
    for (const auto& [index, sim] : result.ranking) {
        const GalleryFeatures& g = m.gallery_features[index];
        if (g.descriptors.empty() || desc.empty()) continue;
        std::vector<std::vector<cv::DMatch>> knn;
        matcher.knnMatch(desc, g.descriptors, knn, 2);
        std::vector<Eigen::Vector2d> points2D;
        std::vector<Eigen::Vector3d> points3D;
        std::vector<cv::Point2f> qp, gp;
        for (const auto& mm : knn) {
            if (mm.size() < 2 || mm[0].distance >= m.options.ratio_test * mm[1].distance) continue;
            const cv::Point2f& a = kp[mm[0].queryIdx].pt;
            const cv::Vec3d& X = g.points3d[mm[0].trainIdx];
            points2D.emplace_back(a.x, a.y);
            points3D.emplace_back(X[0], X[1], X[2]);
            qp.push_back(a);
            gp.push_back(g.keypoints[mm[0].trainIdx]);
        }
        if (static_cast<int>(points2D.size()) < m.options.min_inliers) {
            result.candidates.push_back({index, sim, static_cast<int>(qp.size()), 0});
            if (result.gallery_index < 0 || static_cast<int>(qp.size()) > result.num_matches) {
                result.gallery_index = index;
                result.similarity = sim;
                result.num_matches = static_cast<int>(qp.size());
                result.query_points = qp;
                result.gallery_points = gp;
                result.inliers.assign(qp.size(), 0);
            }
            continue;
        }
        poselib::RansacOptions ransac;
        ransac.max_reproj_error = m.options.max_reproj_px;
        ransac.max_iterations = 10000;
        ransac.success_prob = 0.9999;
        poselib::BundleOptions bundle;
        bundle.loss_scale = 0.5 * m.options.max_reproj_px;
        poselib::CameraPose pose;
        std::vector<char> inliers;
        const poselib::RansacStats stats =
            poselib::estimate_absolute_pose(points2D, points3D, pl_camera, ransac, bundle, &pose, &inliers);
        const int num_inliers = static_cast<int>(stats.num_inliers);
        result.candidates.push_back({index, sim, static_cast<int>(qp.size()), num_inliers});
        if (num_inliers <= result.num_inliers && result.gallery_index >= 0) continue;
        result.gallery_index = index;
        result.similarity = sim;
        result.num_matches = static_cast<int>(qp.size());
        result.num_inliers = num_inliers;
        result.query_points = qp;
        result.gallery_points = gp;
        result.inliers = inliers;
        cv::Matx44d T_cam_world = cv::Matx44d::eye();
        const Eigen::Matrix3d R = pose.R();
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) T_cam_world(r, c) = R(r, c);
            T_cam_world(r, 3) = pose.t(r);
        }
        result.T_world_cam = T_cam_world.inv();
        result.success = num_inliers >= m.options.min_inliers;
    }
    result.time_ms = (cv::getTickCount() - start) * 1000.0 / cv::getTickFrequency();
    return result;
}

}  // namespace cslam::reloc
