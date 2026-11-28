#include "cslam/io.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <sstream>
#include <stdexcept>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace fs = std::filesystem;

namespace cslam {

std::string keyframeFileName(KeyframeId id) {
    std::ostringstream name;
    name << std::setw(6) << std::setfill('0') << id << ".yml.gz";
    return name.str();
}

void saveKeyframe(const std::string& dir, const Keyframe& kf) {
    fs::create_directories(dir);
    const std::string path = (fs::path(dir) / keyframeFileName(kf.id)).string();
    cv::FileStorage file(path, cv::FileStorage::WRITE);
    if (!file.isOpened()) throw std::runtime_error("Cannot write " + path);
    file << "id" << static_cast<int>(kf.id)
         << "frame_index" << static_cast<int>(kf.frame_index)
         << "name" << kf.name
         << "image_path" << kf.image_path
         << "image_scale" << kf.image_scale
         << "image_size" << kf.image_size
         << "K" << cv::Mat(kf.K)
         << "T_world_cam" << cv::Mat(kf.T_world_cam)
         << "keypoints" << kf.keypoints
         << "descriptors" << kf.descriptors;
}

Keyframe loadKeyframe(const std::string& path) {
    cv::FileStorage file(path, cv::FileStorage::READ);
    if (!file.isOpened()) throw std::runtime_error("Cannot read " + path);
    Keyframe kf;
    kf.id = static_cast<KeyframeId>(static_cast<int>(file["id"]));
    kf.frame_index = static_cast<std::size_t>(static_cast<int>(file["frame_index"]));
    file["name"] >> kf.name;
    file["image_path"] >> kf.image_path;
    file["image_scale"] >> kf.image_scale;
    file["image_size"] >> kf.image_size;
    cv::Mat K, T;
    file["K"] >> K;
    file["T_world_cam"] >> T;
    kf.K = cv::Matx33d(K);
    kf.T_world_cam = cv::Matx44d(T);
    cv::read(file["keypoints"], kf.keypoints);
    file["descriptors"] >> kf.descriptors;
    return kf;
}

std::vector<KeyframePtr> loadKeyframes(const std::string& dir, bool load_images) {
    std::vector<std::string> paths;
    for (const auto& entry : fs::directory_iterator(dir)) {
        const std::string name = entry.path().filename().string();
        if (name.size() > 7 && name.compare(name.size() - 7, 7, ".yml.gz") == 0) {
            paths.push_back(entry.path().string());
        }
    }
    std::sort(paths.begin(), paths.end());  // zero-padded ids: sorted by id

    std::vector<KeyframePtr> keyframes;
    for (const auto& path : paths) {
        auto kf = std::make_shared<Keyframe>(loadKeyframe(path));
        if (load_images) {
            kf->image = cv::imread(kf->image_path, cv::IMREAD_GRAYSCALE);
            if (kf->image.empty()) throw std::runtime_error("Cannot read " + kf->image_path);
            if (kf->image_scale != 1.0) {
                cv::resize(kf->image, kf->image, cv::Size(), kf->image_scale, kf->image_scale,
                           cv::INTER_AREA);
            }
        }
        keyframes.push_back(std::move(kf));
    }
    return keyframes;
}

cv::Vec4d rotationToQuaternion(const cv::Matx44d& T) {
    // Shepperd's method: pick the largest of w, x, y, z for numerical stability.
    const double r00 = T(0, 0), r11 = T(1, 1), r22 = T(2, 2);
    const double trace = r00 + r11 + r22;
    double w, x, y, z;
    if (trace > 0) {
        const double s = 2.0 * std::sqrt(1.0 + trace);
        w = 0.25 * s;
        x = (T(2, 1) - T(1, 2)) / s;
        y = (T(0, 2) - T(2, 0)) / s;
        z = (T(1, 0) - T(0, 1)) / s;
    } else if (r00 > r11 && r00 > r22) {
        const double s = 2.0 * std::sqrt(1.0 + r00 - r11 - r22);
        w = (T(2, 1) - T(1, 2)) / s;
        x = 0.25 * s;
        y = (T(0, 1) + T(1, 0)) / s;
        z = (T(0, 2) + T(2, 0)) / s;
    } else if (r11 > r22) {
        const double s = 2.0 * std::sqrt(1.0 + r11 - r00 - r22);
        w = (T(0, 2) - T(2, 0)) / s;
        x = (T(0, 1) + T(1, 0)) / s;
        y = 0.25 * s;
        z = (T(1, 2) + T(2, 1)) / s;
    } else {
        const double s = 2.0 * std::sqrt(1.0 + r22 - r00 - r11);
        w = (T(1, 0) - T(0, 1)) / s;
        x = (T(0, 2) + T(2, 0)) / s;
        y = (T(1, 2) + T(2, 1)) / s;
        z = 0.25 * s;
    }
    if (w < 0) { w = -w; x = -x; y = -y; z = -z; }  // same rotation, w >= 0
    const double n = std::sqrt(w * w + x * x + y * y + z * z);
    return {w / n, x / n, y / n, z / n};
}

LoopWriter::LoopWriter(const std::string& path) : file_(path) {
    if (!file_) throw std::runtime_error("Cannot write " + path);
    file_ << "# query_id match_id query_name match_name similarity verified matches inliers"
             " tx ty tz qw qx qy qz\n";
}

void LoopWriter::write(const LoopCandidate& loop, const std::string& query_name,
                       const std::string& match_name) {
    const cv::Matx44d& T = loop.T_query_match;
    const cv::Vec4d q = rotationToQuaternion(T);
    file_ << loop.query << ' ' << loop.match << ' ' << query_name << ' ' << match_name << ' '
          << std::fixed << std::setprecision(4) << loop.score << ' ' << (loop.verified ? 1 : 0)
          << ' ' << loop.num_matches << ' ' << loop.num_inliers << std::setprecision(6) << ' '
          << T(0, 3) << ' ' << T(1, 3) << ' ' << T(2, 3) << ' ' << q[0] << ' ' << q[1] << ' '
          << q[2] << ' ' << q[3] << std::defaultfloat << '\n';
    file_.flush();
}

std::vector<std::pair<std::string, cv::Matx44d>> readTrajectory(const std::string& path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("Cannot read " + path);
    std::vector<std::pair<std::string, cv::Matx44d>> poses;
    std::string line;
    while (std::getline(file, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream s(line);
        std::string name;
        double tx, ty, tz, w, x, y, z;
        if (!(s >> name >> tx >> ty >> tz >> w >> x >> y >> z)) {
            throw std::runtime_error("Bad line in " + path + ": " + line);
        }
        const double n = std::sqrt(w * w + x * x + y * y + z * z);
        w /= n; x /= n; y /= n; z /= n;
        const cv::Matx44d T(1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), tx,
                            2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), ty,
                            2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y), tz,
                            0, 0, 0, 1);
        poses.emplace_back(name, T);
    }
    return poses;
}

std::map<std::string, cv::Vec3d> readGnss(const std::string& path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("Cannot read " + path);
    std::map<std::string, cv::Vec3d> gnss;
    std::string line;
    while (std::getline(file, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream s(line);
        std::string name;
        double e, n, u;
        if (!(s >> name >> e >> n >> u)) throw std::runtime_error("Bad line in " + path + ": " + line);
        gnss[name] = {e, n, u};
    }
    return gnss;
}

std::vector<std::string> readNames(const std::string& path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("Cannot read " + path);
    std::vector<std::string> names;
    std::string line;
    while (std::getline(file, line)) {
        std::istringstream s(line);
        std::string name;
        if (s >> name && name[0] != '#') names.push_back(name);
    }
    return names;
}

std::string imageSubdir(const std::string& dataset, const std::string& cam) {
    return fs::is_directory(fs::path(dataset) / cam / "data") ? "data" : "";
}

std::string imageDir(const std::string& dataset, const std::string& cam) {
    return (fs::path(dataset) / cam / imageSubdir(dataset, cam)).string();
}

TrajectoryWriter::TrajectoryWriter(const std::string& path) : file_(path) {
    if (!file_) throw std::runtime_error("Cannot write " + path);
    // 9 decimals: mono steps can be tiny (arbitrary units, scale drift).
    file_ << "# image_name tx ty tz qw qx qy qz\n" << std::fixed << std::setprecision(9);
}

void TrajectoryWriter::write(const std::string& name, const cv::Matx44d& T_world_cam) {
    const cv::Vec4d q = rotationToQuaternion(T_world_cam);
    file_ << name << ' ' << T_world_cam(0, 3) << ' ' << T_world_cam(1, 3) << ' '
          << T_world_cam(2, 3) << ' ' << q[0] << ' ' << q[1] << ' ' << q[2] << ' ' << q[3]
          << '\n';
    file_.flush();  // keep the file usable if the run is interrupted
}

}  // namespace cslam
