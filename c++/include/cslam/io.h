// File formats shared by the modules. They let each module run as a standalone
// executable: e.g. cslam_odometry writes keyframes, and a standalone
// vloop-detector can read them back later.
#pragma once

#include <fstream>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "cslam/types.h"

namespace cslam {

// One keyframe per file: <dir>/<id, 6 digits>.yml.gz (OpenCV FileStorage).
// Everything except the image is saved.
std::string keyframeFileName(KeyframeId id);
void saveKeyframe(const std::string& dir, const Keyframe& kf);
Keyframe loadKeyframe(const std::string& path);
// All keyframes in `dir`, sorted by id. With `load_images`, the cam0 images are
// read from image_path and scaled by image_scale.
std::vector<KeyframePtr> loadKeyframes(const std::string& dir, bool load_images = false);

// Text trajectory, same format as the Python version:
//   # image_name tx ty tz qw qx qy qz
// one line per pose, camera-to-world (camera centre and orientation in world).
class TrajectoryWriter {
public:
    explicit TrajectoryWriter(const std::string& path);
    void write(const std::string& name, const cv::Matx44d& T_world_cam);

private:
    std::ofstream file_;
};

// Loops, one per line:
//   # query_id match_id query_name match_name similarity verified matches inliers
//   #   tx ty tz qw qx qy qz
// The pose is T_query_match (p_query = T * p_match), only meaningful when
// verified = 1 (identity otherwise).
class LoopWriter {
public:
    explicit LoopWriter(const std::string& path);
    void write(const LoopCandidate& loop, const std::string& query_name,
               const std::string& match_name);

private:
    std::ofstream file_;
};

// Reads a file written by TrajectoryWriter: (image name, T_world_cam) per line.
std::vector<std::pair<std::string, cv::Matx44d>> readTrajectory(const std::string& path);

// GNSS positions, one per line: image_name east north up (ENU, metres). Extra
// columns are ignored; '#' lines skipped. Same format as the Python version.
std::map<std::string, cv::Vec3d> readGnss(const std::string& path);

// One name per line (e.g. keyframes.txt); empty lines and '#' lines skipped.
std::vector<std::string> readNames(const std::string& path);

// Rotation part of T as a unit quaternion [qw, qx, qy, qz].
cv::Vec4d rotationToQuaternion(const cv::Matx44d& T);

// Image folder of a camera ("cam0", "cam1") in a dataset. Two layouts work:
//   dataset/cam0/<image>        (CARLA, colmap-odometry)
//   dataset/cam0/data/<image>   (EuRoC / ASL: pass the mav0/ folder)
// Returns the subfolder relative to dataset/cam: "" or "data".
std::string imageSubdir(const std::string& dataset, const std::string& cam);
// dataset/cam/<imageSubdir>
std::string imageDir(const std::string& dataset, const std::string& cam);

}  // namespace cslam
