// Command-line options of the odometry module, shared by cslam_odometry and
// colmap_slam.
#pragma once

#include <iostream>
#include <string>
#include <vector>

#include <opencv2/highgui.hpp>

#include "cslam/odometry/odometry_module.h"

namespace cslam::cli {

struct OdometryArgs {
    OdometryOptions odometry;
    std::string output_dir = "output";
    bool report = false;
};

inline const char* kOdometryUsage =
    " <dataset_dir> <camera_calibration.yaml> [camera_rig.yaml] [options]\n"
    "\n"
    "  dataset_dir        folder with cam0/ (and cam1/ for stereo) images with matching names\n"
    "  -o, --output DIR   output folder (default: output)\n"
    "  --gui              show matches and trajectory (q / ESC = quit, space = pause)\n"
    "  --delay MS         GUI: wait between frames (default 0)\n"
    "  --scale S          resize images by S before ORB (default 1)\n"
    "  --pnp opencv|poselib  resection solver (default opencv)\n"
    "  --features N       ORB features per image (default 2000)\n"
    "  --sequential       cam0 and cam1 one after the other\n"
    "  --single-core      as --sequential, and OpenCV internal threads off\n"
    "  --kf-translation D new keyframe after moving D (default 1.0, 0 = off)\n"
    "  --kf-rotation DEG  new keyframe after rotating DEG degrees (default 10, 0 = off)\n"
    "  --kf-max-gap N     new keyframe at least every N frames (default 10, 0 = off)\n"
    "  --report           print a timing table at the end\n";

// Returns false (after printing the usage) on invalid arguments.
inline bool parseOdometryArgs(int argc, char** argv, OdometryArgs& a) {
    OdometryOptions& o = a.odometry;
    std::vector<std::string> positional;
    bool ok = true;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const bool has_value = i + 1 < argc;
        try {
            if (arg == "-h" || arg == "--help") ok = false;
            else if (arg == "--gui") o.gui = true;
            else if (arg == "--no-gui") o.gui = false;
            else if (arg == "--report") a.report = true;
            else if (arg == "--sequential") o.parallel_cameras = false;
            else if (arg == "--single-core") o.parallel_cameras = o.opencv_threads = false;
            else if ((arg == "-o" || arg == "--output") && has_value) a.output_dir = argv[++i];
            else if (arg == "--delay" && has_value) o.delay_ms = std::stoi(argv[++i]);
            else if (arg == "--scale" && has_value) o.scale = std::stod(argv[++i]);
            else if (arg == "--pnp" && has_value) o.pnp = argv[++i];
            else if (arg == "--features" && has_value) o.num_features = std::stoi(argv[++i]);
            else if (arg == "--kf-translation" && has_value) o.kf_min_translation = std::stod(argv[++i]);
            else if (arg == "--kf-rotation" && has_value) o.kf_min_rotation_deg = std::stod(argv[++i]);
            else if (arg == "--kf-max-gap" && has_value) o.kf_max_frame_gap = std::stoi(argv[++i]);
            else if (!arg.empty() && arg[0] == '-') {
                std::cerr << "Unknown option or missing value: " << arg << "\n";
                ok = false;
            } else positional.push_back(arg);
        } catch (const std::exception&) {
            std::cerr << "Invalid value for " << arg << "\n";
            ok = false;
        }
    }
    if (positional.size() < 2 || positional.size() > 3) ok = false;
    if (!ok) {
        std::cerr << "Usage: " << argv[0] << kOdometryUsage;
        return false;
    }
    o.dataset_dir = positional[0];
    o.calibration_file = positional[1];
    if (positional.size() == 3) o.rig_file = positional[2];
    return true;
}

inline void printFrame(const FrameResult& r) {
    const cv::Matx44d& T = r.T_world_cam;
    std::cout << r.name << ": " << r.num_points << " triangulated points, " << r.num_inliers
              << " inliers, position [" << T(0, 3) << ", " << T(1, 3) << ", " << T(2, 3) << "] ("
              << r.status << ")";
    if (r.is_keyframe) std::cout << " -> keyframe " << r.keyframe_id;
    std::cout << "\n";
}

}  // namespace cslam::cli
