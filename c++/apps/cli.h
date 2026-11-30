// Command-line options shared by the executables.
#pragma once

#include <functional>
#include <iostream>
#include <string>
#include <vector>

#include <opencv2/highgui.hpp>

#include "cslam/io.h"
#include "cslam/odometry/odometry_module.h"
#include "cslam/pgo/pose_graph.h"
#include "cslam/vloop/vloop_detector.h"

namespace cslam::cli {

inline const char* kCommonUsage =
    "  -o, --output DIR   output folder (default: output)\n"
    "  --gui              show the windows (q / ESC = quit, space = pause)\n";

inline const char* kOdometryUsage =
    "odometry:\n"
    "  --first-frame N    first image to process (0-based index in cam0/, default 0)\n"
    "  --last-frame N     last image to process, inclusive (default: the last one)\n"
    "  --delay MS        GUI: wait between frames (default 0)\n"
    "  --scale S          resize images by S before feature extraction (default 1)\n"
    "  --pnp opencv|poselib  resection solver (default opencv)\n"
    "  --detector orb|sift|aliked|xfeat|superpoint  local features (default orb).\n"
    "                     sift: OpenCV SIFT, slower. aliked, xfeat, superpoint (open-source\n"
    "                     weights): learned, ONNX Runtime (GPU)\n"
    "  --features N       features per image (default 2000)\n"
    "  --models DIR       ONNX models of the learned features (default: colmap-odometry's\n"
    "                     c++/models, exported with its models/export_models.sh)\n"
    "  --feature-device D learned features on cuda (default, CPU fallback) or cpu\n"
    "  --geometric-check  verify stereo / mono matches with a RANSAC essential matrix\n"
    "                     (OpenCV, camera model) before triangulation (default off)\n"
    "  --sequential       cam0 and cam1 one after the other\n"
    "  --single-core      as --sequential, and OpenCV internal threads off\n"
    "  --kf-translation D new keyframe after moving D (default 1.0, 0 = off)\n"
    "  --kf-rotation DEG  new keyframe after rotating DEG degrees (default 10, 0 = off)\n"
    "  --kf-max-gap N     new keyframe at least every N frames (default 10, 0 = off)\n"
    "  mono only, constant-velocity check (pose rejected -> predicted pose used):\n"
    "  --no-motion-check  off\n"
    "  --cv-max-rot DEG   max rotation difference from the prediction (default 10)\n"
    "  --cv-max-trans F   max position difference, fraction of the predicted step\n"
    "                     (default 0.7)\n"
    "  --report           print a timing table at the end\n";

inline const char* kVLoopUsage =
    "vloop-detector:\n"
    "  --netvlad FILE     NetVLAD ONNX model (default models/netvlad_pitts30k.onnx)\n"
    "  --vloop-device D   cuda (default, CPU fallback if no GPU) or cpu\n"
    "  --vloop-scale S    NetVLAD input = keyframe image resized by S (default 0.5)\n"
    "  --vloop-threads N  NetVLAD CPU threads, on the CPU (default 4, 0 = all cores)\n"
    "  --loop-similarity S  cosine similarity for a tentative loop (default 0.45)\n"
    "  --loop-exclude N   never match the last N keyframes (default 30)\n"
    "  --vloop-color      NetVLAD on the colour image read from disk (default: the\n"
    "                     grayscale keyframe image in memory)\n"
    "  --no-verify        keep loops tentative (no local matching + resection)\n"
    "  --loop-inliers N   resection inliers for a verified loop (default 20)\n"
    "  --loop-reproj PX   resection RANSAC threshold in pixels (default 2)\n";

inline const char* kPoseGraphUsage =
    "pose graph (standard deviations of the relative-pose observations):\n"
    "  --odom-sigma-rot R    odometry rotation, rad (default 0.01)\n"
    "  --odom-sigma-trans T  odometry translation, m (default 0.05)\n"
    "  --loop-sigma-rot R    loop rotation, rad (default 0.02)\n"
    "  --loop-sigma-trans T  loop translation, m (default 0.1)\n"
    "  --loop-cauchy C       robust kernel scale for loops, 0 = none (default 1)\n"
    "  --gnss FILE           GNSS positions of the images (image_name east north up),\n"
    "                        used for the keyframes that have one\n"
    "  --gnss-sigma S        GNSS position, m (default 0.5)\n"
    "  --gnss-huber H        robust kernel scale for GNSS, 0 = none (default 3)\n"
    "  mono only (scale-aware pose graph, automatic in colmap_slam for mono):\n"
    "  --odom-rel-trans F    odometry translation sigma, fraction of the step (default 0.05)\n"
    "  --odom-sigma-scale S  per-frame drift of the log-scale (default 0.05)\n";

// Parses one option at argv[i]; advances i past its value. Returns false if
// `arg` is not one of these options.
using OptionParser = std::function<bool(const std::string& arg, int& i)>;

struct CommonArgs {
    std::string output_dir = "output";
    bool gui = false;
};

inline OptionParser commonOptions(int argc, char** argv, CommonArgs& a) {
    return [=, &a](const std::string& arg, int& i) {
        const bool v = i + 1 < argc;
        if (arg == "--gui") a.gui = true;
        else if (arg == "--no-gui") a.gui = false;
        else if ((arg == "-o" || arg == "--output") && v) a.output_dir = argv[++i];
        else return false;
        return true;
    };
}

inline OptionParser odometryOptions(int argc, char** argv, OdometryOptions& o, bool& report) {
    return [=, &o, &report](const std::string& arg, int& i) {
        const bool v = i + 1 < argc;
        if (arg == "--report") report = true;
        else if (arg == "--sequential") o.parallel_cameras = false;
        else if (arg == "--single-core") o.parallel_cameras = o.opencv_threads = false;
        else if (arg == "--first-frame" && v) o.first_frame = std::stoi(argv[++i]);
        else if (arg == "--last-frame" && v) o.last_frame = std::stoi(argv[++i]);
        else if (arg == "--delay" && v) o.delay_ms = std::stoi(argv[++i]);
        else if (arg == "--scale" && v) o.scale = std::stod(argv[++i]);
        else if (arg == "--pnp" && v) o.pnp = argv[++i];
        else if (arg == "--features" && v) o.num_features = std::stoi(argv[++i]);
        else if (arg == "--detector" && v) o.detector = argv[++i];
        else if (arg == "--models" && v) o.models_dir = argv[++i];
        else if (arg == "--feature-device" && v) o.feature_device = argv[++i];
        else if (arg == "--geometric-check") o.geometric_check = true;
        else if (arg == "--kf-translation" && v) o.kf_min_translation = std::stod(argv[++i]);
        else if (arg == "--kf-rotation" && v) o.kf_min_rotation_deg = std::stod(argv[++i]);
        else if (arg == "--kf-max-gap" && v) o.kf_max_frame_gap = std::stoi(argv[++i]);
        else if (arg == "--no-motion-check") o.motion_check = false;
        else if (arg == "--cv-max-rot" && v) o.cv_max_rotation_deg = std::stod(argv[++i]);
        else if (arg == "--cv-max-trans" && v) o.cv_max_translation = std::stod(argv[++i]);
        else return false;
        return true;
    };
}

inline OptionParser vloopOptions(int argc, char** argv, VLoopOptions& o) {
    return [=, &o](const std::string& arg, int& i) {
        const bool v = i + 1 < argc;
        if (arg == "--netvlad" && v) o.model_path = argv[++i];
        else if (arg == "--vloop-device" && v) o.device = argv[++i];
        else if (arg == "--vloop-scale" && v) o.image_scale = std::stod(argv[++i]);
        else if (arg == "--vloop-threads" && v) o.num_threads = std::stoi(argv[++i]);
        else if (arg == "--loop-similarity" && v) o.min_similarity = std::stod(argv[++i]);
        else if (arg == "--loop-exclude" && v) o.exclude_recent = std::stoi(argv[++i]);
        else if (arg == "--vloop-color") o.color_from_disk = true;
        else if (arg == "--no-verify") o.verify = false;
        else if (arg == "--loop-inliers" && v) o.min_inliers = std::stoi(argv[++i]);
        else if (arg == "--loop-reproj" && v) o.max_reproj_error = std::stod(argv[++i]);
        else return false;
        return true;
    };
}

inline OptionParser poseGraphOptions(int argc, char** argv, PoseGraphOptions& o,
                                     std::string& gnss_file) {
    return [=, &o, &gnss_file](const std::string& arg, int& i) {
        const bool v = i + 1 < argc;
        if (arg == "--gnss" && v) gnss_file = argv[++i];
        else if (arg == "--gnss-sigma" && v) o.gnss_sigma = std::stod(argv[++i]);
        else if (arg == "--gnss-huber" && v) o.gnss_huber = std::stod(argv[++i]);
        else if (arg == "--odom-rel-trans" && v) o.odom_rel_trans = std::stod(argv[++i]);
        else if (arg == "--odom-sigma-scale" && v) o.odom_sigma_scale = std::stod(argv[++i]);
        else if (arg == "--odom-sigma-rot" && v) o.odom_sigma_rot = std::stod(argv[++i]);
        else if (arg == "--odom-sigma-trans" && v) o.odom_sigma_trans = std::stod(argv[++i]);
        else if (arg == "--loop-sigma-rot" && v) o.loop_sigma_rot = std::stod(argv[++i]);
        else if (arg == "--loop-sigma-trans" && v) o.loop_sigma_trans = std::stod(argv[++i]);
        else if (arg == "--loop-cauchy" && v) o.loop_cauchy = std::stod(argv[++i]);
        else return false;
        return true;
    };
}

// Runs the parsers over argv; arguments that are not options are positional.
// Returns false (after printing `usage`) on errors, --help, or when the number
// of positional arguments is outside [min_positional, max_positional].
inline bool parse(int argc, char** argv, const std::vector<OptionParser>& parsers,
                  std::vector<std::string>& positional, size_t min_positional,
                  size_t max_positional, const std::string& usage) {
    bool ok = true;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") { ok = false; continue; }
        bool consumed = false;
        try {
            for (const auto& p : parsers) {
                if (p(arg, i)) { consumed = true; break; }
            }
        } catch (const std::exception&) {
            std::cerr << "Invalid value for " << arg << "\n";
            ok = false;
            continue;
        }
        if (consumed) continue;
        if (!arg.empty() && arg[0] == '-') {
            std::cerr << "Unknown option or missing value: " << arg << "\n";
            ok = false;
        } else {
            positional.push_back(arg);
        }
    }
    if (positional.size() < min_positional || positional.size() > max_positional) ok = false;
    if (!ok) std::cerr << "Usage: " << argv[0] << usage;
    return ok;
}

inline void printFrame(const FrameResult& r) {
    const cv::Matx44d& T = r.T_world_cam;
    std::cout << r.name << ": " << r.num_points << " triangulated points, " << r.num_inliers
              << " inliers, position [" << T(0, 3) << ", " << T(1, 3) << ", " << T(2, 3) << "] ("
              << r.status << ")";
    if (r.is_keyframe) std::cout << " -> keyframe " << r.keyframe_id;
    std::cout << "\n";
}

inline void printLoop(const LoopCandidate& loop, const std::string& query_name,
                      const std::string& match_name) {
    std::cout << (loop.verified ? "Verified loop" : "Tentative loop") << ": keyframe " << loop.query
              << " (" << query_name << ") <-> " << loop.match << " (" << match_name
              << "), similarity " << loop.score << ", matches " << loop.num_matches << ", inliers "
              << loop.num_inliers;
    if (loop.verified) {
        const cv::Matx44d& T = loop.T_query_match;
        std::cout << ", t = [" << T(0, 3) << ", " << T(1, 3) << ", " << T(2, 3) << "]";
    }
    std::cout << "\n";
}

// Keeps the windows open until a key is pressed.
inline void waitForKey() {
    std::cout << "Press any key in a window to close.\n";
    cv::waitKey(0);
}

}  // namespace cslam::cli
