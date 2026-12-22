#include "cslam/odometry/odometry_module.h"
#include "cslam/io.h"

#include <atomic>
#include <cmath>
#include <iostream>
#include <optional>

// ---------------------------------------------------------- colmap-odometry --
// colmap-odometry's C++ version is a single source file with its own main(),
// third_party/colmap-odometry/c++/src/matching.cpp. It is compiled here
// unchanged, inside a namespace and with main() renamed, so this module can use
// its classes (StereoOdometry, MonoOdometry, loadFrame, ...) without copying it.
//
// Every header that file includes is included first, outside the namespace, so
// its own #includes are no-ops (include guards) and only its code ends up in
// cslam::colmap_odometry.
#include <algorithm>
#include <array>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <PoseLib/poselib.h>
#include <opencv2/opencv.hpp>

#ifdef COLMAP_ODOMETRY_WITH_ONNX  // ALIKED / XFeat (deep_features.h)
#include <dlfcn.h>
#include <onnxruntime_cxx_api.h>
#endif

namespace cslam::colmap_odometry {
#define main colmap_odometry_main
#include "matching.cpp"
#undef main
}  // namespace cslam::colmap_odometry

namespace cslam {

namespace co = colmap_odometry;

namespace {

double rotationAngleDeg(const cv::Matx44d& T) {
    const double c = std::clamp((T(0, 0) + T(1, 1) + T(2, 2) - 1.0) / 2.0, -1.0, 1.0);
    return std::acos(c) * 180.0 / CV_PI;
}

}  // namespace

struct OdometryModule::Impl {
    explicit Impl(const OdometryOptions& o) : options(o) {
        if (options.scale <= 0.0) throw std::runtime_error("scale must be > 0");
        if (options.num_features <= 0) throw std::runtime_error("num_features must be > 0");
        if (options.pnp != "opencv" && options.pnp != "poselib") {
            throw std::runtime_error("pnp must be opencv or poselib");
        }

        streaming = options.dataset_dir.empty();
        if (streaming) {
            mono = options.rig_file.empty();  // images come from process()
        } else {
            listDataset();
        }

        solver = options.pnp == "poselib" ? co::PnPSolver::PoseLib : co::PnPSolver::OpenCV;
        initOdometry();
    }

    // Images of dataset_dir (not streaming): names, subdir, mono.
    void listDataset() {
        dataset = options.dataset_dir;
        // dataset/cam0/<image> or dataset/cam0/data/<image> (EuRoC). colmap-odometry
        // loads dataset/cam0/<name>, so it gets "data/<image>" in the second case.
        subdir = imageSubdir(options.dataset_dir, "cam0");
        names = co::listImages(imageDir(options.dataset_dir, "cam0"));
        if (names.empty()) {
            throw std::runtime_error("No images found in " + imageDir(options.dataset_dir, "cam0"));
        }
        const int count = static_cast<int>(names.size());
        const int last = options.last_frame < 0 ? count - 1 : std::min(options.last_frame, count - 1);
        if (options.first_frame < 0 || options.first_frame > last) {
            throw std::runtime_error("Frame interval " + std::to_string(options.first_frame) + ".." +
                                     std::to_string(options.last_frame) + " is outside 0.." +
                                     std::to_string(count - 1));
        }
        first_index = static_cast<std::size_t>(options.first_frame);
        names = std::vector<std::string>(names.begin() + first_index, names.begin() + last + 1);
        mono = co::listImages(imageDir(options.dataset_dir, "cam1")).empty();
        if (!mono && options.rig_file.empty()) {
            throw std::runtime_error("cam1/ found (stereo): a camera rig file is required");
        }
        if (!mono && imageSubdir(options.dataset_dir, "cam1") != subdir) {
            throw std::runtime_error("cam0 and cam1 have different folder layouts");
        }
    }

    // Calibration, feature detectors and colmap-odometry.
    void initOdometry() {
        if (!options.opencv_threads) cv::setNumThreads(1);
        calib = co::loadCalibration(options.calibration_file, mono ? "" : options.rig_file,
                                    options.scale);
        feature_type = co::parseFeatureType(options.detector);  // throws if not orb / sift
        const std::string models_dir =
            options.models_dir.empty() ? co::kDefaultModelsDir : options.models_dir;
        detector0 = co::createDetector(feature_type, options.num_features, models_dir,
                                       options.feature_device);
        detector1 = mono ? detector0  // unused in mono
                         : co::createDetector(feature_type, options.num_features, models_dir,
                                              options.feature_device);
        stereo_vo.emplace(calib, solver, timings, options.geometric_check);
        mono_vo.emplace(calib.K0, solver, timings, calib.dist0, options.geometric_check);

        timings.declare({"frame total", "load + features (all cameras)", "image load + resize (per img)",
                         "feature extraction (per img)", "temporal matching", "PnP RANSAC (opencv)",
                         "PnP RANSAC (poselib)", "essential matrix (mono init)",
                         "stereo matching", "two-view matching (mono)",
                         "geometric verification (essential)", "triangulation + filtering",
                         "visualization"});
    }

    // Streaming: as colmap-odometry's processImage() for an image in memory:
    // grayscale, resize by `scale`, features. The image is copied (keyframes
    // keep it, the caller may reuse its buffer).
    void extractFeatures(const cv::Mat& in, cv::Feature2D& detector, cv::Mat& img,
                         std::vector<cv::KeyPoint>& kp, cv::Mat& desc) {
        {
            co::ScopedTimer t(timings, "image load + resize (per img)");
            if (in.depth() != CV_8U) throw std::runtime_error("process(): images must be 8-bit");
            if (in.channels() == 1) img = in.clone();
            else if (in.channels() == 3) cv::cvtColor(in, img, cv::COLOR_BGR2GRAY);
            else if (in.channels() == 4) cv::cvtColor(in, img, cv::COLOR_BGRA2GRAY);
            else throw std::runtime_error("process(): images must have 1, 3 or 4 channels");
            if (options.scale != 1.0) {
                cv::resize(img, img, cv::Size(), options.scale, options.scale, cv::INTER_AREA);
            }
        }
        co::ScopedTimer t(timings, "feature extraction (per img)");
        detector.detectAndCompute(img, cv::noArray(), kp, desc);
    }

    // One frame with its images and features loaded: colmap-odometry step,
    // motion model, keyframe selection, callbacks. Shared by run() and process().
    FrameResult track(co::Frame& frame, std::size_t frame_index, int64 start_ticks,
                      const OdometryCallbacks& callbacks, co::StepResult& step) {
        step = mono ? mono_vo->process(frame) : stereo_vo->process(frame);

        FrameResult r;
        r.time_ms = (cv::getTickCount() - start_ticks) * 1000.0 / cv::getTickFrequency();
        r.frame_index = frame_index;
        r.name = frame.name;
        r.T_world_cam = step.T_world_cam;
        r.pose_updated = step.pose_updated;
        r.status = step.status;
        r.num_points = step.num_points;
        r.num_inliers = step.num_inliers;
        applyMotionModel(r);

        ++frames_since_kf;
        if (isKeyframe(r)) {
            r.is_keyframe = true;
            r.keyframe_id = next_kf_id;
            KeyframePtr kf = makeKeyframe(frame, step, r);
            ++next_kf_id;
            last_kf_pose = r.T_world_cam;
            frames_since_kf = 0;
            if (callbacks.on_keyframe) callbacks.on_keyframe(std::move(kf));
        }
        if (callbacks.on_frame) callbacks.on_frame(r);
        return r;
    }

    // First image, then whenever the pose moved enough since the last keyframe.
    bool isKeyframe(const FrameResult& r) const {
        if (!last_kf_pose) return true;
        if (!r.pose_updated) return false;  // never publish a pose that was only kept
        const cv::Matx44d T_kf_curr = last_kf_pose->inv() * r.T_world_cam;
        const double translation = std::hypot(T_kf_curr(0, 3), T_kf_curr(1, 3), T_kf_curr(2, 3));
        return (options.kf_min_translation > 0 && translation >= options.kf_min_translation) ||
               (options.kf_min_rotation_deg > 0 &&
                rotationAngleDeg(T_kf_curr) >= options.kf_min_rotation_deg) ||
               (options.kf_max_frame_gap > 0 && frames_since_kf >= options.kf_max_frame_gap);
    }

    // Mono: constant-velocity check of the pose of r (needs the two previous
    // poses). Replaces a rejected or lost pose by the prediction, also inside
    // colmap-odometry. Updates the pose history.
    void applyMotionModel(FrameResult& r) {
        if (mono && options.motion_check && pose_n1 && pose_n2) {
            const cv::Matx44d velocity = pose_n2->inv() * *pose_n1;  // motion n-2 -> n-1
            const cv::Matx44d predicted = *pose_n1 * velocity;
            const double step = std::hypot(velocity(0, 3), velocity(1, 3), velocity(2, 3));
            const cv::Matx44d diff = predicted.inv() * r.T_world_cam;
            const double rotation = rotationAngleDeg(diff);
            const double translation = std::hypot(diff(0, 3), diff(1, 3), diff(2, 3)) /
                                       std::max(step, 1e-12);
            std::string reason;
            if (!r.pose_updated) {
                reason = "lost";
            } else if (rotation > options.cv_max_rotation_deg) {
                reason = cv::format("rotation off by %.1f deg", rotation);
            } else if (translation > options.cv_max_translation) {
                reason = cv::format("position off by %.2f steps", translation);
            }
            if (!reason.empty()) {
                r.T_world_cam = predicted;
                r.pose_updated = false;  // a guess: weak edge in the pose graph, never a keyframe
                r.constant_velocity = true;
                r.status = "constant velocity (" + reason + ")";
                mono_vo->setLastPose(predicted);
                ++num_constant_velocity;
            }
        }
        pose_n2 = pose_n1;
        pose_n1 = r.T_world_cam;
    }

    KeyframePtr makeKeyframe(const co::Frame& f, const co::StepResult& step,
                             const FrameResult& r) const {
        auto kf = std::make_shared<Keyframe>();
        kf->id = next_kf_id;
        kf->frame_index = r.frame_index;
        kf->name = r.name;
        // Streaming: no file on disk.
        kf->image_path = streaming ? std::string() : (dataset / "cam0" / subdir / r.name).string();
        kf->image_scale = options.scale;
        kf->T_world_cam = r.T_world_cam;
        kf->K = calib.K0;
        kf->dist = calib.dist0;
        kf->image_size = f.img0.size();
        kf->keypoints = f.kp0;
        kf->descriptors = f.desc0;  // shared, never modified after this frame
        kf->image = f.img0;
        // Stereo: the points colmap-odometry triangulated for this frame (cam0
        // frame), with the cam0 keypoint of each. Not recomputed here.
        if (!mono && step.points3d.size() == step.matches.size()) {
            kf->points3d = step.points3d;
            kf->point_keypoints.reserve(step.matches.size());
            for (const auto& m : step.matches) kf->point_keypoints.push_back(m.queryIdx);
        }
        return kf;
    }

    OdometryOptions options;
    bool streaming = false;          // dataset_dir empty: images from process()
    std::size_t next_stream_index = 0;  // streaming: frame_index of the next frame
    cv::Size stream_image_size;      // streaming: size of the first (scaled) cam0 image
    std::filesystem::path dataset;
    std::vector<std::string> names;  // images to process (the selected interval)
    std::string subdir;              // "" or "data" (EuRoC): dataset/cam0/subdir/name
    std::size_t first_index = 0;     // index of names[0] in the whole sequence
    bool mono = false;
    co::PnPSolver solver = co::PnPSolver::OpenCV;
    co::Calibration calib;
    co::Timings timings;
    co::FeatureType feature_type = co::FeatureType::ORB;
    cv::Ptr<cv::Feature2D> detector0, detector1;  // one per camera (not thread-safe)
    std::optional<co::StereoOdometry> stereo_vo;  // hold references to calib and timings
    std::optional<co::MonoOdometry> mono_vo;

    std::atomic<bool> stop_requested{false};
    std::optional<cv::Matx44d> last_kf_pose;
    int frames_since_kf = 0;
    KeyframeId next_kf_id = 0;
    std::optional<cv::Matx44d> pose_n1, pose_n2;  // mono: output poses of frames n-1, n-2
    std::size_t num_constant_velocity = 0;
};

OdometryModule::OdometryModule(const OdometryOptions& options)
    : impl_(std::make_unique<Impl>(options)) {}

OdometryModule::~OdometryModule() = default;

void OdometryModule::stop() { impl_->stop_requested = true; }

bool OdometryModule::isMono() const { return impl_->mono; }

cv::Size OdometryModule::imageSize() const {
    if (impl_->streaming) return impl_->stream_image_size;
    const cv::Mat first = cv::imread((impl_->dataset / "cam0" / impl_->subdir / impl_->names.front()).string(),
                                     cv::IMREAD_GRAYSCALE);
    if (first.empty()) return {};
    return {cvRound(first.cols * impl_->options.scale), cvRound(first.rows * impl_->options.scale)};
}

void OdometryModule::printTimings() const { impl_->timings.print("frame total"); }

std::size_t OdometryModule::run(const OdometryCallbacks& callbacks) {
    Impl& m = *impl_;
    const OdometryOptions& o = m.options;
    if (m.streaming) throw std::runtime_error("run() needs dataset_dir (streaming: use process())");
    std::cout << "Images: " << m.names.size() << " (" << m.names.front() << " .. "
              << m.names.back() << "), scale: " << o.scale << ", mode: "
              << (m.mono ? "mono (arbitrary scale)" : "stereo") << ", PnP: " << o.pnp
              << ", " << co::featureName(m.feature_type) << " features: " << o.num_features
              << "\n";

    const std::string matches_window = m.mono ? "temporal matches (cam0 n-1 | cam0 n)"
                                              : "stereo matches (cam0 | cam1)";
    if (o.gui) cv::namedWindow(matches_window, cv::WINDOW_NORMAL);
    bool paused = false;
    std::size_t processed = 0;

    for (std::size_t i = 0; i < m.names.size() && !m.stop_requested; ++i) {
        const std::string& name = m.names[i];
        cv::TickMeter timer;
        timer.start();
        const int64 start_ticks = cv::getTickCount();

        co::Frame frame;
        const std::string path_name = m.subdir.empty() ? name : m.subdir + "/" + name;
        // Raw keypoints: colmap-odometry applies the camera model (OPENCV) itself.
        if (!co::loadFrame(m.dataset, path_name, o.scale, m.mono, o.parallel_cameras,
                           *m.detector0, *m.detector1, m.timings, frame)) {
            std::cerr << "Skipping " << name << " (image missing or unreadable)\n";
            continue;
        }
        frame.name = name;
        co::StepResult step;
        const FrameResult r = m.track(frame, m.first_index + i, start_ticks, callbacks, step);
        ++processed;

        if (o.gui) {
            co::ScopedTimer t(m.timings, "visualization");
            cv::Mat canvas;
            cv::drawMatches(step.img_a, step.kp_a, step.img_b, step.kp_b, step.matches, canvas);
            cv::putText(canvas,
                        name + "  3D pts: " + std::to_string(r.num_points) +
                            "  inliers: " + std::to_string(r.num_inliers) + "  " + r.status +
                            (r.is_keyframe ? "  [KF " + std::to_string(r.keyframe_id) + "]" : ""),
                        {30, 60}, cv::FONT_HERSHEY_SIMPLEX, 1.5, {0, 255, 255}, 3);
            cv::imshow(matches_window, canvas);
        }

        timer.stop();
        m.timings.add("frame total", timer.getTimeMilli());

        if (!o.gui) continue;
        const int key = paused ? cv::waitKey(0)
                               : (o.delay_ms > 0 ? cv::waitKey(o.delay_ms) : cv::pollKey());
        if (key == ' ') paused = !paused;
        if (key == 'q' || key == 27) stop();
    }
    if (m.mono && o.motion_check) {
        std::cout << "Constant-velocity model: " << m.num_constant_velocity << " of " << processed
                  << " poses replaced\n";
    }
    return processed;
}

FrameResult OdometryModule::process(const cv::Mat& img0, const cv::Mat& img1,
                                    const std::string& name, const OdometryCallbacks& callbacks) {
    Impl& m = *impl_;
    if (!m.streaming) throw std::runtime_error("process() needs an empty dataset_dir (streaming)");
    if (img0.empty()) throw std::runtime_error("process(): empty cam0 image");
    if (!m.mono && img1.empty()) throw std::runtime_error("process(): stereo needs the cam1 image");

    cv::TickMeter timer;
    timer.start();
    const int64 start_ticks = cv::getTickCount();

    // Images and features, cam1 on a second thread as in loadFrame().
    co::Frame frame;
    frame.name = name;
    {
        co::ScopedTimer t(m.timings, "load + features (all cameras)");
        auto cam0 = [&] { m.extractFeatures(img0, *m.detector0, frame.img0, frame.kp0, frame.desc0); };
        auto cam1 = [&] { m.extractFeatures(img1, *m.detector1, frame.img1, frame.kp1, frame.desc1); };
        if (m.mono) {
            cam0();
        } else if (m.options.parallel_cameras) {
            auto future1 = std::async(std::launch::async, cam1);
            cam0();
            future1.get();
        } else {
            cam0();
            cam1();
        }
    }
    if (m.stream_image_size.empty()) m.stream_image_size = frame.img0.size();

    co::StepResult step;
    const FrameResult r = m.track(frame, m.next_stream_index++, start_ticks, callbacks, step);
    timer.stop();
    m.timings.add("frame total", timer.getTimeMilli());
    return r;
}

}  // namespace cslam
