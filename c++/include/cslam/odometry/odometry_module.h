// Module 1: visual odometry. Runs colmap-odometry (third_party, C++ version)
// on an image sequence and publishes every pose and a subset of keyframes.
//
// The module knows nothing about threads or the other modules: it reports
// through callbacks. The caller decides where results go (a Channel to the
// vloop-detector, files on disk, ...).
#pragma once

#include <functional>
#include <memory>
#include <string>

#include "cslam/types.h"

namespace cslam {

struct OdometryOptions {
    // Input: dataset_dir/cam0/ (and dataset_dir/cam1/ for stereo), images with
    // matching file names. Mono when cam1/ is missing or empty.
    // Empty = streaming: no files, the caller passes the images to process()
    // (e.g. the ROS node). Mono when rig_file is empty, stereo otherwise.
    std::string dataset_dir;
    std::string calibration_file;  // PINHOLE intrinsics per camera
    std::string rig_file;          // pose of cam1 in the cam0 frame (stereo only)
    // Process only images first_frame..last_frame (inclusive, 0-based indices
    // in the sorted cam0/ list). last_frame < 0 = up to the last image.
    int first_frame = 0;
    int last_frame = -1;

    // colmap-odometry settings (same meaning as its command-line options).
    double scale = 1.0;            // image resize factor before feature extraction
    std::string pnp = "opencv";    // opencv | poselib
    // orb | sift (OpenCV) | aliked | xfeat | superpoint (learned, ONNX Runtime). All but
    // orb have float descriptors (L2 matching).
    std::string detector = "orb";
    int num_features = 2000;       // features per image
    std::string models_dir;        // learned features: ONNX models ("" = colmap-odometry's models/)
    std::string feature_device = "cuda";  // learned features: cuda (CPU fallback) | cpu
    // Verify the stereo (cam0-cam1) and mono (n-2 - n-1) matches with a RANSAC
    // essential matrix (OpenCV, with the camera model) before triangulation.
    // Off: triangulation already checks them against the calibrated geometry.
    bool geometric_check = false;
    bool parallel_cameras = true;  // cam0 and cam1 on two threads
    bool opencv_threads = true;    // OpenCV internal multi-threading

    // Keyframe selection: a new keyframe when the pose moved by at least one
    // of these since the last keyframe. 0 disables a criterion.
    double kf_min_translation = 1.0;  // metres (stereo) / odometry units (mono)
    double kf_min_rotation_deg = 10.0;
    int kf_max_frame_gap = 10;        // frames

    // Mono only: constant-velocity check. The pose predicted from the last two
    // poses (same relative motion, rotation and translation) is compared with
    // the colmap-odometry pose; if they differ by more than these, the
    // colmap-odometry pose is rejected and the predicted one is used (also
    // when tracking is lost).
    bool motion_check = true;
    // Above the real accelerations: in CARLA the yaw rate changes by up to 7
    // deg per frame when a turn starts; a tighter limit rejects real turns, and
    // the rejections then cascade (the prediction goes straight, the car turns).
    double cv_max_rotation_deg = 10.0;  // rotation difference
    double cv_max_translation = 0.7;    // position difference / predicted step length

    // Matches window (OpenCV highgui) and keys: q / ESC = stop, space = pause.
    // The trajectory window is drawn by cslam::Viewer, from on_frame.
    bool gui = false;
    int delay_ms = 0;   // GUI: wait between frames (0 = no wait)
};

// Result of one image.
struct FrameResult {
    std::size_t frame_index = 0;
    std::string name;
    cv::Matx44d T_world_cam = cv::Matx44d::eye();
    // false = first frame, tracking failed and the pose was kept, or (mono) the
    // pose comes from the constant-velocity model
    bool pose_updated = false;
    bool constant_velocity = false;  // mono: pose predicted, colmap-odometry pose rejected or lost
    std::string status;
    std::size_t num_points = 0;  // triangulated 3D points
    int num_inliers = 0;
    bool is_keyframe = false;
    KeyframeId keyframe_id = 0;  // valid if is_keyframe
    double time_ms = 0.0;        // image loading + features + pose estimation
};

// Called on the thread that runs OdometryModule::run(). For a keyframe,
// on_keyframe is called before on_frame.
struct OdometryCallbacks {
    std::function<void(const FrameResult&)> on_frame;  // every image
    std::function<void(KeyframePtr)> on_keyframe;      // selected keyframes
};

class OdometryModule {
public:
    // Throws std::runtime_error if the inputs are invalid.
    explicit OdometryModule(const OdometryOptions& options);
    ~OdometryModule();
    OdometryModule(const OdometryModule&) = delete;
    OdometryModule& operator=(const OdometryModule&) = delete;

    // Processes the whole sequence on the calling thread (call it from the main
    // thread when gui is on). Returns the number of images processed.
    std::size_t run(const OdometryCallbacks& callbacks);

    // Streaming (dataset_dir empty): processes one frame given in memory, as
    // run() does for one image of the sequence, and calls the callbacks.
    // img0 = cam0 image, img1 = cam1 image (stereo; ignored in mono), any
    // OpenCV 8-bit type (grayscale, BGR or BGRA). `name` identifies the frame
    // (FrameResult::name, Keyframe::name), e.g. its timestamp. Not thread-safe:
    // call it from one thread. Throws std::runtime_error on invalid images.
    FrameResult process(const cv::Mat& img0, const cv::Mat& img1, const std::string& name,
                        const OdometryCallbacks& callbacks);

    // Asks run() to return after the current image. Thread-safe.
    void stop();

    bool isMono() const;
    // Size of the keyframe images (first cam0 image, resized by `scale`).
    // Streaming: empty until the first frame is processed.
    cv::Size imageSize() const;
    // Per-stage timing table (colmap-odometry --report).
    void printTimings() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace cslam
