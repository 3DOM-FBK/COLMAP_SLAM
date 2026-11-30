// Trajectory window (top view, x right, z forward), shared by all executables.
//
// Draws frames, keyframes and tentative loops in different colours:
//   frames      small green dots on the trajectory line
//   constant velocity  cyan dots and segments (mono): pose predicted by the
//               constant-velocity model, the odometry pose was rejected
//   keyframes   orange circles
//   loops       thin red line between the two keyframes of a tentative loop,
//               thick yellow line when the loop is verified (resection)
//   optimized   blue line: trajectory after pose-graph optimization
//   gnss        magenta crosses: GNSS positions used by the pose graph
//
// The add*() functions are thread-safe (e.g. loops arrive from the
// vloop-detector thread). show() calls cv::imshow, so call it from the main
// thread.
#pragma once

#include <map>
#include <mutex>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "cslam/odometry/odometry_module.h"
#include "cslam/types.h"

namespace cslam {

class Viewer {
public:
    explicit Viewer(std::string window = "trajectory", int size = 700);

    // Frames without a pose update are skipped, except (mono) poses from the
    // constant-velocity model, drawn in cyan.
    void addFrame(const FrameResult& r);
    void addLoop(const LoopCandidate& loop);
    // Trajectory from the pose graph (T_world_cam of every frame), drawn in
    // blue over the odometry. Replaces the previous one.
    void setOptimized(const std::vector<cv::Matx44d>& T_world_cam);
    // GNSS positions used by the pose graph, already in the odometry world
    // frame (magenta crosses). Replaces the previous ones.
    void setGnss(const std::vector<cv::Vec3d>& world_positions);
    // Free-text status line, e.g. "vloop: 120 keyframes, 35 ms".
    void setStatus(const std::string& key, const std::string& text);

    void show();             // draw and cv::imshow (main thread only)
    cv::Mat render() const;  // draw only

private:
    std::string window_;
    int size_;
    mutable std::mutex mutex_;
    std::vector<cv::Point2d> frames_;              // x, z of cam0
    std::vector<bool> constant_velocity_;          // per entry of frames_
    std::size_t num_constant_velocity_ = 0;
    std::map<KeyframeId, cv::Point2d> keyframes_;  // x, z of cam0
    std::vector<LoopCandidate> loops_;
    std::vector<cv::Point2d> optimized_;           // x, z of cam0 after the pose graph
    std::vector<cv::Point2d> gnss_;                // x, z of the GNSS positions
    std::map<std::string, std::string> status_;
    double frame_ms_ = 0.0;                        // smoothed odometry time per frame
};

}  // namespace cslam
