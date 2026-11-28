// Trajectory window (top view, x right, z forward), shared by all executables.
//
// Draws frames, keyframes and tentative loops in different colours:
//   frames      small green dots on the trajectory line
//   keyframes   orange circles
//   loops       red lines between the two keyframes of a tentative loop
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

    void addFrame(const FrameResult& r);  // frames without a pose update are skipped
    void addLoop(const LoopCandidate& loop);
    // Free-text status line, e.g. "vloop: 120 keyframes, 35 ms".
    void setStatus(const std::string& key, const std::string& text);

    void show();             // draw and cv::imshow (main thread only)
    cv::Mat render() const;  // draw only

private:
    std::string window_;
    int size_;
    mutable std::mutex mutex_;
    std::vector<cv::Point2d> frames_;              // x, z of cam0
    std::map<KeyframeId, cv::Point2d> keyframes_;  // x, z of cam0
    std::vector<LoopCandidate> loops_;
    std::map<std::string, std::string> status_;
    double frame_ms_ = 0.0;                        // smoothed odometry time per frame
};

}  // namespace cslam
