// Module 3: pose-graph optimization (GTSAM, iSAM2).
//
// One Pose3 node per frame (all frames, not only keyframes): the pose of cam0
// in the world, T_world_cam. Only relative-pose observations:
//   - odometry edges between consecutive frames, from colmap-odometry,
//   - loop edges between the two keyframes of each verified loop, from the
//     vloop-detector (robust Cauchy kernel, so a wrong loop does less damage),
// plus a prior that fixes the first frame (the world frame).
//
// iSAM2 updates the solution incrementally: adding a frame is cheap, and a loop
// corrects the whole trajectory. Like the other modules, it knows nothing about
// threads: call it from one thread.
#pragma once

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "cslam/types.h"

namespace cslam {

struct PoseGraphOptions {
    // Standard deviations of the relative-pose observations: rotation (rad,
    // per axis) and translation (m, per axis).
    double odom_sigma_rot = 0.01;
    double odom_sigma_trans = 0.05;
    // Frames whose pose colmap-odometry could not estimate (it kept the previous
    // one): the motion is unknown, so the edge is nearly free.
    double lost_sigma_rot = 1.0;
    double lost_sigma_trans = 10.0;
    double loop_sigma_rot = 0.02;
    double loop_sigma_trans = 0.1;
    double loop_cauchy = 1.0;  // robust kernel scale (in sigmas), 0 = no kernel
};

class PoseGraph {
public:
    explicit PoseGraph(const PoseGraphOptions& options = {});
    ~PoseGraph();
    PoseGraph(const PoseGraph&) = delete;
    PoseGraph& operator=(const PoseGraph&) = delete;

    // Frames in sequence order, with their odometry pose. The odometry edge is
    // T_prev^-1 * T_curr. pose_updated = false: tracking failed, weak edge.
    void addFrame(std::size_t frame_index, const cv::Matx44d& T_world_cam, bool pose_updated = true);

    // Verified loop (loop.verified, query_frame, match_frame, T_query_match).
    // Kept pending until both frames have been added. Tentative loops are ignored.
    void addLoop(const LoopCandidate& loop);

    // Runs iSAM2 with everything added since the last call. Returns true if
    // loops were added (the whole trajectory may have moved).
    bool update();

    // Current estimate of every frame: (frame_index, T_world_cam), in order.
    std::vector<std::pair<std::size_t, cv::Matx44d>> estimate() const;

    std::size_t numFrames() const;
    std::size_t numLoops() const;     // loop edges in the graph
    double lastUpdateMs() const;      // time of the last update()

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace cslam
