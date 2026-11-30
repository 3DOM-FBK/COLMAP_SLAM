// Module 3: pose-graph optimization (GTSAM, iSAM2).
//
// One Pose3 node per frame (all frames, not only keyframes): the pose of cam0
// in the world, T_world_cam. Only relative-pose observations:
//   - odometry edges between consecutive frames, from colmap-odometry,
//   - loop edges between the two keyframes of each verified loop, from the
//     vloop-detector (robust Cauchy kernel, so a wrong loop does less damage),
// plus a prior that fixes the first frame (the world frame).
//
// Optional GNSS positions (ENU) of keyframes. The graph stays in the odometry
// world frame; one more variable, T_enu_world (the pose of the odometry world in
// ENU), links the two: each GNSS factor says T_enu_world * t_world_cam = gnss.
// T_enu_world is added once enough GNSS positions are known and not all on a
// line (initial value from a rigid alignment); GNSS factors received before
// that are kept and added then.
//
// Mono (options.similarity): the odometry has no metric scale and its scale
// drifts. Each frame is then a Similarity3 (rotation, translation, scale)
// instead of a Pose3: odometry edges measure the relative motion with scale
// ratio 1 but let the scale drift a little per frame, and their translation
// sigma is relative to the step length (the units are arbitrary). T_enu_world
// is a Similarity3 too (global scale), so GNSS fixes the scale and its drift.
// Loop edges are not used in this mode (mono loops are never verified: no
// stereo 3D points).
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
    // Mono: Similarity3 nodes (scale-aware), see above. Stereo: false.
    bool similarity = false;
    // Mono only: odometry translation sigma as a fraction of the step length,
    // and per-frame drift of the log-scale.
    double odom_rel_trans = 0.05;
    double odom_sigma_scale = 0.05;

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

    double gnss_sigma = 0.5;   // GNSS position std per axis, m
    double gnss_huber = 3.0;   // robust kernel scale (in sigmas), 0 = no kernel
    // Alignment of the odometry world to ENU: at least this many GNSS positions,
    // spread at least this far across the main direction (not all on a line).
    int gnss_min_points = 5;
    double gnss_min_spread = 2.0;  // m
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

    // GNSS position of a frame (normally a keyframe), ENU, metres. The frame may
    // be added before or after this call.
    void addGnss(std::size_t frame_index, const cv::Vec3d& enu);

    // Runs iSAM2 with everything added since the last call. Returns true if
    // loops or the GNSS alignment were added (the whole trajectory may move).
    bool update();

    // GNSS: true once T_enu_world is in the graph; then its current estimate
    // (p_enu = T_enu_world * p_world). Mono: a similarity, [s*R  t; 0 1].
    bool gnssAligned() const;
    cv::Matx44d T_enu_world() const;
    std::size_t numGnss() const;  // GNSS factors in the graph

    // Current estimate of every frame: (frame_index, T_world_cam), in order.
    // Rigid poses (rotation + camera centre). In the mono mode the centre
    // includes the estimated scale, in the units of the first frame.
    std::vector<std::pair<std::size_t, cv::Matx44d>> estimate() const;

    // Same, in ENU (metres); empty until gnssAligned().
    std::vector<std::pair<std::size_t, cv::Matx44d>> estimateEnu() const;

    std::size_t numFrames() const;
    std::size_t numLoops() const;     // loop edges in the graph
    double lastUpdateMs() const;      // time of the last update()

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace cslam
