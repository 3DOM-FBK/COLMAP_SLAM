// Module 3 standalone: pose-graph optimization of a finished run.
//
// Input: the output folder of colmap_slam: trajectory.txt (odometry pose of
// every frame) and loops.txt (verified loops with their relative pose).
// Writes trajectory_optimized.txt (same format as trajectory.txt) to --output.
//
// Frames whose pose equals the previous one exactly are taken as tracking
// failures (colmap-odometry keeps the pose), so their odometry edge is weak,
// as in colmap_slam.
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>

#include "cli.h"
#include "cslam/io.h"
#include "cslam/viewer.h"

namespace fs = std::filesystem;

int main(int argc, char** argv) {
    cslam::cli::CommonArgs common;
    cslam::PoseGraphOptions pgo_options;
    std::vector<std::string> positional;
    const std::string usage =
        std::string(" <slam_output_dir> [options]\n\n"
                    "  slam_output_dir    folder with trajectory.txt and loops.txt\n") +
        cslam::cli::kCommonUsage + cslam::cli::kPoseGraphUsage;
    if (!cslam::cli::parse(argc, argv,
                           {cslam::cli::commonOptions(argc, argv, common),
                            cslam::cli::poseGraphOptions(argc, argv, pgo_options)},
                           positional, 1, 1, usage)) {
        return 1;
    }
    const fs::path input = positional[0];

    try {
        const auto trajectory = cslam::readTrajectory((input / "trajectory.txt").string());
        std::map<std::string, std::size_t> frame_of;  // image name -> frame index (line order)
        for (std::size_t i = 0; i < trajectory.size(); ++i) frame_of[trajectory[i].first] = i;

        // loops.txt: query_id match_id query_name match_name similarity verified
        //            matches inliers tx ty tz qw qx qy qz
        std::vector<cslam::LoopCandidate> loops;
        std::map<cslam::KeyframeId, std::string> keyframe_names;
        std::ifstream loops_file(input / "loops.txt");
        if (!loops_file) throw std::runtime_error("Cannot read " + (input / "loops.txt").string());
        std::string line;
        while (std::getline(loops_file, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream s(line);
            cslam::LoopCandidate loop;
            std::string query_name, match_name;
            int verified = 0;
            double tx, ty, tz, qw, qx, qy, qz;
            if (!(s >> loop.query >> loop.match >> query_name >> match_name >> loop.score >> verified >>
                  loop.num_matches >> loop.num_inliers >> tx >> ty >> tz >> qw >> qx >> qy >> qz)) {
                throw std::runtime_error("Bad line in loops.txt: " + line);
            }
            keyframe_names[loop.query] = query_name;
            keyframe_names[loop.match] = match_name;
            if (!verified) continue;
            if (!frame_of.count(query_name) || !frame_of.count(match_name)) continue;
            loop.verified = true;
            loop.query_frame = frame_of[query_name];
            loop.match_frame = frame_of[match_name];
            const double n = std::sqrt(qw * qw + qx * qx + qy * qy + qz * qz);
            qw /= n; qx /= n; qy /= n; qz /= n;
            loop.T_query_match = cv::Matx44d(
                1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw), tx,
                2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw), ty,
                2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy), tz,
                0, 0, 0, 1);
            loops.push_back(loop);
        }
        std::cout << "Frames: " << trajectory.size() << ", verified loops: " << loops.size() << "\n";

        cslam::PoseGraph pose_graph(pgo_options);
        cv::TickMeter timer;
        timer.start();
        for (std::size_t i = 0; i < trajectory.size(); ++i) {
            const bool kept = i > 0 && trajectory[i].second == trajectory[i - 1].second;
            pose_graph.addFrame(i, trajectory[i].second, !kept);
        }
        for (const auto& loop : loops) pose_graph.addLoop(loop);
        pose_graph.update();
        timer.stop();
        std::cout << cv::format("Optimized in %.1f ms (%zu loop edges)\n", timer.getTimeMilli(),
                                pose_graph.numLoops());

        const fs::path out = common.output_dir;
        fs::create_directories(out);
        const auto optimized = pose_graph.estimate();
        {
            cslam::TrajectoryWriter writer((out / "trajectory_optimized.txt").string());
            for (const auto& [frame, T] : optimized) writer.write(trajectory[frame].first, T);
        }
        std::cout << "Done. Results in " << out << "\n";

        if (common.gui) {
            cslam::Viewer viewer;
            std::map<std::string, cslam::KeyframeId> keyframe_of;
            for (const auto& [id, name] : keyframe_names) keyframe_of[name] = id;
            for (std::size_t i = 0; i < trajectory.size(); ++i) {
                cslam::FrameResult r;
                r.name = trajectory[i].first;
                r.T_world_cam = trajectory[i].second;
                r.pose_updated = true;
                if (const auto it = keyframe_of.find(r.name); it != keyframe_of.end()) {
                    r.is_keyframe = true;
                    r.keyframe_id = it->second;
                }
                viewer.addFrame(r);
            }
            for (const auto& loop : loops) viewer.addLoop(loop);
            std::vector<cv::Matx44d> poses;
            for (const auto& [frame, T] : optimized) poses.push_back(T);
            viewer.setOptimized(poses);
            viewer.show();
            cslam::cli::waitForKey();
        }
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
