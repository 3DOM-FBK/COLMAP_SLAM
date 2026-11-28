// COLMAP-SLAM: all modules in one process, each on its own thread.
//
//   main thread   odometry ──KeyframePtr──> vloop channel
//                          ──every frame──> pose-graph channel
//   vloop thread  vloop channel ──> vloop-detector ──verified loops──> pose-graph channel
//   pgo thread    pose-graph channel ──> pose graph (GTSAM iSAM2)
//
// A keyframe lives in memory only until the vloop-detector has stored its
// global descriptor, local features and 3D points.
//
// Odometry runs on the main thread because OpenCV's GUI must be used from it.
#include <atomic>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <thread>
#include <variant>

#include "cli.h"
#include "cslam/channel.h"
#include "cslam/io.h"
#include "cslam/pgo/pose_graph.h"
#include "cslam/viewer.h"

namespace {

// Input of the pose-graph thread: an odometry frame, a verified loop, or the
// GNSS position of a keyframe.
struct FrameInput {
    std::size_t frame_index;
    std::string name;
    cv::Matx44d T_world_cam;
    bool pose_updated;
};
struct GnssInput {
    std::size_t frame_index;
    cv::Vec3d enu;
};
using PoseGraphInput = std::variant<FrameInput, cslam::LoopCandidate, GnssInput>;

// Waits for `done`, keeping the window responsive meanwhile.
void waitFor(const std::atomic<bool>& done, cslam::Viewer& viewer, bool gui) {
    while (!done) {
        if (gui) {
            viewer.show();
            cv::waitKey(50);
        } else {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    cslam::cli::CommonArgs common;
    cslam::OdometryOptions odometry_options;
    cslam::VLoopOptions vloop_options;
    cslam::PoseGraphOptions pgo_options;
    std::string gnss_file;
    bool report = false;
    std::vector<std::string> positional;
    const std::string usage =
        std::string(" <dataset_dir> <camera_calibration.yaml> [camera_rig.yaml] [options]\n\n") +
        cslam::cli::kCommonUsage + cslam::cli::kOdometryUsage + cslam::cli::kVLoopUsage +
        cslam::cli::kPoseGraphUsage;
    if (!cslam::cli::parse(argc, argv,
                           {cslam::cli::commonOptions(argc, argv, common),
                            cslam::cli::odometryOptions(argc, argv, odometry_options, report),
                            cslam::cli::vloopOptions(argc, argv, vloop_options),
                            cslam::cli::poseGraphOptions(argc, argv, pgo_options, gnss_file)},
                           positional, 2, 3, usage)) {
        return 1;
    }
    odometry_options.dataset_dir = positional[0];
    odometry_options.calibration_file = positional[1];
    if (positional.size() == 3) odometry_options.rig_file = positional[2];
    odometry_options.gui = common.gui;

    try {
        const std::filesystem::path out = common.output_dir;
        std::filesystem::create_directories(out);
        // GNSS (optional): all positions in memory from the start, looked up by
        // image name when a keyframe is created.
        std::map<std::string, cv::Vec3d> gnss;
        if (!gnss_file.empty()) {
            gnss = cslam::readGnss(gnss_file);
            std::cout << "GNSS: " << gnss.size() << " positions from " << gnss_file << "\n";
        }
        cslam::OdometryModule odometry(odometry_options);
        // Load NetVLAD and initialise the GPU before the odometry starts, so the
        // first keyframes are not delayed.
        cslam::VLoopDetector vloop(vloop_options);
        vloop.warmUp(odometry.imageSize());
        std::cout << "vloop-detector: NetVLAD on " << vloop.device() << "\n";
        // Mono has no metric scale: scale-aware (Similarity3) pose graph.
        pgo_options.similarity = odometry.isMono();
        if (pgo_options.similarity) std::cout << "pose graph: mono, scale-aware (Similarity3 nodes)\n";
        cslam::PoseGraph pose_graph(pgo_options);
        cslam::TrajectoryWriter trajectory((out / "trajectory.txt").string());
        std::ofstream keyframe_names(out / "keyframes.txt");
        cslam::Viewer viewer;

        // Unbounded channels: no module ever waits for a slower one.
        struct QueuedKeyframe {
            cslam::KeyframePtr kf;
            int64 published;  // cv::getTickCount() when the odometry published it
        };
        cslam::Channel<QueuedKeyframe> keyframes;
        cslam::Channel<PoseGraphInput> pose_graph_inputs;
        std::atomic<bool> vloop_done{false}, pgo_done{false};
        double delay_sum_ms = 0.0, delay_max_ms = 0.0, process_sum_ms = 0.0;

        // ------------------------------------------------------ vloop thread --
        std::thread vloop_thread([&] {
            cslam::LoopWriter loops_file((out / "loops.txt").string());
            std::vector<std::string> names;  // keyframe id -> image name
            try {
                while (auto item = keyframes.pop()) {
                    names.push_back(item->kf->name);
                    const cslam::VLoopResult r = vloop.process(*item->kf);
                    // Done with this keyframe: the vloop-detector keeps only its
                    // global descriptor, local features and 3D points.
                    item->kf.reset();

                    // Delay = time from publication to the end of the loop search.
                    const double delay_ms = (cv::getTickCount() - item->published) * 1000.0 /
                                            cv::getTickFrequency();
                    delay_sum_ms += delay_ms;
                    delay_max_ms = std::max(delay_max_ms, delay_ms);
                    process_sum_ms += r.time_ms;

                    if (r.loop) {
                        const cslam::LoopCandidate& loop = *r.loop;
                        cslam::cli::printLoop(loop, names[loop.query], names[loop.match]);
                        loops_file.write(loop, names[loop.query], names[loop.match]);
                        viewer.addLoop(loop);
                        if (loop.verified) pose_graph_inputs.push(loop);
                    }
                    viewer.setStatus("vloop", cv::format("keyframe %u, %.0f ms, delay %.0f ms, "
                                                         "queue %zu, verified loops %zu",
                                                         r.id, r.time_ms, delay_ms, keyframes.size(),
                                                         vloop.verifiedLoops().size()));
                }
            } catch (const std::exception& e) {
                std::cerr << "vloop-detector error: " << e.what() << "\n";
                keyframes.close();
            }
            vloop_done = true;
        });

        // -------------------------------------------------------- pgo thread --
        std::vector<std::string> frame_names;  // written by the pgo thread only
        std::size_t pgo_updates = 0;
        double pgo_sum_ms = 0.0, pgo_max_ms = 0.0;
        std::thread pgo_thread([&] {
            try {
                cv::TickMeter since_draw;
                since_draw.start();
                std::vector<cv::Vec3d> gnss_used;  // ENU, for the GUI
                while (auto input = pose_graph_inputs.pop()) {
                    // Take everything queued, then one iSAM2 update for all of it.
                    do {
                        if (const auto* f = std::get_if<FrameInput>(&*input)) {
                            pose_graph.addFrame(f->frame_index, f->T_world_cam, f->pose_updated);
                            if (frame_names.size() <= f->frame_index) frame_names.resize(f->frame_index + 1);
                            frame_names[f->frame_index] = f->name;
                        } else if (const auto* g = std::get_if<GnssInput>(&*input)) {
                            pose_graph.addGnss(g->frame_index, g->enu);
                            gnss_used.push_back(g->enu);
                        } else {
                            pose_graph.addLoop(std::get<cslam::LoopCandidate>(*input));
                        }
                    } while ((input = pose_graph_inputs.tryPop()));

                    const bool big_change = pose_graph.update();
                    ++pgo_updates;
                    pgo_sum_ms += pose_graph.lastUpdateMs();
                    pgo_max_ms = std::max(pgo_max_ms, pose_graph.lastUpdateMs());
                    std::string status = cv::format("%zu frames, %zu loop edges, ", pose_graph.numFrames(),
                                                    pose_graph.numLoops());
                    if (!gnss.empty()) {
                        status += pose_graph.gnssAligned()
                                      ? cv::format("%zu GNSS, ", pose_graph.numGnss())
                                      : std::string("GNSS: waiting for alignment, ");
                    }
                    viewer.setStatus("pose graph", status + cv::format("update %.1f ms",
                                                                       pose_graph.lastUpdateMs()));
                    // Redraw the optimized trajectory after a loop, or every 0.5 s.
                    since_draw.stop();
                    if (common.gui && (big_change || since_draw.getTimeSec() > 0.5)) {
                        std::vector<cv::Matx44d> poses;
                        for (const auto& [frame, T] : pose_graph.estimate()) poses.push_back(T);
                        viewer.setOptimized(poses);
                        if (pose_graph.gnssAligned()) {  // GNSS in the odometry world frame
                            const cv::Matx44d T_world_enu = pose_graph.T_enu_world().inv();
                            std::vector<cv::Vec3d> world;
                            for (const auto& p : gnss_used) {
                                const cv::Vec4d q = T_world_enu * cv::Vec4d(p[0], p[1], p[2], 1.0);
                                world.emplace_back(q[0], q[1], q[2]);
                            }
                            viewer.setGnss(world);
                        }
                        since_draw.reset();
                    }
                    since_draw.start();
                }
            } catch (const std::exception& e) {
                std::cerr << "pose-graph error: " << e.what() << "\n";
                pose_graph_inputs.close();
            }
            pgo_done = true;
        });

        // ----------------------------------------------------- main thread --
        cslam::OdometryCallbacks callbacks;
        callbacks.on_keyframe = [&](cslam::KeyframePtr kf) {
            keyframe_names << kf->name << '\n';
            keyframes.push({std::move(kf), cv::getTickCount()});
        };
        callbacks.on_frame = [&](const cslam::FrameResult& r) {
            cslam::cli::printFrame(r);
            trajectory.write(r.name, r.T_world_cam);
            pose_graph_inputs.push(FrameInput{r.frame_index, r.name, r.T_world_cam, r.pose_updated});
            if (r.is_keyframe) {
                if (const auto it = gnss.find(r.name); it != gnss.end()) {
                    pose_graph_inputs.push(GnssInput{r.frame_index, it->second});
                }
            }
            if (common.gui) {
                viewer.addFrame(r);
                viewer.show();
            }
        };

        auto shutdown = [&] {
            keyframes.close();  // the vloop-detector finishes the queued keyframes
            waitFor(vloop_done, viewer, common.gui);
            vloop_thread.join();
            pose_graph_inputs.close();  // after the last loop: the pose graph finishes
            waitFor(pgo_done, viewer, common.gui);
            pgo_thread.join();
        };
        try {
            odometry.run(callbacks);
        } catch (...) {
            shutdown();
            throw;
        }
        if (keyframes.size() > 0) {
            std::cout << "Odometry done, vloop-detector: " << keyframes.size()
                      << " keyframes left in the queue\n";
        }
        shutdown();

        // Final optimized trajectory, every frame.
        const auto optimized = pose_graph.estimate();
        {
            cslam::TrajectoryWriter writer((out / "trajectory_optimized.txt").string());
            for (const auto& [frame, T] : optimized) writer.write(frame_names[frame], T);
        }
        if (pose_graph.gnssAligned()) {
            cslam::TrajectoryWriter writer((out / "trajectory_optimized_enu.txt").string());
            for (const auto& [frame, T] : pose_graph.estimateEnu()) writer.write(frame_names[frame], T);
        } else if (!gnss.empty()) {
            std::cout << "GNSS: not used (too few keyframes with GNSS, or all on a line)\n";
        }

        if (report) odometry.printTimings();
        const double n = std::max<double>(vloop.size(), 1);
        std::cout << cv::format("vloop-detector (%s): %zu keyframes, %.1f ms per keyframe, delay "
                                "after publication: mean %.1f ms, max %.1f ms\n",
                                vloop.device().c_str(), vloop.size(), process_sum_ms / n,
                                delay_sum_ms / n, delay_max_ms);
        std::cout << cv::format("vloop-detector: %zu verified loops, %.1f MB of keyframe data in memory\n",
                                vloop.verifiedLoops().size(), vloop.memoryBytes() / 1e6);
        std::cout << cv::format("pose graph: %zu frames, %zu loop edges, %zu GNSS, %zu updates, "
                                "%.1f ms mean, %.1f ms max\n",
                                pose_graph.numFrames(), pose_graph.numLoops(), pose_graph.numGnss(),
                                pgo_updates, pgo_sum_ms / std::max<std::size_t>(pgo_updates, 1),
                                pgo_max_ms);
        std::cout << "Done. Results in " << out << "\n";
        if (common.gui) {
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
