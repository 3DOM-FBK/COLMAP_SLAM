// COLMAP-SLAM: all modules in one process, each on its own thread.
//
//   main thread   odometry ──KeyframePtr──> Channel
//   vloop thread  Channel ──> vloop-detector ──LoopCandidate──> pose-graph (to do)
//
// A keyframe lives in memory only until the vloop-detector has computed its
// global descriptor: the channel and this thread hold the last references.
//
// Odometry runs on the main thread because OpenCV's GUI must be used from it.
#include <atomic>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <thread>

#include "cli.h"
#include "cslam/channel.h"
#include "cslam/io.h"
#include "cslam/viewer.h"

int main(int argc, char** argv) {
    cslam::cli::CommonArgs common;
    cslam::OdometryOptions odometry_options;
    cslam::VLoopOptions vloop_options;
    bool report = false;
    std::vector<std::string> positional;
    const std::string usage =
        std::string(" <dataset_dir> <camera_calibration.yaml> [camera_rig.yaml] [options]\n\n") +
        cslam::cli::kCommonUsage + cslam::cli::kOdometryUsage + cslam::cli::kVLoopUsage;
    if (!cslam::cli::parse(argc, argv,
                           {cslam::cli::commonOptions(argc, argv, common),
                            cslam::cli::odometryOptions(argc, argv, odometry_options, report),
                            cslam::cli::vloopOptions(argc, argv, vloop_options)},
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
        cslam::OdometryModule odometry(odometry_options);
        // Load NetVLAD and initialise the GPU before the odometry starts, so the
        // first keyframes are not delayed.
        cslam::VLoopDetector vloop(vloop_options);
        vloop.warmUp(odometry.imageSize());
        std::cout << "vloop-detector: NetVLAD on " << vloop.device() << "\n";
        cslam::TrajectoryWriter trajectory((out / "trajectory.txt").string());
        std::ofstream keyframe_names(out / "keyframes.txt");
        cslam::Viewer viewer;

        // odometry -> vloop-detector. Unbounded: the odometry never waits for
        // NetVLAD; if the vloop-detector is slower, keyframes queue up here.
        struct QueuedKeyframe {
            cslam::KeyframePtr kf;
            int64 published;  // cv::getTickCount() when the odometry published it
        };
        cslam::Channel<QueuedKeyframe> keyframes;
        std::atomic<bool> vloop_done{false};
        double delay_sum_ms = 0.0, delay_max_ms = 0.0, process_sum_ms = 0.0;

        std::thread vloop_thread([&] {
            std::ofstream loops_file(out / "loops.txt");
            loops_file << "# query_id match_id query_name match_name similarity\n";
            std::vector<std::string> names;  // keyframe id -> image name
            try {
                while (auto item = keyframes.pop()) {
                    names.push_back(item->kf->name);
                    const cslam::VLoopResult r = vloop.process(*item->kf);
                    item->kf.reset();  // done with this keyframe: only its descriptor is kept

                    // Delay = time from publication to the end of the loop search.
                    const double delay_ms = (cv::getTickCount() - item->published) * 1000.0 /
                                            cv::getTickFrequency();
                    delay_sum_ms += delay_ms;
                    delay_max_ms = std::max(delay_max_ms, delay_ms);
                    process_sum_ms += r.time_ms;

                    if (r.loop) {
                        const cslam::LoopCandidate& loop = *r.loop;
                        std::cout << "Tentative loop: keyframe " << loop.query << " ("
                                  << names[loop.query] << ") <-> " << loop.match << " ("
                                  << names[loop.match] << "), similarity " << loop.score << "\n";
                        loops_file << loop.query << ' ' << loop.match << ' ' << names[loop.query]
                                   << ' ' << names[loop.match] << ' ' << loop.score << std::endl;
                        viewer.addLoop(loop);
                        // TODO: pose-graph module
                    }
                    viewer.setStatus("vloop", cv::format("keyframe %u, NetVLAD + search %.0f ms, "
                                                         "delay %.0f ms, queue %zu",
                                                         r.id, r.time_ms, delay_ms, keyframes.size()));
                }
            } catch (const std::exception& e) {
                std::cerr << "vloop-detector error: " << e.what() << "\n";
                keyframes.close();
            }
            vloop_done = true;
        });

        cslam::OdometryCallbacks callbacks;
        callbacks.on_keyframe = [&](cslam::KeyframePtr kf) {
            keyframe_names << kf->name << '\n';
            keyframes.push({std::move(kf), cv::getTickCount()});
        };
        callbacks.on_frame = [&](const cslam::FrameResult& r) {
            cslam::cli::printFrame(r);
            trajectory.write(r.name, r.T_world_cam);
            if (common.gui) {
                viewer.addFrame(r);
                viewer.show();
            }
        };

        try {
            odometry.run(callbacks);
        } catch (...) {
            keyframes.close();
            vloop_thread.join();
            throw;
        }
        keyframes.close();  // the vloop-detector finishes the queued keyframes, then returns
        if (keyframes.size() > 0) {
            std::cout << "Odometry done, vloop-detector: " << keyframes.size()
                      << " keyframes left in the queue\n";
        }
        while (!vloop_done) {  // keep the window updated meanwhile
            if (common.gui) {
                viewer.show();
                cv::waitKey(50);
            } else {
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
        }
        vloop_thread.join();

        if (report) odometry.printTimings();
        const double n = std::max<double>(vloop.size(), 1);
        std::cout << cv::format("vloop-detector (%s): %zu keyframes, NetVLAD + search %.1f ms per "
                                "keyframe, delay after publication: mean %.1f ms, max %.1f ms\n",
                                vloop.device().c_str(), vloop.size(), process_sum_ms / n,
                                delay_sum_ms / n, delay_max_ms);
        std::cout << "Done. Results in " << out << "\n";
        if (common.gui) {
            viewer.show();
            cslam::cli::waitForKey();
        }
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
