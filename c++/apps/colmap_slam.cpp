// COLMAP-SLAM: all modules in one process, each on its own thread.
//
//   main thread      odometry ──keyframes──> Channel
//   keyframe thread  Channel ──> vloop-detector ──loops──> pose-graph   (to do)
//
// Only the odometry module exists for now. The keyframe thread shows where the
// vloop-detector will consume keyframes: for now it saves them to disk, like
// cslam_odometry does.
//
// Odometry runs on the main thread because OpenCV's GUI must be used from it.
#include <filesystem>
#include <iostream>
#include <thread>

#include "cslam/channel.h"
#include "cslam/io.h"
#include "odometry_cli.h"

int main(int argc, char** argv) {
    cslam::cli::OdometryArgs args;
    if (!cslam::cli::parseOdometryArgs(argc, argv, args)) return 1;

    try {
        const std::filesystem::path out = args.output_dir;
        std::filesystem::create_directories(out / "keyframes");
        cslam::OdometryModule odometry(args.odometry);
        cslam::TrajectoryWriter trajectory((out / "trajectory.txt").string());

        // odometry -> vloop-detector. Bounded, so a slow consumer slows the
        // odometry down instead of piling up keyframes in memory.
        cslam::Channel<cslam::KeyframePtr> keyframes(64);

        std::thread keyframe_thread([&] {
            cslam::TrajectoryWriter keyframe_poses((out / "keyframes.txt").string());
            while (auto kf = keyframes.pop()) {
                // TODO: vloop-detector.process(*kf) -> Channel<LoopCandidate> -> pose-graph
                keyframe_poses.write((*kf)->name, (*kf)->T_world_cam);
                cslam::saveKeyframe((out / "keyframes").string(), **kf);
            }
        });

        cslam::OdometryCallbacks callbacks;
        callbacks.on_frame = [&](const cslam::FrameResult& r) {
            cslam::cli::printFrame(r);
            trajectory.write(r.name, r.T_world_cam);
        };
        callbacks.on_keyframe = [&](cslam::KeyframePtr kf) { keyframes.push(std::move(kf)); };

        try {
            odometry.run(callbacks);
        } catch (...) {
            keyframes.close();
            keyframe_thread.join();
            throw;
        }
        keyframes.close();  // no more keyframes: the consumer drains the queue and returns
        keyframe_thread.join();

        if (args.report) odometry.printTimings();
        std::cout << "Done. Results in " << out << "\n";
        if (args.odometry.gui) {
            std::cout << "Press any key in a window to close.\n";
            cv::waitKey(0);
        }
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
