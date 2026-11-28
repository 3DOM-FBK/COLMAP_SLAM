// Module 1 standalone: visual odometry on an image sequence.
//
// Writes to the output folder:
//   trajectory.txt   pose of every image (cam0, camera-to-world)
//   keyframes.txt    image name of every keyframe, one per line
#include <filesystem>
#include <fstream>
#include <iostream>

#include "cslam/io.h"
#include "odometry_cli.h"

int main(int argc, char** argv) {
    cslam::cli::OdometryArgs args;
    if (!cslam::cli::parseOdometryArgs(argc, argv, args)) return 1;

    try {
        const std::filesystem::path out = args.output_dir;
        std::filesystem::create_directories(out);
        cslam::OdometryModule odometry(args.odometry);
        cslam::TrajectoryWriter trajectory((out / "trajectory.txt").string());
        std::ofstream keyframe_names(out / "keyframes.txt");

        cslam::OdometryCallbacks callbacks;
        callbacks.on_frame = [&](const cslam::FrameResult& r) {
            cslam::cli::printFrame(r);
            trajectory.write(r.name, r.T_world_cam);
        };
        callbacks.on_keyframe = [&](cslam::KeyframePtr kf) { keyframe_names << kf->name << '\n'; };

        odometry.run(callbacks);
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
