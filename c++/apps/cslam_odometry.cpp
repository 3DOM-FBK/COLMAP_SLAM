// Module 1 standalone: visual odometry on an image sequence.
//
// Writes to the output folder:
//   trajectory.txt   pose of every image (cam0, camera-to-world)
//   keyframes.txt    image name of every keyframe, one per line
#include <filesystem>
#include <fstream>
#include <iostream>

#include "cli.h"
#include "cslam/io.h"
#include "cslam/viewer.h"

int main(int argc, char** argv) {
    cslam::cli::CommonArgs common;
    cslam::OdometryOptions odometry_options;
    bool report = false;
    std::vector<std::string> positional;
    const std::string usage =
        std::string(" <dataset_dir> <camera_calibration.yaml> [camera_rig.yaml] [options]\n\n") +
        cslam::cli::kCommonUsage + cslam::cli::kOdometryUsage;
    if (!cslam::cli::parse(argc, argv,
                           {cslam::cli::commonOptions(argc, argv, common),
                            cslam::cli::odometryOptions(argc, argv, odometry_options, report)},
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
        cslam::TrajectoryWriter trajectory((out / "trajectory.txt").string());
        std::ofstream keyframe_names(out / "keyframes.txt");
        cslam::Viewer viewer;

        cslam::OdometryCallbacks callbacks;
        callbacks.on_keyframe = [&](cslam::KeyframePtr kf) { keyframe_names << kf->name << '\n'; };
        callbacks.on_frame = [&](const cslam::FrameResult& r) {
            cslam::cli::printFrame(r);
            trajectory.write(r.name, r.T_world_cam);
            if (common.gui) {
                viewer.addFrame(r);
                viewer.show();
            }
        };

        odometry.run(callbacks);
        if (report) odometry.printTimings();
        std::cout << "Done. Results in " << out << "\n";
        if (common.gui) cslam::cli::waitForKey();
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
