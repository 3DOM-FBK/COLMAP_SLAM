// Module 2 standalone: vloop-detector on the keyframes of an odometry run.
//
// Input: the dataset (cam0/ images) and the output folder of cslam_odometry or
// colmap_slam (keyframes.txt, and trajectory.txt for the GUI).
// Writes loops.txt to the output folder.
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>

#include <opencv2/imgcodecs.hpp>

#include "cli.h"
#include "cslam/io.h"
#include "cslam/viewer.h"

namespace fs = std::filesystem;

int main(int argc, char** argv) {
    cslam::cli::CommonArgs common;
    cslam::VLoopOptions vloop_options;
    double odometry_scale = 1.0;  // keyframe size = image size * odometry scale, as in colmap_slam
    std::vector<std::string> positional;
    const std::string usage =
        std::string(" <dataset_dir> <odometry_output_dir> [options]\n\n"
                    "  dataset_dir          folder with the cam0/ images\n"
                    "  odometry_output_dir  folder with keyframes.txt and trajectory.txt\n"
                    "  --scale S            --scale of the odometry run (default 1), so the\n"
                    "                       NetVLAD input has the same size as in colmap_slam\n") +
        cslam::cli::kCommonUsage + cslam::cli::kVLoopUsage;
    const cslam::cli::OptionParser scale_option = [&](const std::string& arg, int& i) {
        if (arg != "--scale" || i + 1 >= argc) return false;
        odometry_scale = std::stod(argv[++i]);
        return true;
    };
    if (!cslam::cli::parse(argc, argv,
                           {cslam::cli::commonOptions(argc, argv, common),
                            cslam::cli::vloopOptions(argc, argv, vloop_options), scale_option},
                           positional, 2, 2, usage)) {
        return 1;
    }
    const fs::path dataset = positional[0];
    const fs::path odometry_dir = positional[1];

    try {
        const std::vector<std::string> names =
            cslam::readNames((odometry_dir / "keyframes.txt").string());
        std::map<std::string, cv::Matx44d> poses;
        for (const auto& [name, T] : cslam::readTrajectory((odometry_dir / "trajectory.txt").string())) {
            poses[name] = T;
        }

        const fs::path out = common.output_dir;
        fs::create_directories(out);
        cslam::LoopWriter loops_file((out / "loops.txt").string());
        // The keyframe files hold only names and poses: no local features or 3D
        // points, so loops found here cannot be verified (they stay tentative).
        std::cout << "Standalone run: loops are not verified (no local features / 3D points; "
                     "use colmap_slam for verified loops)\n";

        cslam::VLoopDetector detector(vloop_options);
        cv::Size keyframe_size;  // image size * odometry scale
        if (!names.empty()) {
            const cv::Mat first = cv::imread((fs::path(cslam::imageDir(dataset.string(), "cam0")) / names[0]).string(),
                                             cv::IMREAD_GRAYSCALE);
            if (first.empty()) throw std::runtime_error("Cannot read " + names[0]);
            keyframe_size = {cvRound(first.cols * odometry_scale), cvRound(first.rows * odometry_scale)};
            detector.warmUp(keyframe_size);
        }
        std::cout << "NetVLAD on " << detector.device() << "\n";
        cslam::Viewer viewer;
        if (common.gui) {
            // Every frame of the odometry run, with the keyframes marked.
            std::map<std::string, cslam::KeyframeId> kf_ids;
            for (size_t i = 0; i < names.size(); ++i) kf_ids[names[i]] = static_cast<cslam::KeyframeId>(i);
            for (const auto& [name, T] : cslam::readTrajectory((odometry_dir / "trajectory.txt").string())) {
                cslam::FrameResult r;
                r.name = name;
                r.T_world_cam = T;
                r.pose_updated = true;
                const auto it = kf_ids.find(name);
                r.is_keyframe = it != kf_ids.end();
                if (r.is_keyframe) r.keyframe_id = it->second;
                viewer.addFrame(r);
            }
        }

        std::cout << "Keyframes: " << names.size() << "\n";
        double total_ms = 0.0;
        for (size_t i = 0; i < names.size(); ++i) {
            cslam::Keyframe kf;
            kf.id = static_cast<cslam::KeyframeId>(i);
            kf.name = names[i];
            kf.image_path = (fs::path(cslam::imageDir(dataset.string(), "cam0")) / names[i]).string();
            kf.image_size = keyframe_size;
            kf.image_scale = odometry_scale;
            if (const auto it = poses.find(names[i]); it != poses.end()) kf.T_world_cam = it->second;
            if (!vloop_options.color_from_disk) {
                kf.image = cv::imread(kf.image_path, cv::IMREAD_GRAYSCALE);
                if (kf.image.empty()) throw std::runtime_error("Cannot read " + kf.image_path);
            }

            const cslam::VLoopResult r = detector.process(kf);
            total_ms += r.time_ms;
            if (r.loop) {
                const cslam::LoopCandidate& loop = *r.loop;
                cslam::cli::printLoop(loop, names[loop.query], names[loop.match]);
                loops_file.write(loop, names[loop.query], names[loop.match]);
                viewer.addLoop(loop);
            }
            if (common.gui) {
                viewer.setStatus("vloop", cv::format("keyframe %zu / %zu, %.0f ms", i + 1,
                                                     names.size(), r.time_ms));
                viewer.show();
                const int key = cv::pollKey();
                if (key == 'q' || key == 27) break;
            }
        }
        std::cout << "Done: " << detector.size() << " keyframes, "
                  << cv::format("%.1f ms per keyframe", total_ms / std::max<size_t>(detector.size(), 1))
                  << ". Results in " << out << "\n";
        if (common.gui) cslam::cli::waitForKey();
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
