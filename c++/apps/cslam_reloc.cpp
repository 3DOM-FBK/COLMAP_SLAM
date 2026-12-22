// Module 5 standalone: relocalization of one image in a LiDAR map.
//
//   cslam_reloc --points3D_las CLOUD (.las or .e57) --cam0_undistorted DIR
//               [--cam1_undistorted DIR] --trajectory_las FILE --query_image FILE
//               --calibration FILE [options]
//
// 1. Gallery: the images of cam0 (and cam1) with their poses (trajectory.las
//    interpolated at the times in *ImgTime.txt, plus the camera mounting of the
//    calibration file); NetVLAD descriptors, SuperPoint keypoints, and the 3D
//    point of the cloud behind each keypoint.
// 2. Query: most similar gallery images by NetVLAD, SuperPoint matching, and
//    resection on the matched 3D points (PoseLib).
//
// Output (in --output): query_pose.txt (world coordinates of the inputs) and the
// two viewer images (reloc_map.png, reloc_matches.png); windows with --gui.
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <set>
#include <string>
#include <vector>

#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>

#include "cslam/io.h"
#include "cslam/reloc/point_cloud.h"
#include "cslam/reloc/relocalizer.h"
#include "cslam/reloc/reloc_viewer.h"
#include "cslam/reloc/trajectory.h"

namespace fs = std::filesystem;
using namespace cslam::reloc;

namespace {

const char* kUsage = R"(Usage: cslam_reloc --points3D_las CLOUD --cam0_undistorted DIR --trajectory_las FILE
                   --query_image FILE --calibration FILE [options]

inputs:
  --points3D_las FILE     LiDAR point cloud, .las (uncompressed) or .e57
  --cam0_undistorted DIR  undistorted cam0 images and their *ImgTime.txt (index time)
  --cam1_undistorted DIR  same for cam1 (optional; adds its images to the gallery)
  --trajectory_las FILE   scanner trajectory: gps_time and roll, pitch, yaw per point
  --query_image FILE      undistorted image to localize
  --calibration FILE      intrinsics and mounting of cam0 / cam1 (calibration/calibration_l40.yaml)
options:
  --query-camera cam0|cam1  camera of the query image (default cam0)
  --scale S               images resized by S before SuperPoint (default 0.2)
  --features N            SuperPoint keypoints per image (default 4000)
  --top-k N               gallery candidates tried, by NetVLAD (default 10)
  --voxel V               keep one cloud point per V metres (default 0.02, 0 = all)
  --max-depth D           ignore cloud points farther than D metres (default 80)
  --min-inliers N         inliers for a pose (default 20)
  --reproj PX             resection threshold, pixels of the resized image (default 3)
  --ratio R               SuperPoint matching ratio test (default 0.9)
  --netvlad FILE          NetVLAD ONNX model (default models/netvlad_pitts30k.onnx)
  --device cuda|cpu       NetVLAD and SuperPoint (default cuda, CPU fallback)
  --exclude NAME          leave this image out of the gallery (repeatable), e.g. to
                          test with a gallery image as query
  --ground-truth NAME     gallery image whose pose is the query's true pose: prints
                          the error and draws it (magenta)
  -o, --output DIR        output folder (default output_reloc)
  --gui                   show the windows (any key closes them)
)";

struct Args {
    std::string cloud, cam0, cam1, trajectory, query, calibration;
    std::string query_camera = "cam0", output = "output_reloc", ground_truth;
    std::set<std::string> exclude;
    double voxel = 0.02;
    bool gui = false;
    RelocOptions options;
};

bool parseArgs(int argc, char** argv, Args& a) {
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const bool v = i + 1 < argc;
        try {
            if (arg == "--points3D_las" && v) a.cloud = argv[++i];
            else if (arg == "--cam0_undistorted" && v) a.cam0 = argv[++i];
            else if (arg == "--cam1_undistorted" && v) a.cam1 = argv[++i];
            else if (arg == "--trajectory_las" && v) a.trajectory = argv[++i];
            else if (arg == "--query_image" && v) a.query = argv[++i];
            else if (arg == "--calibration" && v) a.calibration = argv[++i];
            else if (arg == "--query-camera" && v) a.query_camera = argv[++i];
            else if (arg == "--scale" && v) a.options.image_scale = std::stod(argv[++i]);
            else if (arg == "--features" && v) a.options.num_features = std::stoi(argv[++i]);
            else if (arg == "--top-k" && v) a.options.top_k = std::stoi(argv[++i]);
            else if (arg == "--voxel" && v) a.voxel = std::stod(argv[++i]);
            else if (arg == "--max-depth" && v) a.options.max_depth = std::stod(argv[++i]);
            else if (arg == "--min-inliers" && v) a.options.min_inliers = std::stoi(argv[++i]);
            else if (arg == "--reproj" && v) a.options.max_reproj_px = std::stod(argv[++i]);
            else if (arg == "--ratio" && v) a.options.ratio_test = std::stod(argv[++i]);
            else if (arg == "--netvlad" && v) a.options.netvlad_model = argv[++i];
            else if (arg == "--device" && v) a.options.device = argv[++i];
            else if (arg == "--exclude" && v) a.exclude.insert(argv[++i]);
            else if (arg == "--ground-truth" && v) a.ground_truth = argv[++i];
            else if ((arg == "-o" || arg == "--output") && v) a.output = argv[++i];
            else if (arg == "--gui") a.gui = true;
            else {
                std::cerr << "Unknown option or missing value: " << arg << "\n";
                return false;
            }
        } catch (const std::exception&) {
            std::cerr << "Invalid value for " << arg << "\n";
            return false;
        }
    }
    if (a.cloud.empty() || a.cam0.empty() || a.trajectory.empty() || a.query.empty() || a.calibration.empty()) {
        std::cerr << "Missing a required input.\n";
        return false;
    }
    return true;
}

double seconds(int64 start) { return (cv::getTickCount() - start) / cv::getTickFrequency(); }

}  // namespace

int main(int argc, char** argv) {
    Args args;
    if (!parseArgs(argc, argv, args)) {
        std::cerr << kUsage;
        return 1;
    }
    try {
        // Trajectory first: its first point is the origin of the local
        // coordinates (UTM numbers do not fit in floats).
        int64 t0 = cv::getTickCount();
        const Trajectory trajectory = Trajectory::fromLas(args.trajectory);
        const cv::Vec3d origin = trajectory.samples().front().position;
        std::cout << "Trajectory: " << trajectory.samples().size() << " poses, "
                  << cv::format("%.1f s", trajectory.samples().back().time - trajectory.samples().front().time)
                  << "\n";

        std::vector<CameraCalibration> cameras{loadCameraCalibration(args.calibration, "cam0")};
        std::vector<GalleryImage> all = listCameraImages(args.cam0, 0, cameras[0], trajectory, origin);
        if (!args.cam1.empty()) {
            cameras.push_back(loadCameraCalibration(args.calibration, "cam1"));
            const auto cam1 = listCameraImages(args.cam1, 1, cameras[1], trajectory, origin);
            all.insert(all.end(), cam1.begin(), cam1.end());
        }
        std::vector<GalleryImage> gallery;
        const GalleryImage* truth = nullptr;
        for (const auto& g : all) {
            if (g.name == args.ground_truth) truth = &g;
            if (!args.exclude.count(g.name)) gallery.push_back(g);
        }
        if (!args.ground_truth.empty() && !truth) throw std::runtime_error("--ground-truth: no image " + args.ground_truth);
        std::cout << "Gallery: " << gallery.size() << " images (" << all.size() - gallery.size() << " excluded)\n";

        t0 = cv::getTickCount();
        const PointCloud cloud = readPointCloud(args.cloud, origin, args.voxel);
        std::cout << "Point cloud: " << cloud.points.size() << " points (voxel " << args.voxel << " m), "
                  << cv::format("%.1f s", seconds(t0)) << "\n";

        Relocalizer relocalizer(args.options);
        std::cout << "NetVLAD and SuperPoint on " << relocalizer.device() << "\n";
        t0 = cv::getTickCount();
        relocalizer.buildGallery(gallery, cameras, cloud);
        size_t points = 0;
        for (size_t i = 0; i < gallery.size(); ++i) points += relocalizer.numGalleryPoints(static_cast<int>(i));
        std::cout << cv::format("Gallery ready in %.1f s: %.0f keypoints with a 3D point per image\n",
                                seconds(t0), static_cast<double>(points) / std::max<size_t>(1, gallery.size()));

        const cv::Mat query = cv::imread(args.query, cv::IMREAD_GRAYSCALE);
        if (query.empty()) throw std::runtime_error("Cannot read " + args.query);
        const CameraCalibration& query_camera = args.query_camera == "cam1" && cameras.size() > 1 ? cameras[1]
                                                                                                 : cameras[0];
        const RelocResult r = relocalizer.localize(query, query_camera);

        for (const auto& c : r.candidates) {
            std::cout << cv::format("Candidate %s: NetVLAD %.3f, %d matches, %d inliers\n",
                                    gallery[c.index].name.c_str(), c.similarity, c.matches, c.inliers);
        }
        std::string status;
        fs::create_directories(args.output);
        if (r.success) {
            const cv::Matx44d& T = r.T_world_cam;
            const cv::Vec4d q = cslam::rotationToQuaternion(T);
            std::cout << cv::format("Localized on %s: %d matches, %d inliers, %.0f ms\n",
                                    gallery[r.gallery_index].name.c_str(), r.num_matches, r.num_inliers, r.time_ms)
                      << cv::format("Position: %.3f %.3f %.3f\n", T(0, 3) + origin[0], T(1, 3) + origin[1],
                                    T(2, 3) + origin[2]);
            std::ofstream out(fs::path(args.output) / "query_pose.txt");
            out << "# image x y z qw qx qy qz (camera to world; camera x right, y down, z forward)\n"
                << std::fixed << std::setprecision(6) << fs::path(args.query).filename().string() << ' '
                << T(0, 3) + origin[0] << ' ' << T(1, 3) + origin[1] << ' ' << T(2, 3) + origin[2] << ' '
                << q[0] << ' ' << q[1] << ' ' << q[2] << ' ' << q[3] << '\n';
            if (truth) {
                const cv::Matx44d& G = truth->T_world_cam;
                const double dp = std::hypot(T(0, 3) - G(0, 3), T(1, 3) - G(1, 3), T(2, 3) - G(2, 3));
                const cv::Matx33d dR = cv::Matx33d(T.get_minor<3, 3>(0, 0)).t() * cv::Matx33d(G.get_minor<3, 3>(0, 0));
                const double da = std::acos(std::clamp((cv::trace(dR) - 1) / 2, -1.0, 1.0)) * 180 / CV_PI;
                status = cv::format("error vs %s: %.3f m, %.2f deg", truth->name.c_str(), dp, da);
                std::cout << "Ground truth (" << truth->name << "): " << cv::format("%.3f m, %.2f deg\n", dp, da);
            }
        } else {
            std::cout << "NOT localized (" << r.num_inliers << " inliers, " << args.options.min_inliers
                      << " needed)\n";
        }

        RelocViewer viewer(cloud, gallery);
        const cv::Matx44d truth_pose = truth ? truth->T_world_cam : cv::Matx44d::eye();
        const cv::Mat map = viewer.renderMap(r, truth ? &truth_pose : nullptr, status);
        cv::Mat matches;
        if (r.gallery_index >= 0) {
            matches = RelocViewer::renderMatches(relocalizer.loadResized(args.query),
                                                 relocalizer.loadResized(gallery[r.gallery_index].path), r);
        }
        cv::imwrite((fs::path(args.output) / "reloc_map.png").string(), map);
        if (!matches.empty()) cv::imwrite((fs::path(args.output) / "reloc_matches.png").string(), matches);
        std::cout << "Results in " << args.output << "\n";
        if (args.gui) {
            cv::imshow("relocalization map", map);
            if (!matches.empty()) {
                cv::namedWindow("relocalization matches", cv::WINDOW_NORMAL);
                cv::imshow("relocalization matches", matches);
            }
            std::cout << "Press any key in a window to close.\n";
            cv::waitKey(0);
        }
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
