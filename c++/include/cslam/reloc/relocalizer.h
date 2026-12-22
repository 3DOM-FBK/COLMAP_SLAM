// Module 5: relocalization of a single image in a LiDAR map.
//
// Gallery: the undistorted images of a mapping run (cam0, optionally cam1),
// each with its pose (scanner trajectory interpolated at the image time, plus
// the camera mounting). For every gallery image: a NetVLAD global descriptor,
// SuperPoint keypoints and descriptors, and for each keypoint the 3D point of
// the LiDAR cloud seen there (from a depth buffer of the cloud projected into
// the image).
//
// Query: NetVLAD retrieval of the most similar gallery images, SuperPoint
// matching with each, and resection of the query camera on the matched 3D
// points (PoseLib LO-RANSAC P3P + refinement). The candidate with the most
// inliers wins.
//
// Like the other modules it knows nothing about files or windows beyond its
// inputs; cslam_reloc (apps/cslam_reloc.cpp) wires it to the data.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "cslam/reloc/point_cloud.h"
#include "cslam/reloc/trajectory.h"

namespace cslam::reloc {

// Undistorted pinhole camera and its mounting on the scanner body.
struct CameraCalibration {
    std::string name;                         // "cam0", "cam1"
    cv::Matx33d K = cv::Matx33d::eye();
    cv::Size size;
    cv::Matx44d T_body_cam = cv::Matx44d::eye();  // p_body = T * p_cam (camera: x right, y down, z forward)
};

// Reads `camera` ("cam0") from a calibration file: model PINHOLE, width,
// height, params [fx, fy, cx, cy], body_rotation [x, y, z, w],
// body_translation [x, y, z] (see calibration/calibration_l40.yaml).
CameraCalibration loadCameraCalibration(const std::string& path, const std::string& camera);

struct GalleryImage {
    std::string name;  // file name
    std::string path;
    int camera = 0;    // index into the calibrations given to buildGallery
    double time = 0;
    cv::Matx44d T_world_cam = cv::Matx44d::eye();  // world relative to the cloud origin
};

// Images of one camera folder with their poses. Times are read from the
// "*ImgTime.txt" file in the folder (lines "index time"; index = the number in
// the image name); poses = trajectory at that time * camera mounting, with the
// translation relative to `origin`. Images outside the trajectory are skipped.
std::vector<GalleryImage> listCameraImages(const std::string& dir, int camera,
                                           const CameraCalibration& calibration,
                                           const Trajectory& trajectory, const cv::Vec3d& origin);

struct RelocOptions {
    std::string netvlad_model = "models/netvlad_pitts30k.onnx";
    std::string models_dir;      // SuperPoint ONNX model ("" = colmap-odometry's models/)
    std::string device = "cuda";  // NetVLAD and SuperPoint: cuda (CPU fallback) or cpu
    double image_scale = 0.2;    // images resized by this before SuperPoint (51 MP -> 2 MP;
                                 // 0.25 does not fit a 4 GB GPU with NetVLAD)
    double netvlad_scale = 0.5;  // NetVLAD input: the resized image, resized again by this
    int num_features = 4000;     // SuperPoint keypoints per image
    int top_k = 10;              // gallery candidates tried, by NetVLAD similarity
    double ratio_test = 0.9;     // SuperPoint matching (L2, Lowe's ratio); 0.8 keeps too few
                                 // matches between these wide-angle views
    double max_reproj_px = 3.0;  // resection RANSAC threshold, pixels of the resized image
    int min_inliers = 20;        // a pose needs at least this many inliers
    double max_depth = 80.0;     // metres: farther cloud points are ignored
    int depth_search_px = 2;     // a keypoint takes the nearest point within this radius
};

struct RelocResult {
    bool success = false;
    cv::Matx44d T_world_cam = cv::Matx44d::eye();  // query pose, world relative to the cloud origin
    int gallery_index = -1;      // best gallery image
    double similarity = 0;       // its NetVLAD similarity
    int num_matches = 0, num_inliers = 0;
    // Matches of the best candidate (pixels of the resized images), and inliers.
    std::vector<cv::Point2f> query_points, gallery_points;
    std::vector<char> inliers;
    std::vector<std::pair<int, double>> ranking;  // top_k candidates: gallery index, similarity
    struct Candidate { int index; double similarity; int matches, inliers; };
    std::vector<Candidate> candidates;  // what each tried candidate gave
    double time_ms = 0;
};

class Relocalizer {
public:
    explicit Relocalizer(const RelocOptions& options);
    ~Relocalizer();
    Relocalizer(const Relocalizer&) = delete;
    Relocalizer& operator=(const Relocalizer&) = delete;

    // Features of every gallery image and their 3D points from `cloud`
    // (expressed relative to the same origin as the image poses).
    void buildGallery(std::vector<GalleryImage> images, const std::vector<CameraCalibration>& cameras,
                      const PointCloud& cloud);

    // Localizes an undistorted image taken with `camera` (its K is rescaled if
    // the image size differs from the calibration).
    RelocResult localize(const cv::Mat& image, const CameraCalibration& camera) const;

    const std::vector<GalleryImage>& gallery() const;
    // Keypoints with a 3D point, per gallery image.
    size_t numGalleryPoints(int index) const;
    // A gallery image resized like for SuperPoint (for display).
    cv::Mat loadResized(const std::string& path) const;
    const std::string& device() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace cslam::reloc
