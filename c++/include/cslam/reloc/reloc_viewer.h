// Minimal viewer of a relocalization (OpenCV windows), in the style of
// cslam::Viewer:
//   map window      top view (east, north) of the LiDAR cloud (gray density),
//                   gallery cameras (green: cam0, cyan: cam1), NetVLAD
//                   candidates (orange), the chosen gallery image (yellow), the
//                   query pose (white dot, red: viewing direction) and, if
//                   known, the ground truth (magenta)
//   matches window  query | chosen gallery image, inlier matches (green) and
//                   rejected matches (red)
#pragma once

#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "cslam/reloc/point_cloud.h"
#include "cslam/reloc/relocalizer.h"

namespace cslam::reloc {

class RelocViewer {
public:
    // The cloud is rasterized once, over the area of the gallery cameras.
    RelocViewer(const PointCloud& cloud, const std::vector<GalleryImage>& gallery, int size = 800);

    cv::Mat renderMap(const RelocResult& result, const cv::Matx44d* ground_truth = nullptr,
                      const std::string& status = "") const;
    static cv::Mat renderMatches(const cv::Mat& query, const cv::Mat& gallery_image,
                                 const RelocResult& result, int height = 700);

private:
    cv::Point toPixel(double east, double north) const;

    std::vector<GalleryImage> gallery_;
    cv::Mat background_;
    double min_x_ = 0, max_y_ = 0, scale_ = 1;  // pixel = ((x - min_x), (max_y - y)) * scale
    int size_;
};

}  // namespace cslam::reloc
