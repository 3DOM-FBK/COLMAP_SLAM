// Accuracy of an estimated trajectory against ground truth positions.
#pragma once

#include <vector>

#include <opencv2/core.hpp>

namespace cslam {

struct AlignResult {
    bool ok = false;
    double scale = 1;  // ground truth = scale * R * estimate + t
    double rmse = 0, mean = 0, median = 0, max = 0;  // position error after the alignment (m)
    int count = 0;
};

// Umeyama similarity alignment (rotation, translation and scale, the scale of a
// monocular trajectory is arbitrary) of `est` onto `gt`, same order and length.
// Needs at least 3 points that are not on a line (ok = false otherwise).
// fix_scale: rigid alignment only (scale = 1), for metric trajectories.
AlignResult alignSim3(const std::vector<cv::Point3d>& est, const std::vector<cv::Point3d>& gt,
                     bool fix_scale = false);

}  // namespace cslam
