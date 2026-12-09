// Check of the self-calibration bundle adjustment against a COLMAP reconstruction.
//
// Reads a COLMAP text model (cameras.txt with one RADIAL / SIMPLE_RADIAL / SIMPLE_PINHOLE /
// PINHOLE camera, images.txt, points3D.txt) from a directory, gives the poses, 3D points
// and raw 2D observations to refineFocal() with deliberately wrong intrinsics (and
// optionally noisy structure), and reports how close the refined focal length and radial
// distortion come to the COLMAP ones. The principal point is fixed at the image centre
// by the adjustment: COLMAP's one is printed for comparison.
#pragma once

#include <string>

namespace cslam {

// f0, k1_0, k2_0: initial intrinsics. noise: scale of the perturbation added to poses
// (rotation 0.01 rad, translation 0.05 units) and points (0.15 units) before the
// adjustment; 0 = exact COLMAP structure. Returns a multi-line report.
std::string runColmapBaCheck(const std::string& dir, double f0, double k1_0, double k2_0,
                             double noise, bool refine_distortion);

}  // namespace cslam
