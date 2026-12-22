// Point clouds and LAS files for the relocalization module.
//
// Large georeferenced clouds (UTM coordinates) are stored as float offsets from
// an origin chosen by the caller, so tens of millions of points fit in memory
// without losing precision.
#pragma once

#include <functional>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

namespace cslam::reloc {

struct PointCloud {
    cv::Vec3d origin;                // world = origin + point
    std::vector<cv::Vec3f> points;
};

// Reads a LAS (uncompressed, versions 1.0-1.4, any point format) or E57 file
// (all scans, cartesian coordinates, scan poses applied; invalid points
// skipped), by extension. Points are stored relative to `origin`. With
// voxel > 0 only one point per voxel (cube of that side, metres) is kept.
PointCloud readPointCloud(const std::string& path, const cv::Vec3d& origin, double voxel = 0.0);

// One record of a LAS file: coordinates (scale and offset applied), GPS time
// (NaN if the point format has none) and the requested extra-bytes dimensions.
struct LasPoint {
    cv::Vec3d xyz;
    double gps_time;
    std::vector<double> extra;  // in the order of `extra_names`
};

// Calls `callback` for every point of a LAS file. `extra_names` are extra-bytes
// dimensions (LAS 1.4 "Extra Bytes" VLR) to read, e.g. {"roll", "pitch",
// "yaw"}; throws if one is missing. Returns the number of points.
size_t readLas(const std::string& path, const std::vector<std::string>& extra_names,
               const std::function<void(const LasPoint&)>& callback);

}  // namespace cslam::reloc
