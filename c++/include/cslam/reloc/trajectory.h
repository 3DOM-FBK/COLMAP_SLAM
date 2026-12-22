// Scanner trajectory read from a LAS file: one point per epoch, with the GPS
// time and the body orientation as extra bytes "roll", "pitch", "yaw"
// (radians, R_world_body = Rz(yaw) * Ry(pitch) * Rx(roll)), as written by
// SHARE SLAM / Topogeos scanners (trajectory.las).
#pragma once

#include <string>
#include <vector>

#include <opencv2/core.hpp>

namespace cslam::reloc {

class Trajectory {
public:
    struct Sample {
        double time;
        cv::Vec3d position;      // world
        cv::Vec4d quaternion;    // R_world_body as [w, x, y, z]
    };

    static Trajectory fromLas(const std::string& path);

    // Pose of the body at `time` (linear position, slerp rotation). False
    // outside the time span.
    bool interpolate(double time, cv::Matx44d& T_world_body) const;

    const std::vector<Sample>& samples() const { return samples_; }

private:
    std::vector<Sample> samples_;  // sorted by time
};

// Rotation matrix of a unit quaternion [w, x, y, z], and back.
cv::Matx33d quaternionToMatrix(const cv::Vec4d& q);
cv::Vec4d matrixToQuaternion(const cv::Matx33d& R);

}  // namespace cslam::reloc
