#include "preview.h"

#include <algorithm>

#include <opencv2/imgproc.hpp>

namespace cslam {

cv::Mat renderPreview(const cv::Mat& gray, const FrameResult& r, int width) {
    cv::Mat small;
    const double scale = static_cast<double>(width) / std::max(gray.cols, 1);
    cv::resize(gray, small, cv::Size(), scale, scale, cv::INTER_AREA);
    cv::Mat canvas;
    cv::cvtColor(small, canvas, cv::COLOR_GRAY2BGRA);

    // Vector coordinates are in pixels of the processed (resized) image.
    if (r.image_width > 0) {
        const float s = static_cast<float>(width) / static_cast<float>(r.image_width);
        const cv::Scalar green(0, 255, 0, 255);
        for (const auto& v : r.vectors) {
            const cv::Point2f a = v.first * s, b = v.second * s;
            cv::line(canvas, a, b, green, 1, cv::LINE_AA);
            cv::circle(canvas, b, 2, green, -1, cv::LINE_AA);
        }
    }

    // The keyframe and IMU lights are drawn by the UI (MainActivity), next to the rotated image.
    return canvas;
}

}  // namespace cslam
