#pragma once
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <vector>

struct BeadMetrics {
    double peakAboveBackground = 0.0;
    double fraction3x3 = -1.0; // unavailable for a flat ROI or a peak on its edge
};

// A single bright bead on a dark background. Input is the original float BGR ROI.
inline BeadMetrics measure_bead(const cv::Mat& image) {
    CV_Assert(image.type() == CV_32FC3 && image.cols >= 3 && image.rows >= 3);
    cv::Mat gray;
    cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    std::vector<float> border;
    for (int y = 0; y < gray.rows; ++y)
        for (int x = 0; x < gray.cols; ++x)
            if (x == 0 || y == 0 || x == gray.cols - 1 || y == gray.rows - 1)
                border.push_back(gray.at<float>(y, x));
    std::sort(border.begin(), border.end());
    const auto mid = border.size() / 2;
    const double background = 0.5 * (border[mid - 1] + border[mid]);
    cv::Point peak;
    double maximum;
    cv::minMaxLoc(gray, nullptr, &maximum, nullptr, &peak);
    BeadMetrics result;
    result.peakAboveBackground = maximum - background;
    if (result.peakAboveBackground <= 1e-8 || peak.x == 0 || peak.y == 0 ||
        peak.x == gray.cols - 1 || peak.y == gray.rows - 1)
        return result;
    cv::Mat signal;
    cv::threshold(gray - background, signal, 0, 0, cv::THRESH_TOZERO);
    const cv::Rect core(peak.x - 1, peak.y - 1, 3, 3);
    result.fraction3x3 = cv::sum(signal(core))[0] / cv::sum(signal)[0];
    return result;
}
