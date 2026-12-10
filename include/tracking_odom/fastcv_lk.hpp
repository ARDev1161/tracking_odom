// Pyramidal Lucas-Kanade on Qualcomm FastCV (NEON, or the Hexagon DSP in offload mode).
//
// Replaces cv::calcOpticalFlowPyrLK for the two (forward / backward) tracking passes:
// OpenCV spreads each pass over all cores (about 30 ms of CPU per frame pair), FastCV needs
// 1-2 ms. Built only when fastcv.h and libfastcvopt are found (TRACKING_ODOM_WITH_FASTCV).
#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include <opencv2/core.hpp>

namespace tracking_odom
{

class FastcvLk
{
public:
  // mode: 0 CPU (NEON, lowest latency), 1 performance (CPU/DSP/GPU as FastCV decides),
  // 2 CPU offload (DSP: ~1 ms of CPU, ~5 ms wall)
  static bool available();
  explicit FastcvLk(int mode);
  ~FastcvLk();
  FastcvLk(const FastcvLk &) = delete;
  FastcvLk & operator=(const FastcvLk &) = delete;

  // Builds the pyramid of the new frame (the previous one is kept for the backward pass).
  // Returns false when FastCV failed; the caller falls back to OpenCV.
  bool push_frame(const cv::Mat & gray, int levels);
  // Track p0 from the previous to the newest frame. p1 holds the initial estimate when
  // use_estimate is set and receives the result.
  bool forward(
    const std::vector<cv::Point2f> & p0, std::vector<cv::Point2f> & p1,
    std::vector<uint8_t> & ok, bool use_estimate, int win);
  // Track p1 from the newest frame back to the previous one.
  bool backward(
    const std::vector<cv::Point2f> & p1, std::vector<cv::Point2f> & pb,
    std::vector<uint8_t> & ok, int win);
  bool has_pair() const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace tracking_odom
