// Floor optical-flow velocity estimator (no ROS dependency).
//
// A camera looks straight down at the floor from a known height. Between two
// frames the floor moves in the image by a 2-D similarity (rotation + shift);
// the robot velocity is the opposite of that motion scaled by height / fx.
//
// Image axes: u right, v down. img_to_base maps the image-plane displacement
// (du, dv) of the *camera over the floor* to base axes (x forward, y left).
//
// Every frame is gated. An invalid pair yields no velocity: on sensor noise
// the tracker still "finds" a few pixels of motion.
#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "tracking_odom/fastcv_lk.hpp"

namespace tracking_odom
{

struct FlowParams
{
  // geometry, full-resolution pixels
  double fx = 563.333;
  double cx = 640.0;
  double cy = 400.0;
  double height_m = 0.12;
  double height_std_m = 0.01;
  double scale = 0.5;  // processing resolution relative to full
  std::array<double, 4> img_to_base{0.0, -1.0, -1.0, 0.0};  // row-major 2x2
  double cam_x_m = -0.3;  // lever arm in the output frame
  double cam_y_m = 0.0;
  cv::Mat ignore_mask;  // CV_8U, 0 = ignore, any resolution
  // features / tracking
  int max_corners = 300;
  double min_dist = 12.0;
  int grid_x = 8;
  int grid_y = 5;
  int levels = 4;
  int win = 21;
  double dog_lo = 1.0;
  double dog_hi = 8.0;
  // CPU savers (the flow ran at ~200% of a core, see README)
  bool use_fastcv = false;  // LK on FastCV (needs a build with FastCV; falls back to OpenCV)
  int fastcv_mode = 0;      // 0 CPU/NEON, 1 performance, 2 DSP offload
  int fastcv_win = 9;       // LK window (odd); FastCV suggests 5, 7 or 9
  int fastcv_levels = 5;    // its small window needs one level more than OpenCV's 21 px
  int stats_every = 5;      // noise sigma / texture SNR are refreshed every N frames
  bool features_half = true;  // corners on the half-resolution image (3x cheaper)
  double fb_px = 0.5;
  double ransac_px = 1.0;
  double max_dt_s = 0.2;
  // validity gate
  double min_usable = 0.5;
  double min_range = 20.0;
  double min_tex_snr = 3.0;
  int min_corners = 30;
  double min_coverage = 0.4;
  int min_inliers = 20;
  double min_inlier_ratio = 0.6;
  double max_pc_disagree_px = 3.0;
  double min_pc_resp = 0.2;
  double var_floor = 1e-4;  // (m/s)^2
  double var_floor_wz = 1e-4;  // (rad/s)^2, added to the fitted yaw-rate variance
  double max_scale_dev = 0.05;  // |similarity scale - 1| above this is not a flat floor
};

struct FlowResult
{
  bool valid = false;
  std::vector<std::string> why;
  int64_t stamp_ns = 0;  // midpoint of the frame pair
  double vx = 0.0;       // output frame, m/s
  double vy = 0.0;
  double wz = 0.0;       // from image rotation, rad/s (used for the lever arm)
  std::array<double, 4> cov_xy{0, 0, 0, 0};
  double var_wz = 0.0;   // (rad/s)^2, scale-free: image rotation = robot yaw
  std::map<std::string, double> metrics;
};

class FlowEstimator
{
public:
  explicit FlowEstimator(const FlowParams & p);
  ~FlowEstimator();
  void reset();
  const FlowParams & params() const {return p_;}
  // gray: CV_8U at processing resolution (already scaled by params().scale)
  FlowResult process(const cv::Mat & gray, int64_t t_ns);

private:
  struct Prev
  {
    int64_t t_ns;
    cv::Mat bp;
    cv::Mat bph;     // bp at half resolution (corners, phase correlation)
    cv::Mat usable;
    cv::Mat usableh;
    bool ok;
  };
  void frame_stats(
    const cv::Mat & g, cv::Mat & usable, std::map<std::string, double> & m,
    std::vector<std::string> & why);
  const cv::Mat & ignore_for(const cv::Size & s);

  FlowParams p_;
  cv::Matx22d A_;
  std::optional<Prev> prev_;
  std::optional<cv::Point2f> prev_shift_;
  cv::Mat mask_cache_;
  cv::Mat hann_;
  std::unique_ptr<FastcvLk> lk_;
  int stats_age_ = 0;
  double cached_sigma_ = -1.0;
  double cached_tex_ = 0.0;
};

// helpers, exposed for tests
double noise_sigma(const cv::Mat & gray, const cv::Mat & mask);
cv::Mat min_eig(const cv::Mat & gray, int block);
cv::Mat bandpass(const cv::Mat & gray, double lo, double hi);

}  // namespace tracking_odom
