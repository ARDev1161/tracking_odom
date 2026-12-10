#include "tracking_odom/flow_estimator.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <set>
#include <utility>
#include <vector>

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>

namespace tracking_odom
{
namespace
{
constexpr int kDark = 8;
constexpr int kBright = 247;

double ms_since(std::chrono::steady_clock::time_point t0)
{
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

double median_of(std::vector<float> v)
{
  if (v.empty()) {return 0.0;}
  auto mid = v.begin() + v.size() / 2;
  std::nth_element(v.begin(), mid, v.end());
  return *mid;
}
}  // namespace

double noise_sigma(const cv::Mat & gray, const cv::Mat & mask)
{
  // Immerkaer fast noise estimate, only over mask pixels (clipped areas have no noise)
  static const cv::Mat k = (cv::Mat_<float>(3, 3) << 1, -2, 1, -2, 4, -2, 1, -2, 1);
  cv::Mat r;
  cv::filter2D(gray, r, CV_32F, k);
  r = cv::abs(r);
  const cv::Rect in(1, 1, gray.cols - 2, gray.rows - 2);
  cv::Mat m = mask(in);
  const int n = cv::countNonZero(m);
  if (n < 1000) {return std::nan("");}
  return std::sqrt(M_PI / 2.0) * cv::mean(r(in), m)[0] / 6.0;
}

cv::Mat min_eig(const cv::Mat & gray, int block)
{
  cv::Mat g, ix, iy;
  gray.convertTo(g, CV_32F);
  cv::Sobel(g, ix, CV_32F, 1, 0, 3);
  cv::Sobel(g, iy, CV_32F, 0, 1, 3);
  cv::Mat a, b, c;
  cv::boxFilter(ix.mul(ix), a, -1, cv::Size(block, block));
  cv::boxFilter(iy.mul(iy), c, -1, cv::Size(block, block));
  cv::boxFilter(ix.mul(iy), b, -1, cv::Size(block, block));
  cv::Mat d = (a - c) * 0.5, root;
  cv::sqrt(d.mul(d) + b.mul(b), root);
  return (a + c) * 0.5 - root;
}

cv::Mat bandpass(const cv::Mat & gray, double lo, double hi)
{
  // DoG band-pass + per-frame normalisation: removes sensor noise, vignetting
  // and slow illumination changes; features and flow see the floor texture.
  // The wide blur is computed on a downscaled image (a Gaussian of sigma 8 on the full
  // image cost 22 ms of CPU per frame; 1/4 size with sigma 2 gives the same low-pass).
  cv::Mat g, b1, b2, out;
  gray.convertTo(g, CV_32F);
  cv::GaussianBlur(g, b1, cv::Size(), lo);
  const int f = std::min(4, std::max(1, static_cast<int>(hi / 2.0)));
  if (f > 1) {
    cv::Mat small;
    cv::resize(g, small, cv::Size(g.cols / f, g.rows / f), 0, 0, cv::INTER_AREA);
    cv::GaussianBlur(small, small, cv::Size(), hi / f);
    cv::resize(small, b2, g.size(), 0, 0, cv::INTER_LINEAR);
  } else {
    cv::GaussianBlur(g, b2, cv::Size(), hi);
  }
  cv::Mat d = b1 - b2;
  cv::Scalar mean, sd;
  cv::meanStdDev(d, mean, sd);
  d.convertTo(out, CV_8U, 32.0 / (sd[0] + 1e-6), 128.0);
  return out;
}

FlowEstimator::FlowEstimator(const FlowParams & p)
: p_(p), A_(p.img_to_base[0], p.img_to_base[1], p.img_to_base[2], p.img_to_base[3])
{
  if (p_.use_fastcv && FastcvLk::available()) {lk_ = std::make_unique<FastcvLk>(p_.fastcv_mode);}
}

FlowEstimator::~FlowEstimator() = default;

void FlowEstimator::reset()
{
  stats_age_ = 0;
  prev_.reset();
  prev_shift_.reset();
}

const cv::Mat & FlowEstimator::ignore_for(const cv::Size & s)
{
  if (!p_.ignore_mask.empty() && mask_cache_.size() != s) {
    cv::resize(p_.ignore_mask, mask_cache_, s, 0, 0, cv::INTER_NEAREST);
  }
  return mask_cache_;
}

void FlowEstimator::frame_stats(
  const cv::Mat & g, cv::Mat & usable, std::map<std::string, double> & m,
  std::vector<std::string> & why)
{
  cv::Mat dk = g <= kDark, br = g >= kBright;
  usable = ~(dk | br);
  cv::erode(usable, usable, cv::Mat::ones(9, 9, CV_8U));
  if (!p_.ignore_mask.empty()) {usable &= ignore_for(g.size()) > 0;}
  const double npx = static_cast<double>(g.total());
  m["mean"] = cv::mean(g)[0];
  m["dark"] = cv::countNonZero(dk) / npx;
  m["bright"] = cv::countNonZero(br) / npx;
  m["usable"] = cv::countNonZero(usable) / npx;
  // percentiles from the histogram
  int hist[256] = {0};
  for (int y = 0; y < g.rows; ++y) {
    const uint8_t * r = g.ptr<uint8_t>(y);
    for (int x = 0; x < g.cols; ++x) {++hist[r[x]];}
  }
  double acc = 0;
  int p1 = 0, p99 = 255;
  bool got1 = false;
  for (int i = 0; i < 256; ++i) {
    acc += hist[i];
    if (!got1 && acc >= 0.01 * npx) {p1 = i; got1 = true;}
    if (acc >= 0.99 * npx) {p99 = i; break;}
  }
  m["p1"] = p1;
  m["p99"] = p99;
  // Noise level and texture SNR change slowly: refresh them every stats_every frames.
  const bool refresh = stats_age_ == 0 || stats_age_ >= p_.stats_every;
  double tex = cached_tex_;
  if (refresh) {
    const double s = noise_sigma(g, usable);
    cached_sigma_ = std::isnan(s) ? -1.0 : s;
    stats_age_ = 0;
  }
  ++stats_age_;
  m["sigma"] = cached_sigma_;
  const double s = cached_sigma_;
  if (refresh && m["sigma"] > 0) {
    cv::Mat g2, u2;
    cv::resize(g, g2, cv::Size(g.cols / 2, g.rows / 2), 0, 0, cv::INTER_NEAREST);
    cv::resize(usable, u2, g2.size(), 0, 0, cv::INTER_NEAREST);
    cv::Mat ev = min_eig(g2, 7);
    std::vector<float> vals;
    vals.reserve(ev.total());
    for (int y = 0; y < ev.rows; ++y) {
      const float * e = ev.ptr<float>(y);
      const uint8_t * u = u2.ptr<uint8_t>(y);
      for (int x = 0; x < ev.cols; ++x) {if (u[x]) {vals.push_back(e[x]);}}
    }
    // pure noise of sigma gives Sobel gradient variance 12 sigma^2
    tex = median_of(std::move(vals)) / std::max(12.0 * s * s, 1e-3);
  } else if (refresh) {
    tex = 0.0;
  }
  cached_tex_ = tex;
  m["tex_snr"] = tex;
  if (m["usable"] < p_.min_usable) {why.emplace_back("usable_area");}
  if (p99 - p1 < p_.min_range) {why.emplace_back("dynamic_range");}
  if (tex < p_.min_tex_snr) {why.emplace_back("texture_snr");}
}

FlowResult FlowEstimator::process(const cv::Mat & g, int64_t t_ns)
{
  auto tm = std::chrono::steady_clock::now();
  FlowResult res;
  cv::Mat usable;
  frame_stats(g, usable, res.metrics, res.why);
  cv::Mat bp = bandpass(g, p_.dog_lo, p_.dog_hi);
  cv::Mat bph, usableh;
  cv::resize(bp, bph, cv::Size(g.cols / 2, g.rows / 2), 0, 0, cv::INTER_AREA);
  cv::resize(usable, usableh, bph.size(), 0, 0, cv::INTER_NEAREST);
  bool fast_ok = lk_ && lk_->push_frame(bp, p_.fastcv_levels);
  auto & m = res.metrics;
  m["t_stats_ms"] = ms_since(tm);

  std::optional<Prev> prev = std::move(prev_);
  prev_ = Prev{t_ns, bp, bph, usable, usableh, res.why.empty()};
  res.stamp_ns = t_ns;
  if (!prev) {
    res.why.emplace_back("no_previous");
    return res;
  }
  const double dt = (t_ns - prev->t_ns) * 1e-9;
  res.stamp_ns = prev->t_ns + (t_ns - prev->t_ns) / 2;
  m["dt"] = dt;
  if (!prev->ok) {res.why.emplace_back("previous_frame_invalid");}
  if (dt <= 0 || dt > p_.max_dt_s) {
    res.why.emplace_back("frame_gap");
    prev_shift_.reset();
    return res;
  }
  const int w = g.cols, h = g.rows;

  tm = std::chrono::steady_clock::now();
  std::vector<cv::Point2f> p0;
  if (p_.features_half) {
    cv::goodFeaturesToTrack(
      prev->bph, p0, p_.max_corners, 0.01, p_.min_dist / 2.0, prev->usableh, 5);
    for (auto & q : p0) {q = q * 2.0f + cv::Point2f(0.5f, 0.5f);}  // half-res pixel centre
  } else {
    cv::goodFeaturesToTrack(prev->bp, p0, p_.max_corners, 0.01, p_.min_dist, prev->usable, 7);
  }
  std::set<std::pair<int, int>> cells;
  for (const auto & q : p0) {
    cells.emplace(static_cast<int>(q.x * p_.grid_x / w), static_cast<int>(q.y * p_.grid_y / h));
  }
  m["corners"] = static_cast<double>(p0.size());
  m["coverage"] = cells.size() / static_cast<double>(p_.grid_x * p_.grid_y);
  if (static_cast<int>(p0.size()) < p_.min_corners || m["coverage"] < p_.min_coverage) {
    res.why.emplace_back("corners");
  }
  if (p0.size() < 6) {
    prev_shift_.reset();
    return res;
  }

  const cv::TermCriteria crit(cv::TermCriteria::COUNT | cv::TermCriteria::EPS, 30, 0.01);
  const cv::Size win(p_.win, p_.win);
  std::vector<cv::Point2f> p1, pb;
  std::vector<uint8_t> st, st2;
  std::vector<float> err;
  int flags = 0;
  if (prev_shift_) {  // constant-velocity guess for large shifts
    p1.reserve(p0.size());
    for (const auto & q : p0) {p1.push_back(q + *prev_shift_);}
    flags = cv::OPTFLOW_USE_INITIAL_FLOW;
  }
  bool done = false;
  if (fast_ok && lk_->has_pair()) {
    done = lk_->forward(p0, p1, st, prev_shift_.has_value(), p_.fastcv_win) &&
      lk_->backward(p1, pb, st2, p_.fastcv_win);
  }
  if (!done) {  // OpenCV (p1 still holds the constant-velocity guess, if any)
    cv::calcOpticalFlowPyrLK(prev->bp, bp, p0, p1, st, err, win, p_.levels, crit, flags);
    pb = p0;
    cv::calcOpticalFlowPyrLK(bp, prev->bp, p1, pb, st2, err, win, p_.levels, crit,
      cv::OPTFLOW_USE_INITIAL_FLOW);
  }
  m["fastcv"] = done ? 1.0 : 0.0;
  std::vector<cv::Point2f> g0, g1;
  for (size_t i = 0; i < p0.size(); ++i) {
    const bool inside = p1[i].x >= 0 && p1[i].x < w && p1[i].y >= 0 && p1[i].y < h;
    if (st[i] && st2[i] && inside && cv::norm(p0[i] - pb[i]) < p_.fb_px) {
      g0.push_back(p0[i]);
      g1.push_back(p1[i]);
    }
  }
  m["tracked"] = static_cast<double>(g0.size());
  if (g0.size() < 6) {
    res.why.emplace_back("tracking");
    prev_shift_.reset();
    return res;
  }
  std::vector<uint8_t> inl;
  cv::Mat T = cv::estimateAffinePartial2D(g0, g1, inl, cv::RANSAC, p_.ransac_px);
  if (T.empty()) {
    res.why.emplace_back("fit");
    prev_shift_.reset();
    return res;
  }
  const double a = T.at<double>(0, 0), b = T.at<double>(1, 0);
  const double tx = T.at<double>(0, 2), ty = T.at<double>(1, 2);
  int n_in = 0;
  double r2 = 0.0;
  for (size_t i = 0; i < g0.size(); ++i) {
    if (!inl[i]) {continue;}
    ++n_in;
    const double px = a * g0[i].x - b * g0[i].y + tx - g1[i].x;
    const double py = b * g0[i].x + a * g0[i].y + ty - g1[i].y;
    r2 += px * px + py * py;
  }
  const double resid = std::sqrt(r2 / std::max(n_in, 1));
  // rotation uncertainty: point noise over the spread of inliers around their centroid
  cv::Point2d ctr(0, 0);
  for (size_t i = 0; i < g0.size(); ++i) {if (inl[i]) {ctr += cv::Point2d(g0[i]);}}
  ctr *= 1.0 / std::max(n_in, 1);
  double spread2 = 0.0;
  for (size_t i = 0; i < g0.size(); ++i) {
    if (inl[i]) {
      const cv::Point2d d = cv::Point2d(g0[i]) - ctr;
      spread2 += d.x * d.x + d.y * d.y;
    }
  }
  m["inliers"] = n_in;
  m["inlier_ratio"] = n_in / static_cast<double>(g0.size());
  m["resid_px"] = resid;
  m["scale_change"] = std::hypot(a, b);
  if (n_in < p_.min_inliers || m["inlier_ratio"] < p_.min_inlier_ratio) {
    res.why.emplace_back("flow_inliers");
  }
  // A floor seen by a fixed camera keeps its scale; a fit that stretches the
  // image is a bad fit (or a tilted / non-planar view), not a motion.
  if (std::abs(m["scale_change"] - 1.0) > p_.max_scale_dev) {res.why.emplace_back("scale");}
  const double rot = std::atan2(b, a);
  // floor motion at the principal point (the floor point under the camera)
  const double pcx = p_.cx * p_.scale, pcy = p_.cy * p_.scale;
  const double du = a * pcx - b * pcy + tx - pcx;
  const double dv = b * pcx + a * pcy + ty - pcy;
  m["shift_px"] = std::hypot(du, dv);
  m["t_lk_ms"] = ms_since(tm);

  // dense cross-check (translation only), on a 2x smaller image
  tm = std::chrono::steady_clock::now();
  cv::Mat a0, a1;
  prev->bph.convertTo(a0, CV_32F);
  bph.convertTo(a1, CV_32F);
  if (hann_.size() != a0.size()) {cv::createHanningWindow(hann_, a0.size(), CV_32F);}
  double resp = 0.0;
  const cv::Point2d sh = cv::phaseCorrelate(a0, a1, hann_, &resp) * 2.0;
  const double ccx = w / 2.0, ccy = h / 2.0;  // phase correlation sees the window centre
  const double dcx = a * ccx - b * ccy + tx - ccx, dcy = b * ccx + a * ccy + ty - ccy;
  m["pc_resp"] = resp;
  m["pc_disagree_px"] = std::hypot(sh.x - dcx, sh.y - dcy);
  m["t_pc_ms"] = ms_since(tm);
  if (resp >= p_.min_pc_resp && std::abs(rot) < 0.05 &&
    m["pc_disagree_px"] > p_.max_pc_disagree_px)
  {
    res.why.emplace_back("pc_disagree");
  }
  prev_shift_ = cv::Point2f(static_cast<float>(tx), static_cast<float>(ty));

  const double k = p_.height_m / (p_.fx * p_.scale);  // metres per pixel on the floor
  const cv::Vec2d v_img(-du * k / dt, -dv * k / dt);   // camera moves against the floor
  const cv::Vec2d v_cam = A_ * v_img;
  // image coords (u right, v down) are left-handed seen from above: for an
  // unmirrored mount (det < 0) a CCW turn is a positive image rotation
  const double det = cv::determinant(cv::Matx22d(A_));
  const double wz = rot / dt * (det < 0 ? 1.0 : -1.0);
  res.vx = v_cam[0] + wz * p_.cam_y_m;  // remove w x r
  res.vy = v_cam[1] - wz * p_.cam_x_m;
  res.wz = wz;
  const double sig_rot = std::max(resid, 0.1) / std::sqrt(std::max(spread2, 1.0));
  res.var_wz = std::pow(sig_rot / dt, 2) + p_.var_floor_wz;

  // covariance: pixel noise of the fit + height (scale) error + floor
  const double sig_px = std::max(resid, 0.1) / std::sqrt(std::max(n_in, 1));
  const double var_pix = std::pow(sig_px * k / dt, 2);
  const double var_h = std::pow(p_.height_std_m / p_.height_m, 2);
  res.cov_xy = {var_pix + var_h * res.vx * res.vx + p_.var_floor, var_h * res.vx * res.vy,
    var_h * res.vx * res.vy, var_pix + var_h * res.vy * res.vy + p_.var_floor};
  res.valid = res.why.empty();
  return res;
}

}  // namespace tracking_odom
