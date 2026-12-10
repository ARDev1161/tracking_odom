// Synthetic check of signs, scale and lever arm of FlowEstimator: renders a
// random floor as seen by the downward camera (default img_to_base: image up =
// robot forward, image right = robot right), drives with a known (vx, vy, wz)
// and compares the median estimate. Exit code 0 = pass.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <sys/resource.h>
#include <vector>

#include <opencv2/imgproc.hpp>

#include "tracking_odom/flow_estimator.hpp"

using tracking_odom::FlowEstimator;
using tracking_odom::FlowParams;

namespace
{
constexpr int W = 1280, H = 720, N = 4000;
constexpr double FX = 563.333, CX = 640.0, CY = 400.0, HM = 0.12, FPS = 30.0;
const double K = HM / FX;
cv::Mat tex, xb, yb;
std::mt19937 rng(1);

void make_floor()
{
  cv::Mat n(N, N, CV_32F);
  cv::randn(n, 0, 1);
  cv::Mat f1, f2;
  cv::GaussianBlur(n, f1, cv::Size(), 1.5);
  cv::GaussianBlur(n, f2, cv::Size(), 12);
  tex = f1 * 3 + f2 * 20;
  cv::Scalar m, sd;
  cv::meanStdDev(tex, m, sd);
  tex = (tex - m[0]) / sd[0] * 35 + 128;
  xb.create(H, W, CV_32F);
  yb.create(H, W, CV_32F);
  for (int v = 0; v < H; ++v) {
    for (int u = 0; u < W; ++u) {
      xb.at<float>(v, u) = static_cast<float>(-(v - CY) * K);
      yb.at<float>(v, u) = static_cast<float>(-(u - CX) * K);
    }
  }
}

cv::Mat render(double X, double Y, double th, double camx, double camy)
{
  const double c = std::cos(th), s = std::sin(th);
  const double cxw = X + c * camx - s * camy, cyw = Y + s * camx + c * camy;
  cv::Mat mx = ((cxw + c * xb - s * yb) / K) + N / 2.0;
  cv::Mat my = ((cyw + s * xb + c * yb) / K) + N / 2.0;
  cv::Mat img, noise(H, W, CV_32F), out, small;
  cv::remap(tex, img, mx, my, cv::INTER_LINEAR);
  cv::randn(noise, 0, 2.0);
  img += noise;
  img.convertTo(out, CV_8U);
  cv::resize(out, small, cv::Size(), 0.5, 0.5, cv::INTER_AREA);
  return small;
}

int g_fastcv = -1;  // -1 OpenCV, else FastCV mode
bool g_half = true;

double cpu_seconds()
{
  rusage r;
  getrusage(RUSAGE_SELF, &r);
  return r.ru_utime.tv_sec + r.ru_utime.tv_usec * 1e-6 + r.ru_stime.tv_sec + r.ru_stime.tv_usec * 1e-6;
}

bool run(double vx, double vy, double wz, double camx, double camy)
{
  FlowParams p;
  p.fx = FX;
  p.cx = CX;
  p.cy = CY;
  p.height_m = HM;
  p.cam_x_m = camx;
  p.cam_y_m = camy;
  p.use_fastcv = g_fastcv >= 0;
  p.fastcv_mode = g_fastcv < 0 ? 0 : g_fastcv;
  p.features_half = g_half;
  FlowEstimator est(p);
  double X = 0, Y = 0, th = 0;
  std::vector<double> ex, ey, ew;
  std::map<std::string, double> tm;
  double ms = 0, cpu_ms = 0;
  for (int i = 0; i < 20; ++i) {
    const cv::Mat img = render(X, Y, th, camx, camy);
    const double c0 = cpu_seconds();
    auto t0 = cv::getTickCount();
    auto r = est.process(img, static_cast<int64_t>(i / FPS * 1e9));
    ms += (cv::getTickCount() - t0) * 1000.0 / cv::getTickFrequency();
    cpu_ms += (cpu_seconds() - c0) * 1000.0;
    if (r.valid) {
      ex.push_back(r.vx);
      ey.push_back(r.vy);
      ew.push_back(r.wz);
      for (const char * k : {"t_stats_ms", "t_lk_ms", "t_pc_ms"}) {tm[k] += r.metrics.count(k) ? r.metrics.at(k) : 0.0;}
    } else if (i > 0) {
      std::printf("   invalid frame %d:", i);
      for (auto & w : r.why) {std::printf(" %s", w.c_str());}
      std::printf("\n");
    }
    const double dt = 1 / FPS, c = std::cos(th), s = std::sin(th);
    X += (c * vx - s * vy) * dt;
    Y += (s * vx + c * vy) * dt;
    th += wz * dt;
  }
  auto med = [](std::vector<double> v) -> double {
      if (v.empty()) {return std::nan("");}
      std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
      return v[v.size() / 2];
    };
  const double mx = med(ex), my = med(ey), mw = med(ew);
  const bool ok = ex.size() > 10 && std::abs(mx - vx) < 0.02 && std::abs(my - vy) < 0.02 &&
    std::abs(mw - wz) < 0.03;
  std::printf("%s true v=(%.2f, %.2f) wz=%.2f cam=(%.2f, %.2f) -> est (%.3f, %.3f) wz=%.3f "
    "valid=%zu, process %.1f ms wall, %.1f ms cpu per frame\n", ok ? "OK  " : "FAIL", vx, vy, wz, camx, camy,
    mx, my, mw, ex.size(), ms / 20, cpu_ms / 20);
  if (std::getenv("STAGES") && !ex.empty()) {
    std::printf("     stages (wall ms): stats+dog %.1f, corners+LK+fit %.1f, phase-corr %.1f\n", tm["t_stats_ms"] / ex.size(), tm["t_lk_ms"] / ex.size(), tm["t_pc_ms"] / ex.size());
  }
  return ok;
}
}  // namespace

int main(int argc, char ** argv)
{
  for (int i = 1; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--fastcv") && i + 1 < argc) {g_fastcv = std::atoi(argv[++i]);}
    if (!std::strcmp(argv[i], "--full-res-corners")) {g_half = false;}
  }
  std::printf("backend: %s, corners on %s image\n", g_fastcv < 0 ? "OpenCV" : "FastCV", g_half ? "half-res" : "full-res");
  make_floor();
  bool ok = true;
  ok &= run(0.3, 0.0, 0.0, 0, 0);
  ok &= run(0.0, 0.2, 0.0, 0, 0);
  ok &= run(-0.2, 0.0, 0.0, 0, 0);
  ok &= run(0.0, 0.0, 0.5, 0, 0);
  ok &= run(0.2, 0.0, 0.5, 0.25, 0.05);
  ok &= run(0.2, 0.0, 0.5, -0.3, 0.0);
  ok &= run(0.5, 0.0, 0.0, 0, 0);
  ok &= run(0.0, 0.0, 1.0, -0.3, 0.0);   // spin on the spot, camera 0.3 m off the origin
  ok &= run(0.0, 0.0, -1.0, -0.3, 0.0);
  ok &= run(0.2, 0.0, -0.8, -0.3, 0.0);
  std::printf("%s\n", ok ? "PASS" : "FAILED");
  return ok ? 0 : 1;
}
