#include "tracking_odom/fastcv_lk.hpp"

#ifdef TRACKING_ODOM_WITH_FASTCV
#include <fastcv.h>

#include <cstring>

namespace tracking_odom
{

namespace
{
constexpr int kMaxLevels = 6;

struct Frame
{
  uint8_t * img = nullptr;  // fcvMemAlloc, 128-bit aligned
  uint32_t stride = 0;
  fcvPyramidLevel_v2 pyr[kMaxLevels];
  uint8_t * lvl[kMaxLevels] = {nullptr};  // pyramid buffers, fcvMemAlloc
  int levels = 0;
  cv::Size size;
  bool valid = false;
};

void release(Frame & f)
{
  for (auto & p : f.lvl) {
    if (p) {
      fcvMemFree(p);
      p = nullptr;
    }
  }
  if (f.img) {
    fcvMemFree(f.img);
    f.img = nullptr;
  }
  f.valid = false;
}
}  // namespace

struct FastcvLk::Impl
{
  Frame a, b;  // a = previous, b = newest
  std::vector<float> xy, est, out;
  std::vector<int32_t> status;

  bool prepare(Frame & f, const cv::Mat & g, int levels)
  {
    const uint32_t stride = (static_cast<uint32_t>(g.cols) + 7u) & ~7u;
    if (f.img == nullptr || f.size != g.size() || f.levels != levels) {
      release(f);
      f.img = static_cast<uint8_t *>(fcvMemAlloc(stride * g.rows, 16));
      if (!f.img) {return false;}
      f.stride = stride;
      f.size = g.size();
      f.levels = levels;
      // own level buffers (mixing fcvPyramidDelete with the DSP-offload allocator crashed)
      uint32_t w = static_cast<uint32_t>(g.cols), h = static_cast<uint32_t>(g.rows);
      for (int i = 0; i < levels; ++i) {
        if (i > 0) {  // FastCV halves rounding up (45 rows -> 23): sizes must match its output
          w = (w + 1u) >> 1;
          h = (h + 1u) >> 1;
        }
        const uint32_t st = (w + 7u) & ~7u;
        // + 16 rows of slack: an overflow here corrupted the heap
        f.lvl[i] = static_cast<uint8_t *>(fcvMemAlloc(st * (h + 16u), 16));
        if (!f.lvl[i]) {
          release(f);
          return false;
        }
        f.pyr[i].ptr = f.lvl[i];
        f.pyr[i].width = w;
        f.pyr[i].height = h;
        f.pyr[i].stride = st;
      }
    }
    for (int y = 0; y < g.rows; ++y) {std::memcpy(f.img + y * f.stride, g.ptr(y), g.cols);}
    f.valid = fcvPyramidCreateu8_v3(
      f.img, g.cols, g.rows, f.stride, levels, FASTCV_PYRAMID_SCALE_HALF, f.pyr) ==
      FASTCV_SUCCESS;
    return f.valid;
  }

  bool track(
    const Frame & from, const Frame & to, const std::vector<cv::Point2f> & p0,
    std::vector<cv::Point2f> & p1, std::vector<uint8_t> & ok, bool use_estimate, int win)
  {
    const int n = static_cast<int>(p0.size());
    if (!from.valid || !to.valid || n == 0) {return false;}
    xy.resize(2 * n);
    est.resize(2 * n);
    out.resize(2 * n);
    status.assign(n, 0);
    for (int i = 0; i < n; ++i) {
      xy[2 * i] = p0[i].x;
      xy[2 * i + 1] = p0[i].y;
      const cv::Point2f e = use_estimate ? p1[i] : p0[i];
      est[2 * i] = e.x;
      est[2 * i + 1] = e.y;
    }
    const int w = (win | 1);  // odd
    const fcvStatus s = fcvTrackLKOpticalFlowu8_v3(
      from.img, to.img, from.size.width, from.size.height, from.stride, from.pyr, to.pyr,
      xy.data(), est.data(), out.data(), status.data(), n, w, w, from.levels,
      FASTCV_TERM_CRITERIA_BOTH, 30, 0.03f * 0.03f, 1);
    if (s != FASTCV_SUCCESS) {return false;}
    p1.resize(n);
    ok.assign(n, 0);
    for (int i = 0; i < n; ++i) {
      p1[i] = cv::Point2f(out[2 * i], out[2 * i + 1]);
      ok[i] = status[i] > 0 ? 1 : 0;
    }
    return true;
  }
};

bool FastcvLk::available() {return true;}

FastcvLk::FastcvLk(int mode)
: impl_(new Impl)
{
  static const fcvOperationMode modes[] = {
    FASTCV_OP_CPU_PERFORMANCE, FASTCV_OP_PERFORMANCE, FASTCV_OP_CPU_OFFLOAD};
  fcvSetOperationMode(modes[mode < 0 || mode > 2 ? 0 : mode]);
  fcvMemInit();
}

FastcvLk::~FastcvLk()
{
  release(impl_->a);
  release(impl_->b);
  fcvMemDeInit();
}

bool FastcvLk::push_frame(const cv::Mat & gray, int levels)
{
  if (levels > kMaxLevels) {levels = kMaxLevels;}
  std::swap(impl_->a, impl_->b);  // newest becomes the previous one
  return impl_->prepare(impl_->b, gray, levels);
}

bool FastcvLk::has_pair() const {return impl_->a.valid && impl_->b.valid;}

bool FastcvLk::forward(
  const std::vector<cv::Point2f> & p0, std::vector<cv::Point2f> & p1,
  std::vector<uint8_t> & ok, bool use_estimate, int win)
{
  return impl_->track(impl_->a, impl_->b, p0, p1, ok, use_estimate, win);
}

bool FastcvLk::backward(
  const std::vector<cv::Point2f> & p1, std::vector<cv::Point2f> & pb,
  std::vector<uint8_t> & ok, int win)
{
  pb = p1;
  return impl_->track(impl_->b, impl_->a, p1, pb, ok, true, win);
}

}  // namespace tracking_odom

#else  // no FastCV: stubs, FlowEstimator always uses OpenCV

namespace tracking_odom
{
struct FastcvLk::Impl {};
bool FastcvLk::available() {return false;}
FastcvLk::FastcvLk(int) {}
FastcvLk::~FastcvLk() {}
bool FastcvLk::push_frame(const cv::Mat &, int) {return false;}
bool FastcvLk::has_pair() const {return false;}
bool FastcvLk::forward(
  const std::vector<cv::Point2f> &, std::vector<cv::Point2f> &, std::vector<uint8_t> &, bool,
  int) {return false;}
bool FastcvLk::backward(
  const std::vector<cv::Point2f> &, std::vector<cv::Point2f> &, std::vector<uint8_t> &, int)
{return false;}
}  // namespace tracking_odom
#endif
