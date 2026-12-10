// ROS 2 component: downward camera -> floor velocity for odom_ros2.
//
// ~/twist  geometry_msgs/TwistWithCovarianceStamped, only valid pairs:
//          stamp = midpoint of the pair, frame_id = parameter, linear.x/y in
//          m/s with covariance [0,1,6,7], angular.z = NaN. odom_ros2 source:
//          adapter twist, model floor_flow_xy.
// ~/status std_msgs/String, JSON per processed frame (valid, why, metrics).
//
// Input (input_mode):
//   dmabuf  qrb_ros_camera's QrbRosImageTypeAdapter, intra-process (load into
//           the same process as qrb_ros_camera::CameraNode): NV12 dmabuf, the
//           Y plane is read directly, no colour conversion, no DDS copy.
//   ros     sensor_msgs/Image (mono8 / bgr8 / rgb8): rosbags, other cameras.
//
// The callback only copies the (downscaled) Y plane and hands it to a worker
// thread: qrb_ros_camera returns the buffer to the camera right after
// publish(), so it must be read immediately.
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <utility>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "tracking_odom/flow_estimator.hpp"
#include "tracking_odom/flow_node.hpp"
#include "geometry_msgs/msg/twist_with_covariance_stamped.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/image.hpp"
#include "std_msgs/msg/string.hpp"

#ifdef TRACKING_ODOM_WITH_DMABUF
#include "qrb_ros_camera/qrb_ros_image_type.hpp"
#endif

namespace tracking_odom
{

class FlowOdomNode : public rclcpp::Node
{
public:
  explicit FlowOdomNode(const rclcpp::NodeOptions & options)
  : Node("floor_flow", options)
  {
    FlowParams d;
    FlowParams p;
    frame_id_ = declare_parameter("frame_id", std::string("base_link"));
    const bool comp = declare_parameter("compensate_lever_arm", true);
    p.fx = declare_parameter("fx", d.fx);
    p.cx = declare_parameter("cx", d.cx);
    p.cy = declare_parameter("cy", d.cy);
    p.height_m = declare_parameter("height_m", d.height_m);
    p.height_std_m = declare_parameter("height_std_m", d.height_std_m);
    p.scale = declare_parameter("scale", d.scale);
    auto m = declare_parameter("img_to_base",
        std::vector<double>(d.img_to_base.begin(), d.img_to_base.end()));
    if (m.size() != 4) {throw std::invalid_argument("img_to_base needs 4 values");}
    std::copy(m.begin(), m.end(), p.img_to_base.begin());
    p.cam_x_m = comp ? declare_parameter("cam_x_m", d.cam_x_m) : 0.0;
    p.cam_y_m = comp ? declare_parameter("cam_y_m", d.cam_y_m) : 0.0;
    p.max_dt_s = declare_parameter("max_dt_s", d.max_dt_s);
    p.min_usable = declare_parameter("min_usable", d.min_usable);
    p.min_range = declare_parameter("min_range", d.min_range);
    p.min_tex_snr = declare_parameter("min_tex_snr", d.min_tex_snr);
    p.min_corners = declare_parameter("min_corners", d.min_corners);
    p.min_coverage = declare_parameter("min_coverage", d.min_coverage);
    p.min_inliers = declare_parameter("min_inliers", d.min_inliers);
    p.min_inlier_ratio = declare_parameter("min_inlier_ratio", d.min_inlier_ratio);
    p.var_floor = declare_parameter("var_floor", d.var_floor);
    p.var_floor_wz = declare_parameter("var_floor_wz", d.var_floor_wz);
    p.max_scale_dev = declare_parameter("max_scale_dev", d.max_scale_dev);
    p.use_fastcv = declare_parameter("use_fastcv", d.use_fastcv);
    p.fastcv_mode = declare_parameter("fastcv_mode", d.fastcv_mode);
    p.fastcv_win = declare_parameter("fastcv_win", d.fastcv_win);
    p.fastcv_levels = declare_parameter("fastcv_levels", d.fastcv_levels);
    p.stats_every = declare_parameter("stats_every", d.stats_every);
    p.features_half = declare_parameter("features_half", d.features_half);
    // angular.z of the output is the yaw rate from the image rotation (needs a
    // consumer model that reads it, e.g. camera_twist_se2); NaN otherwise.
    publish_yaw_rate_ = declare_parameter("publish_yaw_rate", false);
    const auto mask = declare_parameter("ignore_mask", std::string(""));
    if (!mask.empty()) {
      p.ignore_mask = cv::imread(mask, cv::IMREAD_GRAYSCALE);
      if (p.ignore_mask.empty()) {throw std::runtime_error("cannot read ignore_mask " + mask);}
    }
    // Stamps from qrb_ros_camera with publish_latency_type 0 are the sensor
    // time plus a BOOTTIME->ROS offset taken once at start. On a board without an
    // RTC an NTP step later shifts them; re-apply the current offset.
    fix_clock_step_ = declare_parameter("fix_clock_step", true);
    offset0_ = ros_minus_boot();
    est_ = std::make_unique<FlowEstimator>(p);

    twist_pub_ = create_publisher<geometry_msgs::msg::TwistWithCovarianceStamped>("~/twist", 10);
    status_pub_ = create_publisher<std_msgs::msg::String>("~/status", 10);
    const auto mode = declare_parameter("input_mode", std::string("dmabuf"));
    const auto topic = declare_parameter("image_topic", std::string("image"));
    auto qos = rclcpp::QoS(rclcpp::KeepLast(2)).reliable();
    if (mode == "dmabuf") {
#ifdef TRACKING_ODOM_WITH_DMABUF
      if (!options.use_intra_process_comms()) {
        throw std::runtime_error("input_mode dmabuf needs use_intra_process_comms");
      }
      dmabuf_sub_ = create_subscription<qrb_ros_type::QrbRosImageTypeAdapter>(topic, qos,
          [this](std::unique_ptr<const qrb_ros_type::QrbRosImageTypeAdapter> h) {on_dmabuf(*h);});
#else
      throw std::runtime_error("built without qrb_ros_camera dmabuf support");
#endif
    } else if (mode == "ros") {
      image_sub_ = create_subscription<sensor_msgs::msg::Image>(topic, qos,
          [this](sensor_msgs::msg::Image::ConstSharedPtr msg) {on_image(*msg);});
    } else {
      throw std::invalid_argument("input_mode must be dmabuf or ros");
    }
    worker_ = std::thread([this] {work();});
    RCLCPP_INFO(get_logger(), "input %s on %s -> %s in %s, lever arm (%.3f, %.3f)",
      mode.c_str(), topic.c_str(), twist_pub_->get_topic_name(), frame_id_.c_str(),
      p.cam_x_m, p.cam_y_m);
  }

  ~FlowOdomNode() override
  {
    {
      std::lock_guard<std::mutex> l(mu_);
      stop_ = true;
    }
    cv_.notify_all();
    if (worker_.joinable()) {worker_.join();}
  }

private:
  struct Frame
  {
    cv::Mat gray;
    int64_t t_ns;
  };

  static int64_t ros_minus_boot()
  {
    timespec rt{}, bt{};
    clock_gettime(CLOCK_REALTIME, &rt);
    clock_gettime(CLOCK_BOOTTIME, &bt);
    return (rt.tv_sec - bt.tv_sec) * 1000000000LL + (rt.tv_nsec - bt.tv_nsec);
  }

  int64_t stamp_ns(const builtin_interfaces::msg::Time & s) const
  {
    int64_t t = s.sec * 1000000000LL + s.nanosec;
    if (fix_clock_step_) {t += ros_minus_boot() - offset0_;}
    return t;
  }

  void push(cv::Mat && g, int64_t t)
  {
    {
      std::lock_guard<std::mutex> l(mu_);
      if (pending_) {++dropped_;}
      pending_ = Frame{std::move(g), t};
    }
    cv_.notify_one();
  }

  void scaled_copy(const cv::Mat & y)
  {
    // caller passes a view; resize writes a new buffer
    cv::Mat out;
    const double s = est_->params().scale;
    if (s == 1.0) {
      out = y.clone();
    } else {
      cv::resize(y, out, cv::Size(), s, s, cv::INTER_AREA);
    }
    last_copy_ = std::move(out);
  }

#ifdef TRACKING_ODOM_WITH_DMABUF
  void on_dmabuf(const qrb_ros_type::QrbRosImageTypeAdapter & h)
  {
    const auto & info = h.get_ros_message();
    auto buf = h.get_dma_buf();
    if (!buf || !buf->map()) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "cannot map dmabuf");
      return;
    }
    buf->sync_start();
    const cv::Mat y(info.height, info.width, CV_8UC1, buf->addr(), h.get_align_width());
    scaled_copy(y);  // NV12: the first plane is the luma
    buf->sync_end();
    buf->unmap();
    push(std::move(last_copy_), stamp_ns(h.header.stamp));
  }
#endif

  void on_image(const sensor_msgs::msg::Image & msg)
  {
    cv::Mat y;
    if (msg.encoding == "mono8" || msg.encoding == "8UC1") {
      y = cv::Mat(msg.height, msg.width, CV_8UC1, const_cast<uint8_t *>(msg.data.data()), msg.step);
    } else if (msg.encoding == "bgr8" || msg.encoding == "rgb8") {
      const cv::Mat c(msg.height, msg.width, CV_8UC3, const_cast<uint8_t *>(msg.data.data()),
        msg.step);
      cv::extractChannel(c, y, 1);
    } else {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "unsupported encoding %s",
        msg.encoding.c_str());
      return;
    }
    scaled_copy(y);
    push(std::move(last_copy_), stamp_ns(msg.header.stamp));
  }

  void work()
  {
    int n = 0, n_valid = 0;
    auto last_log = std::chrono::steady_clock::now();
    while (true) {
      Frame f;
      int dropped;
      {
        std::unique_lock<std::mutex> l(mu_);
        cv_.wait(l, [this] {return stop_ || pending_.has_value();});
        if (stop_) {return;}
        f = std::move(*pending_);
        pending_.reset();
        dropped = dropped_;
      }
      const auto t0 = std::chrono::steady_clock::now();
      FlowResult r = est_->process(f.gray, f.t_ns);
      const double proc_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      ++n;
      if (r.valid) {
        ++n_valid;
        geometry_msgs::msg::TwistWithCovarianceStamped out;
        out.header.stamp.sec = static_cast<int32_t>(r.stamp_ns / 1000000000LL);
        out.header.stamp.nanosec = static_cast<uint32_t>(r.stamp_ns % 1000000000LL);
        out.header.frame_id = frame_id_;
        out.twist.twist.linear.x = r.vx;
        out.twist.twist.linear.y = r.vy;
        out.twist.twist.angular.z = publish_yaw_rate_ ? r.wz : std::nan("");
        out.twist.covariance[0] = r.cov_xy[0];
        out.twist.covariance[1] = r.cov_xy[1];
        out.twist.covariance[6] = r.cov_xy[2];
        out.twist.covariance[7] = r.cov_xy[3];
        if (publish_yaw_rate_) {out.twist.covariance[35] = r.var_wz;}
        twist_pub_->publish(out);
      }
      std::ostringstream js;
      js << "{\"stamp_ns\":" << r.stamp_ns << ",\"valid\":" << (r.valid ? "true" : "false")
         << ",\"why\":[";
      for (size_t i = 0; i < r.why.size(); ++i) {js << (i ? "," : "") << '"' << r.why[i] << '"';}
      js << "],\"var_wz\":" << r.var_wz << ",\"vx\":" << r.vx << ",\"vy\":" << r.vy << ",\"wz_image\":" << r.wz
         << ",\"proc_ms\":" << proc_ms << ",\"dropped\":" << dropped;
      for (const auto & kv : r.metrics) {
        js << ",\"" << kv.first << "\":" << (std::isfinite(kv.second) ? kv.second : -1.0);
      }
      js << "}";
      std_msgs::msg::String s;
      s.data = js.str();
      status_pub_->publish(s);
      const auto now = std::chrono::steady_clock::now();
      if (now - last_log > std::chrono::seconds(5)) {
        std::string why;
        for (const auto & w : r.why) {why += (why.empty() ? "" : "+") + w;}
        RCLCPP_INFO(get_logger(), "frames %d, valid %d (%.0f%%), dropped %d, last: %s, %.1f ms",
          n, n_valid, 100.0 * n_valid / std::max(n, 1), dropped, r.valid ? "ok" : why.c_str(),
          proc_ms);
        n = n_valid = 0;
        last_log = now;
      }
    }
  }

  std::string frame_id_;
  bool fix_clock_step_ = true;
  int64_t offset0_ = 0;
  std::unique_ptr<FlowEstimator> est_;
  cv::Mat last_copy_;
  bool publish_yaw_rate_ = false;
  rclcpp::Publisher<geometry_msgs::msg::TwistWithCovarianceStamped>::SharedPtr twist_pub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr status_pub_;
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr image_sub_;
#ifdef TRACKING_ODOM_WITH_DMABUF
  rclcpp::Subscription<qrb_ros_type::QrbRosImageTypeAdapter>::SharedPtr dmabuf_sub_;
#endif
  std::mutex mu_;
  std::condition_variable cv_;
  std::optional<Frame> pending_;
  int dropped_ = 0;
  bool stop_ = false;
  std::thread worker_;
};

std::shared_ptr<rclcpp::Node> make_flow_node(const rclcpp::NodeOptions & options)
{
  return std::make_shared<FlowOdomNode>(options);
}

}  // namespace tracking_odom

#ifdef TRACKING_ODOM_HAVE_COMPONENTS
#include "rclcpp_components/register_node_macro.hpp"
RCLCPP_COMPONENTS_REGISTER_NODE(tracking_odom::FlowOdomNode)
#endif
