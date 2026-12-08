// One process: qrb_ros_camera::CameraNode + FlowOdomNode, intra-process.
//
// The camera node is loaded from qrb_ros_camera's component library, so its
// NV12 dmabuf reaches the flow node without a colour conversion or a DDS copy.
// /<ns>/image stays available to other processes (rosboard); qrb_ros_camera
// converts to bgr8 only while such subscribers exist.
//
// usage: tracking_odom --camera-params cam.yaml --flow-params flow.yaml
//                      [--namespace /rb3/tracking] [--camera-lib path] [ros args]
// Parameter files use node names "tracking_camera" and "floor_flow".
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "class_loader/class_loader.hpp"
#include "rclcpp/rclcpp.hpp"
#include "rclcpp_components/node_factory.hpp"
#include "tracking_odom/flow_node.hpp"

namespace
{
rclcpp::NodeOptions node_options(
  const std::string & name, const std::string & ns, const std::string & params)
{
  std::vector<std::string> args{"--ros-args", "-r", "__node:=" + name, "-r", "__ns:=" + ns};
  if (!params.empty()) {
    args.push_back("--params-file");
    args.push_back(params);
  }
  rclcpp::NodeOptions o;
  o.use_intra_process_comms(true);
  o.use_global_arguments(false);
  o.arguments(args);
  return o;
}
}  // namespace

int main(int argc, char ** argv)
{
  std::string cam_params, flow_params, ns = "/rb3/tracking";
  std::string cam_lib = "/opt/qcom/qirp-sdk/usr/lib/libcamera_component.so";
  std::vector<char *> rest{argv[0]};
  for (int i = 1; i < argc; ++i) {
    const bool has = i + 1 < argc;
    if (has && !std::strcmp(argv[i], "--camera-params")) {cam_params = argv[++i];} else if (
      has && !std::strcmp(argv[i], "--flow-params")) {flow_params = argv[++i];} else if (
      has && !std::strcmp(argv[i], "--namespace")) {ns = argv[++i];} else if (
      has && !std::strcmp(argv[i], "--camera-lib")) {cam_lib = argv[++i];} else {
      rest.push_back(argv[i]);
    }
  }
  rclcpp::init(static_cast<int>(rest.size()), rest.data());
  auto log = rclcpp::get_logger("tracking_odom");

  class_loader::ClassLoader cam_loader(cam_lib);
  auto cam_factory = cam_loader.createInstance<rclcpp_components::NodeFactory>(
    "rclcpp_components::NodeFactoryTemplate<qrb_ros_camera::CameraNode>");
  // camera first: it starts the qmmf session in its constructor
  auto cam = cam_factory->create_node_instance(node_options("tracking_camera", ns, cam_params));

  auto flow = tracking_odom::make_flow_node(node_options("floor_flow", ns, flow_params));

  // camera callbacks and flow callbacks must not block each other
  rclcpp::executors::MultiThreadedExecutor exec(rclcpp::ExecutorOptions(), 2);
  exec.add_node(cam.get_node_base_interface());
  exec.add_node(flow);
  RCLCPP_INFO(log, "camera + floor flow running in %s", ns.c_str());
  exec.spin();
  exec.remove_node(flow);
  exec.remove_node(cam.get_node_base_interface());
  flow.reset();
  cam = rclcpp_components::NodeInstanceWrapper();
  rclcpp::shutdown();
  return 0;
}
