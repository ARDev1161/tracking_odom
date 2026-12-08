#pragma once

#include <memory>

#include "rclcpp/rclcpp.hpp"

namespace tracking_odom
{
// FlowOdomNode (see flow_node.cpp); input_mode dmabuf needs intra-process comms
std::shared_ptr<rclcpp::Node> make_flow_node(const rclcpp::NodeOptions & options);
}  // namespace tracking_odom
