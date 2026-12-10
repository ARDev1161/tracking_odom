cmake_minimum_required(VERSION 3.8)
project(tracking_odom)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()
add_compile_options(-Wall -Wextra -O2)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
# rclcpp_components: full package in Yocto; the target image has only the runtime
# library, so on target point RCLCPP_COMPONENTS_INCLUDE_DIR at its headers
# (header-only NodeFactory is all tracking_odom needs to load CameraNode).
find_package(rclcpp_components QUIET)
find_package(class_loader REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc video calib3d imgcodecs)

# qrb_ros_camera dmabuf input (QrbRosImageTypeAdapter). The target image ships the
# qrb_ros_camera headers and libraries but not the dmabuf_transport headers:
# point DMABUF_TRANSPORT_INCLUDE_DIR at a copy (Yocto sysroot) when building there.
# Yocto passes -DREQUIRE_DMABUF=ON: without the dmabuf input tracking_odom
# cannot read the in-process camera frames.
option(REQUIRE_DMABUF "fail if the qrb_ros_camera dmabuf input is unavailable" OFF)
set(QRB_CAMERA_PREFIX "/opt/qcom/qirp-sdk/usr" CACHE PATH "qrb_ros_camera install prefix")
find_path(QRB_CAMERA_INCLUDE_DIR qrb_ros_camera/qrb_ros_image_type.hpp
  HINTS ${QRB_CAMERA_PREFIX}/include)
find_path(DMABUF_TRANSPORT_INCLUDE_DIR dmabuf_transport/dmabuf.hpp)
find_library(DMABUF_TRANSPORT_LIB dmabuf_transport)
find_library(QRB_IMAGE_TYPE_LIB image_type_adapter HINTS ${QRB_CAMERA_PREFIX}/lib)
if(QRB_CAMERA_INCLUDE_DIR AND DMABUF_TRANSPORT_INCLUDE_DIR AND DMABUF_TRANSPORT_LIB AND QRB_IMAGE_TYPE_LIB)
  set(WITH_DMABUF ON)
  message(STATUS "qrb_ros_camera dmabuf input: ON")
else()
  set(WITH_DMABUF OFF)
  if(REQUIRE_DMABUF)
    message(FATAL_ERROR "qrb_ros_camera dmabuf input required but headers/libs not found")
  endif()
  message(WARNING "qrb_ros_camera dmabuf input: OFF (headers/libs not found)")
endif()

# Qualcomm FastCV (NEON / Hexagon DSP): Lucas-Kanade in 1-2 ms of CPU instead of ~30 ms.
# Optional: without fastcv.h + libfastcvopt FlowEstimator always uses OpenCV.
find_path(FASTCV_INCLUDE_DIR fastcv.h PATH_SUFFIXES fastcv)
find_library(FASTCV_LIB fastcvopt)
option(REQUIRE_FASTCV "fail if FastCV is unavailable" OFF)
if(FASTCV_INCLUDE_DIR AND FASTCV_LIB)
  set(WITH_FASTCV ON)
  message(STATUS "FastCV: ON (${FASTCV_LIB})")
else()
  set(WITH_FASTCV OFF)
  if(REQUIRE_FASTCV)
    message(FATAL_ERROR "FastCV required but fastcv.h / libfastcvopt not found")
  endif()
  message(WARNING "FastCV: OFF (fastcv.h / libfastcvopt not found), OpenCV LK is used")
endif()

add_library(tracking_odom_core SHARED src/flow_estimator.cpp src/fastcv_lk.cpp)
target_include_directories(tracking_odom_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include> $<INSTALL_INTERFACE:include>)
target_link_libraries(tracking_odom_core ${OpenCV_LIBS})
target_include_directories(tracking_odom_core SYSTEM PUBLIC ${OpenCV_INCLUDE_DIRS})
if(WITH_FASTCV)
  target_compile_definitions(tracking_odom_core PRIVATE TRACKING_ODOM_WITH_FASTCV)
  target_include_directories(tracking_odom_core SYSTEM PRIVATE ${FASTCV_INCLUDE_DIR})
  target_link_libraries(tracking_odom_core ${FASTCV_LIB})
endif()

add_library(tracking_odom_component SHARED src/flow_node.cpp)
target_link_libraries(tracking_odom_component tracking_odom_core ${OpenCV_LIBS})
ament_target_dependencies(tracking_odom_component rclcpp sensor_msgs geometry_msgs std_msgs)
if(WITH_DMABUF)
  target_compile_definitions(tracking_odom_component PRIVATE TRACKING_ODOM_WITH_DMABUF)
  target_include_directories(tracking_odom_component SYSTEM PRIVATE
    ${QRB_CAMERA_INCLUDE_DIR} ${DMABUF_TRANSPORT_INCLUDE_DIR})
  target_link_libraries(tracking_odom_component ${QRB_IMAGE_TYPE_LIB} ${DMABUF_TRANSPORT_LIB})
endif()
add_executable(tracking_odom src/tracking_odom_main.cpp)
target_link_libraries(tracking_odom tracking_odom_component)
ament_target_dependencies(tracking_odom rclcpp class_loader)
if(rclcpp_components_FOUND)
  ament_target_dependencies(tracking_odom_component rclcpp_components)
  target_compile_definitions(tracking_odom_component PRIVATE TRACKING_ODOM_HAVE_COMPONENTS)
  rclcpp_components_register_nodes(tracking_odom_component "tracking_odom::FlowOdomNode")
  ament_target_dependencies(tracking_odom rclcpp_components)
else()
  find_path(RCLCPP_COMPONENTS_INCLUDE_DIR rclcpp_components/node_factory.hpp REQUIRED)
  target_include_directories(tracking_odom SYSTEM PRIVATE ${RCLCPP_COMPONENTS_INCLUDE_DIR})
endif()

add_executable(flow_synthetic_test test/synthetic_test.cpp)
target_link_libraries(flow_synthetic_test tracking_odom_core ${OpenCV_LIBS})

# On-target builds on the target image: exported ROS libraries pull in the
# *_rosidl_generator_py.so files, whose Py* symbols only libpython provides.
# Use only for on-target test builds; the Yocto build links normally.
option(ALLOW_SHLIB_UNDEFINED "link executables with --allow-shlib-undefined (on-target build)" OFF)
if(ALLOW_SHLIB_UNDEFINED)
  target_link_options(tracking_odom PRIVATE "LINKER:--allow-shlib-undefined")
  target_link_options(flow_synthetic_test PRIVATE "LINKER:--allow-shlib-undefined")
  # ...and at run time those libraries still need libpython loaded
  find_package(Python3 REQUIRED COMPONENTS Development)
  target_link_libraries(tracking_odom Python3::Python)
endif()

install(TARGETS tracking_odom_core tracking_odom_component
  LIBRARY DESTINATION lib ARCHIVE DESTINATION lib RUNTIME DESTINATION bin)
install(TARGETS tracking_odom flow_synthetic_test DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY include/ DESTINATION include)
install(DIRECTORY config DESTINATION share/${PROJECT_NAME})

ament_package()
