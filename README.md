# tracking_odom

Downward OV9282 tracking camera -> metric floor velocity for `odom_ros2`
(`adapter: twist`, `model: floor_flow_xy`). C++ port of the Python prototype in
`../optical_flow_odom` (kept as reference).

## Why one process with the camera

Measured on the target: the camera runs at 30 fps, but a separate subscriber
over DDS gets 5-7 fps while the rear camera streams too. qrb_ros_camera
publishes a type-adapted NV12 dmabuf; only inter-process subscribers force
an NV12 -> bgr8 conversion (2.7 MB/frame) and a copy through UDP loopback
(the image's Fast DDS is UDP-only).

`tracking_odom` therefore runs `qrb_ros_camera::CameraNode` (loaded from
`libcamera_component.so` with class_loader) and `FlowOdomNode` in one process
with intra-process comms: the flow node maps the dmabuf and reads the Y plane
(= the mono image) directly. `/tracking/image` stays available for rosboard.

Alternatives considered:
- separate C++ node subscribing to `/tracking/image`: same bgr8 conversion
  and DDS copy as now, only the deserialization gets cheaper;
- own qmmf client opening the camera directly: full control (exposure,
  buffer lifetime, sensor timestamps) but ~300 more lines duplicated from
  qrb_ros_camera, no qmmf headers on the target, and a preview topic for rosboard
  would have to be re-implemented. Keep as a fallback.

## Known caveats of the in-process path

- qrb_ros_camera returns the buffer to the camera right after `publish()`
  (`release_ref` after the listeners). The flow callback copies the
  downscaled Y plane immediately in its own callback, the heavy work runs in a
  worker thread; the race window is small but not zero. Proper fix: keep the
  frame ref until the DmaBuffer is destroyed (patch to qrb_ros_camera).
- Stamps: needs `publish_latency_type: 0` (sensor time); 1 stamps the publish
  time. qrb_ros_camera adds a BOOTTIME->ROS offset taken once at start; the
  board may have no RTC, so after an NTP step the node re-applies the current offset
  (`fix_clock_step`).
- No other qrb_ros_camera client may hold the same camera at the same time
  (one owner per camera). For odometry the camera has to run all the time
  anyway, so `tracking_odom` should be the only owner of the tracking camera.

## CPU load

Per frame pair (640x360, RB3 Gen 2): OpenCV Lucas-Kanade cost ~30 ms of CPU (it spreads over all
cores), the Gaussian sigma 8 of the DoG ~22 ms, `goodFeaturesToTrack` ~10 ms. The node therefore
used about two cores at 30 fps. Now: LK on Qualcomm FastCV (`use_fastcv`, NEON or the Hexagon DSP
with `fastcv_mode: 2`), the wide DoG blur on a 1/4 size image, corners on the half-resolution image
and the noise / texture statistics refreshed every `stats_every` frames: ~16 ms of CPU per frame
(~12 ms with DSP offload) at unchanged accuracy (`flow_synthetic_test --fastcv 0`, 10/10).
FastCV needs `fastcv.h` + `libfastcvopt` at build time (optional; `-DREQUIRE_FASTCV=ON` makes it
mandatory) and, for the DSP mode, the FastRPC device for the process user.
`flow_synthetic_test [--fastcv MODE] [--full-res-corners]` compares the backends.

## Process rights

The qmmf client needs: a user in the `video` group (DRM device and DMA heap), `AmbientCapabilities=CAP_SYS_PTRACE` (buffer fds
are taken from cam-server). Without CAP_SYS_PTRACE the session starts but no
frame ever arrives - the stock qrb_ros_camera binary behaves the same.
Parameter files must use `/**/tracking_camera:` / `/**/floor_flow:` keys (the
nodes live in a namespace).

## Measured on the target (2026-12-08, office dark, robot standing)

Run with the other camera client stopped, via setpriv with the rights above:
camera 29.9 fps, flow processed ~28 fps (12 frames dropped in ~40 s, pair dt
median 34 ms, max 101 ms), processing median 29 ms / p90 33 ms (LK 18 ms,
stats 8.5 ms, phase correlation 2.3 ms) - close to the 33 ms frame budget;
reduce `max_corners`, pyramid levels or `scale` if it drops more on a lit
floor. Stamps monotonic, ~95 ms older than receive time (sensor time).
`/tracking/image` still served 29.5 fps to an external subscriber.
All frames invalid (dark), nothing published on `~/twist`, as expected.

## Build

Yocto: ordinary ament_cmake package (needs rclcpp_components,
dmabuf-transport, qrb-ros-camera); pass `-DREQUIRE_DMABUF=ON` so the build
fails instead of dropping the dmabuf camera input. Run it as a service with the
process rights above. On the target image (no -dev files for those):

```
colcon build --cmake-args -DCMAKE_BUILD_TYPE=Release \
  -DDMABUF_TRANSPORT_INCLUDE_DIR=<copy of dmabuf_transport headers> \
  -DRCLCPP_COMPONENTS_INCLUDE_DIR=<copy of rclcpp_components headers> \
  -DALLOW_SHLIB_UNDEFINED=ON
```

## Run

```
tracking_odom --camera-params config/tracking_camera.yaml \
              --flow-params config/floor_flow.yaml --namespace /tracking
```

Topics: `/tracking/image` (camera), `/tracking/floor_flow/twist`,
`/tracking/floor_flow/status` (JSON per frame: valid, why, metrics,
timings, dropped frames). `flow_synthetic_test` checks signs, scale and lever
arm on a rendered floor (passes on the target).

## odom_ros2 source

```yaml
source.flow.adapter: twist
source.flow.model: floor_flow_xy
source.flow.topic: /tracking/floor_flow/twist
source.flow.sensor_frame: base_link
source.flow.freshness_ns: 200000000
source.flow.provenance.complete: true
source.flow.provenance.physical_sources: [tracking_camera]
```

## Calibration still needed

`height_m` (velocity scale), `img_to_base` (push forward / left, vx / vy must
be positive), intrinsics, `ignore_mask` (casters incl. swivel range, from
`tracking_cam_quality/cam_quality.py` while driving), gate thresholds on a lit
floor.
