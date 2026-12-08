# multi_marker_robot_pose_estimation

[![Pipeline status](https://github.com/sam-xl/multi_marker_robot_pose_estimation/actions/workflows/ci.yml/badge.svg)](https://github.com/sam-xl/multi_marker_robot_pose_estimation/actions/workflows/ci.yml) \
[![Latest Release](https://img.shields.io/github/v/release/sam-xl/multi_marker_robot_pose_estimation?sort=semver)](https://github.com/sam-xl/multi_marker_robot_pose_estimation/releases/latest) \
[![Maturity](https://img.shields.io/badge/maturity-M1-blue.svg)](#) \
[![License](https://img.shields.io/github/license/sam-xl/multi_marker_robot_pose_estimation)](LICENSE)

## Overview

This repository provides the `multi_marker_robot_pose_estimation` package, which can be used to estimate the robot pose based on a multiple ArUco markers.

**Authors: Jasper van Brakel, Wouter Caarls, Nithish Kumar ([SAM XL](https://samxl.tudelftcampus.nl/))**

**Maintainers: Wouter Caarls, W.Caarls@tudelft.nl**

This package hase been developed and tested under ROS2 Jazzy and Ubuntu 24.04 (Noble).

## Installation

### Building

To build from source, clone the latest version from this repository into your workspace:

```bash
cd ros_ws/src
git clone https://github.com/sam-xl/multi_marker_robot_pose_estimation.git
```

Use [`vcstool`](https://github.com/dirk-thomas/vcstool) to clone other project packages and complete the project workspace:

```bash
cd ros_ws/src
vcs import < multi_marker_robot_pose_estimation/.repos
```

Install the dependencies of the cloned packages using `rosdep`:

```bash
cd ros_ws/src
rosdep install --from-paths . --ignore-src -y
```

Finally, build all packages in the workspace:

```bash
colcon build
```

## Usage

To run the `pose_estimator` node run the following command

```bash
ros2 run multi_marker_robot_pose_estimation pose_estimator
```

To run the `mm_pose_estimator` node run the following command

```bash
ros2 run multi_marker_robot_pose_estimation mm_pose_estimator --ros-args -r image:=/camera/camera/color/image_raw -r camera_info:=/camera/camera/color/camera_info -p tf_frame_id:=base_link_estimated
```

## Nodes

### `pose_estimator`

Provides a service to estimate the pose based on a single specified ArUco marker.

#### Subscribed Topics

- `/tf{,_static}` ([tf2_msgs/msg/TFMessage](https://docs.ros.org/en/jazzy/p/tf2_msgs/msg/TFMessage.html))\
  This node listens to the TF topics to keep its own TF Buffer.

- `/aruco/markers` ([aruco_interfaces/msg/ArucoMarkers](https://github.com/sam-xl/ros2-aruco-pose-estimation/blob/main/aruco_interfaces/msg/ArucoMarkers.msg))\
  The ArUco marker detections.

#### Services

- `get_estimated_pose` ([multi_marker_robot_pose_estimation_interfaces/srv/EstimatePose](./multi_marker_robot_pose_estimation_interfaces/srv/EstimatePose.srv))\
  Gets the estimated pose based on the specified `marker_id` and frames.

### `mm_pose_estimator`

Provides robot pose estimation based on all available aruco marker reference TFs. All TF frames ending in `aruco_ref_XXX` are used, with `XXX` being the ArUco marker ID. The node can publish the pose of any frame connected to the camera (default `base_link`) in any frame connected to the aruco markers (default `world`). It can optionally publish this pose as a TF under a chosen name.

#### Subscribed Topics

- `/tf{,_static}` ([tf2_msgs/msg/TFMessage](https://docs.ros.org/en/jazzy/p/tf2_msgs/msg/TFMessage.html))\
  This node listens to the TF topics to keep its own TF Buffer.

- `image` ([sensor_msgs/Image](https://docs.ros.org/en/jazzy/p/sensor_msgs/msg/Image.html))\
  The RGB camera image to detect markers on.

- `camera_info` ([sensor_msgs/CameraInfo](https://docs.ros.org/en/jazzy/p/sensor_msgs/msg/CameraInfo.html))\
  The camera parameters associated with `image`.

#### Published Topics

- `/tf` ([tf2_msgs/msg/TFMessage](https://docs.ros.org/en/jazzy/p/tf2_msgs/msg/TFMessage.html))\
  If desired, the estimated robot pose can be published on TF.

- `~/pose` ([geometry_msgs/PoseWithCovarianceStamped](https://docs.ros.org/en/jazzy/p/geometry_msgs/msg/PoseWithCovarianceStamped.html))
  Robot pose estimate. The covariance is [calculated](docs/pose_estimation.pdf) based on the reprojection error of the marker detection.

- `~/debug_image` ([sensor_msgs/Image](https://docs.ros.org/en/jazzy/p/sensor_msgs/msg/Image.html))\
  Camera image with superimposed detection information. Only published if `debug` parameter is set.

#### Parameters

- `marker_size` (double)\
  Size of the markers in meters. Defaults to `0.2`.

- `aruco_dictionary_id` (string)\
  Dictionary that was used to generate markers. Defaults to `DICT_ARUCO_MIP_36h12`

- `world_frame_id` (string)\
  Frame in which to publish pose. Defaults to `world`. All aruco marker reference positions must be convertible to this frame.

- `base_frame_id` (string)\
  Frame of which to publish pose. Defaults to `base_link`. The detected camera pose is converted to this frame.

- `tf_frame_id` (string)\
  Frame as which to publish TF. If empty, no TF is published. This is useful if another node is already publishing the actual `world`->`base_frame_id` transformation.

- `tf_alpha` (double)\
  Weight $\alpha$ of the newest estimate in the exponential moving average of the TF, $\alpha * q_{\mathrm{new}} + (1 - \alpha) * q_{\mathrm{prev}}$. Defaults to `0.15`, from `0.01` to `1`. `1` disables smoothing; lowering it averages over more frames (about $1/\alpha$), which increases accuracy while the robot is stationary and makes the TF lag while it moves. `~/pose` is not smoothed.

- `sigma_min` (double)\
  Lower bound on the per-coordinate pixel noise $\sigma$ of the pose covariance, in pixels. Defaults to `0.5`. Raising it raises the covariance of frames with small reprojection errors, such as single-marker frames that fit by chance. Measure it as the noise of a static camera's corner detections, or take the camera calibration RMS error.

- `reprojection_error` (double)\
  Largest reprojection error, in pixels, of a marker corner that agrees with the pose. Defaults to `12.0`. OpenCV's USAC (`cv2.solvePnPRansac` with `cv2.UsacParams`) finds the pose that the most corners agree with, and only those corners go into the published pose. Lowering it rejects more corners as outliers. The default suits 640×480 images; scale it with the image width.

- `min_markers` (int)\
  Fewest markers whose corners must agree on a pose for it to be published. A marker counts when at least one of its corners agrees. Defaults to `3`. With 1 or 2 small markers, the pose can flip between the two fits of a square.

- `fps` (double)\
  Maximum frames per second to process. Defaults to `5`.

- `debug` (bool)\
  Publish `~/debug_image` to debug pose estimation.

## Bugs & Feature Requests

Please report bugs and request features using the [Issue Tracker](https://github.com/sam-xl/multi_marker_robot_pose_estimation/issues).
