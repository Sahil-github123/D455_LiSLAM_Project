#!/usr/bin/env python3
"""
observer_rviz.py
──────────────────
Real-time RViz2 visualization for the Section 4.2 observer state.

Deliberately lives on the FRONTEND side (li_slam/, next to
d455_interface_node.py) — not inside li_slam/observer/ — for the same
reason frame_measurement.py exists: the observer backend stays pure
math with no ROS2 imports, and everything ROS-shaped (messages, TF,
publishers) stays out here. observer.py / ObserverState never import
this file or know it exists.

Publishes, every frame:
  - nav_msgs/Odometry   on  <ns>/odometry     — current pose + velocity
  - nav_msgs/Path       on  <ns>/trajectory   — pose history (Fig. 1 analog, live)
  - visualization_msgs/Marker on <ns>/landmarks         — full map, small yellow points
  - visualization_msgs/Marker on <ns>/landmarks_active  — landmarks seen THIS frame, larger green points
  - TF: world_frame -> body_frame

RViz2 setup
-----------
  Fixed Frame:  li_slam_world  (or whatever you pass as world_frame)
  Add displays: Odometry (topic .../odometry), Path (.../trajectory),
                Marker (.../landmarks), Marker (.../landmarks_active), TF.

Note on frames: world_frame/body_frame default to "li_slam_world" /
"li_slam_body" rather than reusing the camera driver's own TF tree
(e.g. "camera_link"), so this doesn't fight with whatever
realsense2_camera is already broadcasting. Remap if you'd rather unify
them with your existing TF tree.
"""

import numpy as np

from rclpy.node import Node
from nav_msgs.msg import Odometry, Path
from geometry_msgs.msg import PoseStamped, TransformStamped, Point, Quaternion
from visualization_msgs.msg import Marker
from std_msgs.msg import ColorRGBA
from tf2_ros import TransformBroadcaster


def rotation_matrix_to_quaternion(R: np.ndarray) -> Quaternion:
    """
    3x3 SO(3) rotation matrix -> geometry_msgs/Quaternion (x,y,z,w).
    Shepperd's method — numerically stable for all rotations, no
    extra dependency (avoids pulling scipy into the ROS-facing file).
    """
    m00, m01, m02 = R[0, 0], R[0, 1], R[0, 2]
    m10, m11, m12 = R[1, 0], R[1, 1], R[1, 2]
    m20, m21, m22 = R[2, 0], R[2, 1], R[2, 2]
    trace = m00 + m11 + m22

    if trace > 0.0:
        s = 0.5 / np.sqrt(trace + 1.0)
        w = 0.25 / s
        x = (m21 - m12) * s
        y = (m02 - m20) * s
        z = (m10 - m01) * s
    elif m00 > m11 and m00 > m22:
        s = 2.0 * np.sqrt(1.0 + m00 - m11 - m22)
        w = (m21 - m12) / s
        x = 0.25 * s
        y = (m01 + m10) / s
        z = (m02 + m20) / s
    elif m11 > m22:
        s = 2.0 * np.sqrt(1.0 + m11 - m00 - m22)
        w = (m02 - m20) / s
        x = (m01 + m10) / s
        y = 0.25 * s
        z = (m12 + m21) / s
    else:
        s = 2.0 * np.sqrt(1.0 + m22 - m00 - m11)
        w = (m10 - m01) / s
        x = (m02 + m20) / s
        y = (m12 + m21) / s
        z = 0.25 * s

    q = Quaternion()
    q.x, q.y, q.z, q.w = float(x), float(y), float(z), float(w)
    return q


class ObserverRvizPublisher:
    """
    Instantiate once in D455Interface.__init__(), call publish() once
    per frame after self._observer.process(frame_measurement).
    """

    def __init__(self, node: Node,
                 world_frame: str = "li_slam_world",
                 body_frame: str = "li_slam_body",
                 topic_ns: str = "li_slam",
                 max_path_length: int = 3000):
        self.node = node
        self.world_frame = world_frame
        self.body_frame = body_frame
        self.max_path_length = max_path_length

        self.odom_pub = node.create_publisher(Odometry, f"{topic_ns}/odometry", 10)
        self.path_pub = node.create_publisher(Path, f"{topic_ns}/trajectory", 10)
        self.map_pub = node.create_publisher(Marker, f"{topic_ns}/landmarks", 10)
        self.active_map_pub = node.create_publisher(Marker, f"{topic_ns}/landmarks_active", 10)
        self.tf_broadcaster = TransformBroadcaster(node)

        self._path_msg = Path()
        self._path_msg.header.frame_id = world_frame

    def publish(self, state, stamp, active_landmark_ids=None):
        """
        state: ObserverState (has .R (3,3), .v (3,), .x (3,), .landmarks dict{id: (3,)})
        stamp: builtin_interfaces/Time — pass the triggering message's
               header.stamp (e.g. the RGB frame's) so RViz timing lines
               up with the rest of the TF tree.
        active_landmark_ids: optional iterable of landmark ids observed
               in the current frame, to highlight separately from the
               full map. If omitted, only the full map is published.
        """
        quat = rotation_matrix_to_quaternion(state.R)
        x, y, z = (float(v) for v in state.x)
        vx, vy, vz = (float(v) for v in state.v)

        # --- Odometry ---
        odom = Odometry()
        odom.header.stamp = stamp
        odom.header.frame_id = self.world_frame
        odom.child_frame_id = self.body_frame
        odom.pose.pose.position.x = x
        odom.pose.pose.position.y = y
        odom.pose.pose.position.z = z
        odom.pose.pose.orientation = quat
        # v is expressed in the world frame (see propagator.py's
        # v_dot = R a + g), Odometry.twist is conventionally body-frame —
        # left as world-frame here since we have no covariance/consumer
        # that cares about the distinction; note it if you wire this
        # into anything that assumes REP-103 body-frame twist.
        odom.twist.twist.linear.x = vx
        odom.twist.twist.linear.y = vy
        odom.twist.twist.linear.z = vz
        self.odom_pub.publish(odom)

        # --- TF: world -> body ---
        t = TransformStamped()
        t.header.stamp = stamp
        t.header.frame_id = self.world_frame
        t.child_frame_id = self.body_frame
        t.transform.translation.x = x
        t.transform.translation.y = y
        t.transform.translation.z = z
        t.transform.rotation = quat
        self.tf_broadcaster.sendTransform(t)

        # --- Path (trajectory so far) ---
        pose_stamped = PoseStamped()
        pose_stamped.header.stamp = stamp
        pose_stamped.header.frame_id = self.world_frame
        pose_stamped.pose = odom.pose.pose
        self._path_msg.header.stamp = stamp
        self._path_msg.poses.append(pose_stamped)
        if len(self._path_msg.poses) > self.max_path_length:
            self._path_msg.poses.pop(0)
        self.path_pub.publish(self._path_msg)

        # --- Full landmark map ---
        if state.landmarks:
            marker = Marker()
            marker.header.frame_id = self.world_frame
            marker.header.stamp = stamp
            marker.ns = "li_slam_map"
            marker.id = 0
            marker.type = Marker.POINTS
            marker.action = Marker.ADD
            marker.scale.x = 0.03
            marker.scale.y = 0.03
            marker.color = ColorRGBA(r=1.0, g=1.0, b=0.0, a=0.8)
            marker.points = [Point(x=float(p[0]), y=float(p[1]), z=float(p[2]))
                              for p in state.landmarks.values()]
            self.map_pub.publish(marker)

        # --- Landmarks observed this frame (highlighted) ---
        if active_landmark_ids:
            active_marker = Marker()
            active_marker.header.frame_id = self.world_frame
            active_marker.header.stamp = stamp
            active_marker.ns = "li_slam_active"
            active_marker.id = 0
            active_marker.type = Marker.POINTS
            active_marker.action = Marker.ADD
            active_marker.scale.x = 0.06
            active_marker.scale.y = 0.06
            active_marker.color = ColorRGBA(r=0.0, g=1.0, b=0.0, a=1.0)
            active_marker.points = [
                Point(x=float(state.landmarks[i][0]),
                      y=float(state.landmarks[i][1]),
                      z=float(state.landmarks[i][2]))
                for i in active_landmark_ids if i in state.landmarks
            ]
            self.active_map_pub.publish(active_marker)
