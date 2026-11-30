#!/usr/bin/env python3
"""
live_viz.py  (Nov 2026)
────────────
Everything RViz2 needs to show the observer live. ROS-side only; the
observer and pipeline never import this.

Topics (all in frame `world_frame`, default li_slam_world, z up):
  /li_slam/odom          nav_msgs/Odometry   pose + BODY-frame velocity (REP-103)
  /li_slam/path          nav_msgs/Path       trajectory (last max_path poses)
  /li_slam/map           sensor_msgs/PointCloud2  all landmarks p_i in the map
  /li_slam/markers       visualization_msgs/MarkerArray
                           - ns "active":   landmarks used in this frame (green)
                           - ns "velocity": arrow x -> x + v  (1 m/s = 1 m)
                           - ns "hud":      text with live numbers
  /li_slam/tracks_image  sensor_msgs/Image   camera frame with tracked features
                           green = used by the observer, orange = tracked but no
                           valid depth / too young

TF:
  world -> li_slam_body              (the observer's body = IMU frame)
  world -> camera_link (optional)    so the whole RealSense TF tree (colour,
                                     depth, IMU optical frames) hangs off the
                                     estimate and RViz can place the camera.
"""
import numpy as np
import cv2

from geometry_msgs.msg import PoseStamped, TransformStamped, Point
from nav_msgs.msg import Odometry, Path
from sensor_msgs.msg import PointCloud2, PointField, Image
from std_msgs.msg import ColorRGBA, Header
from visualization_msgs.msg import Marker, MarkerArray
from tf2_ros import TransformBroadcaster

from li_slam.observer.observer_rviz import rotation_matrix_to_quaternion


def _cloud_xyz(header, pts):
    """PointCloud2 (x,y,z float32) without needing sensor_msgs_py."""
    pts = np.asarray(pts, dtype=np.float32).reshape(-1, 3)
    msg = PointCloud2()
    msg.header = header
    msg.height = 1
    msg.width = int(pts.shape[0])
    msg.fields = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1)
                  for i, n in enumerate('xyz')]
    msg.is_bigendian = False
    msg.point_step = 12
    msg.row_step = 12 * msg.width
    msg.is_dense = True
    msg.data = pts.tobytes()
    return msg


class LiveVisualizer:
    def __init__(self, node, world_frame='li_slam_world', body_frame='li_slam_body',
                 max_path=3000, map_every=5):
        self.node = node
        self.world = world_frame
        self.body = body_frame
        self.max_path = max_path
        self.map_every = map_every
        self.odom_pub = node.create_publisher(Odometry, 'li_slam/odom', 10)
        self.path_pub = node.create_publisher(Path, 'li_slam/path', 10)
        self.map_pub = node.create_publisher(PointCloud2, 'li_slam/map', 10)
        self.mk_pub = node.create_publisher(MarkerArray, 'li_slam/markers', 10)
        self.img_pub = node.create_publisher(Image, 'li_slam/tracks_image', 10)
        self.tf = TransformBroadcaster(node)
        self.path = Path()
        self.path.header.frame_id = world_frame
        self.n = 0
        self.T_body_link = None      # 4x4: camera_link pose in body frame (from RealSense TF)
        self.link_frame = 'camera_link'

    # ------------------------------------------------------------------
    def publish(self, stamp, state, active_ids, info):
        """info: dict with frame_ms, n_active, n_tracked, imu_gaps, skipped."""
        R, x, v = state.R, np.asarray(state.x, float), np.asarray(state.v, float)
        q = rotation_matrix_to_quaternion(R)
        hdr = Header(stamp=stamp, frame_id=self.world)

        # TF world -> body, and world -> camera_link
        tfs = []
        t = TransformStamped(header=hdr, child_frame_id=self.body)
        t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = map(float, x)
        t.transform.rotation = q
        tfs.append(t)
        if self.T_body_link is not None:
            Rl = R @ self.T_body_link[:3, :3]
            xl = x + R @ self.T_body_link[:3, 3]
            tl = TransformStamped(header=hdr, child_frame_id=self.link_frame)
            tl.transform.translation.x, tl.transform.translation.y, tl.transform.translation.z = map(float, xl)
            tl.transform.rotation = rotation_matrix_to_quaternion(Rl)
            tfs.append(tl)
        self.tf.sendTransform(tfs)

        # Odometry: pose in world, twist in body frame (REP-103)
        od = Odometry(header=hdr, child_frame_id=self.body)
        od.pose.pose.position = Point(x=float(x[0]), y=float(x[1]), z=float(x[2]))
        od.pose.pose.orientation = q
        vb = R.T @ v
        od.twist.twist.linear.x, od.twist.twist.linear.y, od.twist.twist.linear.z = map(float, vb)
        self.odom_pub.publish(od)

        # Path
        ps = PoseStamped(header=hdr)
        ps.pose = od.pose.pose
        self.path.header.stamp = stamp
        self.path.poses.append(ps)
        if len(self.path.poses) > self.max_path:
            del self.path.poses[:len(self.path.poses) - self.max_path]
        self.path_pub.publish(self.path)

        # Markers
        ma = MarkerArray()
        act = Marker(header=hdr, ns='active', id=0, type=Marker.POINTS, action=Marker.ADD)
        act.scale.x = act.scale.y = 0.05
        act.color = ColorRGBA(r=0.1, g=1.0, b=0.1, a=1.0)
        act.pose.orientation.w = 1.0
        act.points = [Point(x=float(p[0]), y=float(p[1]), z=float(p[2]))
                      for p in (state.landmarks[i] for i in active_ids if i in state.landmarks)]
        ma.markers.append(act)
        arr = Marker(header=hdr, ns='velocity', id=0, type=Marker.ARROW, action=Marker.ADD)
        arr.scale.x, arr.scale.y, arr.scale.z = 0.03, 0.06, 0.08     # shaft d, head d, head len
        arr.color = ColorRGBA(r=1.0, g=0.2, b=1.0, a=1.0)
        arr.pose.orientation.w = 1.0
        arr.points = [Point(x=float(x[0]), y=float(x[1]), z=float(x[2])),
                      Point(x=float(x[0] + v[0]), y=float(x[1] + v[1]), z=float(x[2] + v[2]))]
        ma.markers.append(arr)
        hud = Marker(header=hdr, ns='hud', id=0, type=Marker.TEXT_VIEW_FACING, action=Marker.ADD)
        hud.pose.position = Point(x=float(x[0]), y=float(x[1]), z=float(x[2] + 0.35))
        hud.pose.orientation.w = 1.0
        hud.scale.z = 0.08
        hud.color = ColorRGBA(r=1.0, g=1.0, b=1.0, a=1.0)
        hud.text = (f"|v| {np.linalg.norm(v):.2f} m/s  |x| {np.linalg.norm(x):.2f} m\n"
                    f"active {info.get('n_active', 0)}  map {len(state.landmarks)}  "
                    f"{info.get('frame_ms', 0):.0f} ms  skipped {info.get('skipped', 0)}  "
                    f"IMU gaps {info.get('imu_gaps', 0)}")
        ma.markers.append(hud)
        self.mk_pub.publish(ma)

        # Map cloud (every map_every frames)
        if self.n % self.map_every == 0 and state.landmarks:
            self.map_pub.publish(_cloud_xyz(hdr, np.array(list(state.landmarks.values()))))
        self.n += 1

    # ------------------------------------------------------------------
    def publish_image(self, stamp, frame_id, gray, lm_mgr, active_ids, info):
        if self.img_pub.get_subscription_count() == 0:
            return                                     # nobody watching: skip the cost
        vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR) if gray.ndim == 2 else gray.copy()
        act = set(active_ids)
        for lm in lm_mgr.landmarks.values():
            if not lm.tracked or lm.pixel is None:
                continue
            u, w = int(lm.pixel[0]), int(lm.pixel[1])
            col = (60, 255, 60) if lm.id in act else (0, 165, 255)
            cv2.circle(vis, (u, w), 3, col, -1)
        txt = (f"active {info.get('n_active', 0)}  tracked {info.get('n_tracked', 0)}  "
               f"{info.get('frame_ms', 0):.0f} ms")
        cv2.rectangle(vis, (0, 0), (vis.shape[1], 24), (0, 0, 0), -1)
        cv2.putText(vis, txt, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        msg = Image()
        msg.header = Header(stamp=stamp, frame_id=frame_id)
        msg.height, msg.width = vis.shape[:2]
        msg.encoding = 'bgr8'
        msg.is_bigendian = 0
        msg.step = vis.shape[1] * 3
        msg.data = vis.tobytes()
        self.img_pub.publish(msg)
