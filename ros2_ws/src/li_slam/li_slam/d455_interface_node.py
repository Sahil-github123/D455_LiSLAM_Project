#!/usr/bin/env python3
"""
d455_interface_node.py  (rewritten Nov 2026)
────────────────────────
Thin ROS 2 wrapper around li_slam/pipeline.py (SlamPipeline). All tracking,
depth, IMU and observer logic lives in the pipeline, so this node and
tools/run_bag_offline.py run identical code.

Why the rewrite (what went wrong in the first hardware runs)
  * Depth starvation: colour and depth callbacks shared one mutually-exclusive
    callback group; the colour callback was always ready, so the depth callback
    almost never ran ("closest depth dt = -10.7 s"); hence ~0 active landmarks.
    -> colour+depth now arrive as ONE synchronised pair (message_filters).
  * Slow callback blocked everything (IMU gaps of 0.1-2 s, frame dt up to 5 s).
    -> callbacks only store data; a worker thread processes the NEWEST pair and
       skips older ones (counted), so lag can never build up.
  * IMUBuffer was not thread-safe -> now locked.
  * rclpy.shutdown() called twice on Ctrl-C -> guarded.
"""
import threading
import time
import numpy as np
import cv2

import rclpy
import rclpy.executors
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import Image, Imu, CameraInfo
from cv_bridge import CvBridge
import message_filters
import tf2_ros

from li_slam.pipeline import SlamPipeline
from li_slam.live_viz import LiveVisualizer


def _stamp(h):
    return h.stamp.sec + h.stamp.nanosec * 1e-9


def _quat_to_R(x, y, z, w):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class D455Interface(Node):
    def __init__(self):
        super().__init__('d455_interface')
        P = self.declare_parameter
        log_dir = P('log_dir', 'd455_logs').value
        gains = P('gains', [2.0, 2.0, 1.0, 4.0]).value
        gate = P('outlier_gate_m', 0.3).value
        max_lm = P('max_landmarks', 0).value
        self._show = P('show_windows', False).value
        self._slop = P('sync_slop', 0.02).value
        self._imu_frame = P('imu_frame', '').value or None
        self._fallback = P('cam_to_imu_fallback', 'identity').value
        init_seconds = P('init_seconds', 3.0).value
        world_frame = P('world_frame', 'li_slam_world').value
        self._link_frame = P('camera_link_frame', 'camera_link').value
        self._attach_tree = P('attach_camera_tree', True).value   # TF world -> camera_link

        self.pipe = SlamPipeline(log_dir=log_dir,
                                 min_tracked=P('min_tracked', 200).value,
                                 orb_features=P('orb_features', 500).value,
                                 gains=gains, outlier_gate_m=(gate if gate > 0 else None),
                                 max_landmarks=(max_lm if max_lm > 0 else None),
                                 log_landmarks=P('log_landmarks', False).value,
                                 stale_timeout=P('stale_timeout', 10.0).value)
        self.pipe.observer.propagator.init_seconds = init_seconds
        self._bridge = CvBridge()
        self._viz = LiveVisualizer(self, world_frame=world_frame)
        self._tf_buffer = tf2_ros.Buffer()
        self._tf_listener = tf2_ros.TransformListener(self._tf_buffer, self)

        # newest synchronised (colour, depth) pair, handed to the worker
        self._lock = threading.Lock()
        self._pending = None
        self._event = threading.Event()
        self._running = True
        self.n_pairs = self.n_skipped = self.n_processed = 0
        self._last_report = time.time()

        imu_qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                             history=HistoryPolicy.KEEP_LAST, depth=500)
        self.create_subscription(Imu, '/camera/camera/gyro/sample', self._gyro_cb, imu_qos)
        self.create_subscription(Imu, '/camera/camera/accel/sample', self._accel_cb, imu_qos)
        self.create_subscription(CameraInfo, '/camera/camera/color/camera_info', self._info_cb, 10)
        c_sub = message_filters.Subscriber(self, Image, '/camera/camera/color/image_raw')
        d_sub = message_filters.Subscriber(self, Image, '/camera/camera/aligned_depth_to_color/image_raw')
        self._sync = message_filters.ApproximateTimeSynchronizer([c_sub, d_sub], queue_size=10, slop=self._slop)
        self._sync.registerCallback(self._pair_cb)

        self._worker = threading.Thread(target=self._work, daemon=True)
        self._worker.start()
        self.get_logger().info(f'D455 interface started; logging to {log_dir}')

    # ------------------------------------------------------------- callbacks (cheap)
    def _gyro_cb(self, msg):
        if self._imu_frame is None and msg.header.frame_id:
            self._imu_frame = msg.header.frame_id
            self.get_logger().info(f'IMU frame (from gyro msgs): {self._imu_frame}')
        v = msg.angular_velocity
        self.pipe.add_gyro(_stamp(msg.header), np.array([v.x, v.y, v.z]))

    def _accel_cb(self, msg):
        v = msg.linear_acceleration
        self.pipe.add_accel(_stamp(msg.header), np.array([v.x, v.y, v.z]))

    def _info_cb(self, msg):
        if self.pipe.intrinsics is None:
            self.pipe.set_intrinsics(msg.k[0], msg.k[4], msg.k[2], msg.k[5])
            self.get_logger().info(f'intrinsics fx={msg.k[0]:.1f} fy={msg.k[4]:.1f} '
                                   f'cx={msg.k[2]:.1f} cy={msg.k[5]:.1f} ({msg.width}x{msg.height})')

    def _pair_cb(self, color_msg, depth_msg):
        with self._lock:
            if self._pending is not None:
                self.n_skipped += 1          # worker still busy: older pair is dropped
            self._pending = (color_msg, depth_msg)
            self.n_pairs += 1
        self._event.set()

    # ------------------------------------------------------------- worker thread
    def _work(self):
        while self._running:
            if not self._event.wait(timeout=0.2):
                continue
            with self._lock:
                pair, self._pending = self._pending, None
                self._event.clear()
            if pair is None:
                continue
            try:
                self._process(*pair)
            except Exception as e:                     # keep running, but make it visible
                self.get_logger().error(f'frame processing failed: {e!r}')

    def _process(self, color_msg, depth_msg):
        t = _stamp(color_msg.header)
        # wait (briefly) until IMU has arrived up to this frame's time
        for _ in range(10):
            tg, ta = self.pipe.imu_buf.latest_time()
            if tg is not None and ta is not None and tg >= t and ta >= t - 0.02:
                break
            time.sleep(0.005)
        if self.pipe.R_bc is None:
            self._lookup_extrinsic(color_msg.header.frame_id)
        if self._attach_tree and self._viz.T_body_link is None and self._imu_frame:
            self._lookup_link()
        img = self._bridge.imgmsg_to_cv2(color_msg, desired_encoding='mono8')
        depth = self._bridge.imgmsg_to_cv2(depth_msg, desired_encoding='passthrough')
        if depth_msg.encoding == '32FC1':
            depth = (np.nan_to_num(depth) * 1000.0).astype(np.uint16)
        T = self.pipe.process_frame(t, img, depth)
        self.n_processed += 1
        fm = T['frame_measurement']
        st = self.pipe.observer.state
        if not rclpy.ok():          # Ctrl-C already shut ROS down: don't publish
            return
        active_ids = [lm.id for lm in fm.landmarks]
        info = dict(frame_ms=T['total_ms'], n_active=len(fm.landmarks),
                    n_tracked=sum(1 for lm in self.pipe.lm_mgr.landmarks.values() if lm.tracked),
                    skipped=self.n_skipped, imu_gaps=self.pipe.observer.propagator.n_large_gaps)
        self._viz.publish(color_msg.header.stamp, st, active_ids, info)
        self._viz.publish_image(color_msg.header.stamp, color_msg.header.frame_id, img,
                                self.pipe.lm_mgr, active_ids, info)
        if self._show:
            vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            for lm in fm.landmarks:
                cv2.circle(vis, (int(lm.pixel[0]), int(lm.pixel[1])), 3, (0, 255, 0), -1)
            cv2.imshow('li_slam tracks (active)', vis)
            cv2.waitKey(1)
        now = time.time()
        if now - self._last_report > 5.0:
            self._last_report = now
            pr = self.pipe.observer.propagator
            self.get_logger().info(
                f'pairs {self.n_pairs}, processed {self.n_processed}, skipped {self.n_skipped} | '
                f'frame {T["total_ms"]:.0f} ms | active {len(fm.landmarks)} | '
                f'IMU gaps {pr.n_large_gaps} | x = {np.round(st.x, 3)}')

    def _lookup_extrinsic(self, cam_frame):
        if self._imu_frame is None:
            return
        try:
            tf = self._tf_buffer.lookup_transform(self._imu_frame, cam_frame, Time())
        except Exception as e:
            self._tf_fail = getattr(self, '_tf_fail', 0) + 1
            if self._tf_fail % 30 == 1:
                self.get_logger().warn(f'TF {cam_frame} -> {self._imu_frame} not available yet: {e}')
            if self._fallback == 'identity' and self._tf_fail > 90:
                self.get_logger().warn('using IDENTITY camera->IMU extrinsic (assumption!)')
                self.pipe.set_extrinsic(np.eye(3), np.zeros(3))
            return
        q, p = tf.transform.rotation, tf.transform.translation
        R = _quat_to_R(q.x, q.y, q.z, q.w)
        self.pipe.set_extrinsic(R, [p.x, p.y, p.z])
        ang = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
        self.get_logger().info(f'camera->IMU extrinsic from TF ({cam_frame} -> {self._imu_frame}): '
                               f'rotation {ang:.2f} deg, t = {np.round([p.x, p.y, p.z], 4)} m')

    def _lookup_link(self):
        """camera_link pose in the body (IMU) frame, so TF world->camera_link can be
        published and the whole RealSense tree follows the estimate in RViz."""
        try:
            tf = self._tf_buffer.lookup_transform(self._imu_frame, self._link_frame, Time())
        except Exception:
            return
        q, p = tf.transform.rotation, tf.transform.translation
        T = np.eye(4)
        T[:3, :3] = _quat_to_R(q.x, q.y, q.z, q.w)
        T[:3, 3] = [p.x, p.y, p.z]
        self._viz.T_body_link = T
        self.get_logger().info(f'publishing TF {self._viz.world} -> {self._link_frame} '
                               f'(RealSense TF tree now follows the estimate)')

    def shutdown(self):
        self._running = False
        self._event.set()
        self._worker.join(timeout=2.0)
        print(f'[d455_interface] pairs {self.n_pairs}, processed {self.n_processed}, skipped {self.n_skipped}')
        self.pipe.close()


def main():
    rclpy.init()
    node = D455Interface()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
