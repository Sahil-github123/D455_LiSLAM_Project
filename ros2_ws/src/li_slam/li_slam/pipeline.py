#!/usr/bin/env python3
"""
pipeline.py  (Nov 2026)
────────────
The whole per-frame SLAM pipeline WITHOUT any ROS: KLT tracking, ORB
re-detection, LandmarkManager, depth, IMU buffering, extrinsic, Observer,
logging, per-stage timing.

Used by BOTH
  * d455_interface_node.py  (live: ROS callbacks only feed it), and
  * tools/run_bag_offline.py (reads a bag file and feeds it every frame, in
    timestamp order, as fast as the CPU allows: deterministic, no drops).
So live and offline results come from identical code.
"""
import os
import time
import numpy as np
import cv2

from li_slam.landmark_manager import LandmarkManager, CameraIntrinsics
from li_slam.imu_buffer import IMUBuffer
from li_slam.frame_measurement import FrameMeasurement, LandmarkMeasurement
from li_slam.mydata_logger import DataLogger
from li_slam.observer.observer import Observer


class SlamPipeline:
    EXCLUSION_RADIUS = 10      # px — mask radius around tracked points
    FB_MAX_ERR_PX = 1.5        # KLT forward-backward check
    BORDER_PX = 10

    def __init__(self, log_dir='d455_logs', min_tracked=200, orb_features=500,
                 gains=(2.0, 2.0, 1.0, 4.0), outlier_gate_m=0.3, max_landmarks=None,
                 log_landmarks=True, print_every=30, stale_timeout=60.0):
        os.makedirs(log_dir, exist_ok=True)
        self.log_dir = log_dir
        self.min_tracked = min_tracked
        self.orb = cv2.ORB_create(nfeatures=orb_features)
        self.lm_mgr = LandmarkManager()
        self.lm_mgr.STALE_TIMEOUT = stale_timeout     # lost landmarks kept for re-identification
        self.imu_buf = IMUBuffer()
        self.observer = Observer(kR=gains[0], kv=gains[1], kx=gains[2], kp=gains[3],
                                 outlier_gate_m=outlier_gate_m, max_landmarks=max_landmarks)
        self.observer.print_every = print_every
        self.logger = DataLogger(log_dir=log_dir)
        self.log_landmarks = log_landmarks

        self.intrinsics = None          # CameraIntrinsics
        self.R_bc = None                # camera -> IMU rotation
        self.t_bc = None                # camera origin in IMU frame (m)

        self._prev_gray = None
        self._prev_points = None
        self._prev_ids = []
        self._prev_frame_t = None
        self._prev_wall = None
        self.n_frames = 0

        self._timing_fh = open(os.path.join(log_dir, 'timing.csv'), 'w')
        self._timing_fh.write('timestamp,convert_ms,klt_ms,redetect_ms,depth_ms,observer_ms,log_ms,total_ms,'
                              'n_gyro,n_accel,n_active\n')

    # ------------------------------------------------------------------ setup
    def set_intrinsics(self, fx, fy, cx, cy, depth_scale=0.001):
        self.intrinsics = CameraIntrinsics(fx, fy, cx, cy, depth_scale=depth_scale)

    def set_extrinsic(self, R_bc, t_bc):
        self.R_bc = np.asarray(R_bc, float)
        self.t_bc = np.asarray(t_bc, float)
        with open(os.path.join(self.log_dir, 'extrinsic_cam_to_imu.txt'), 'w') as f:
            f.write(f'R_bc=\n{self.R_bc}\nt_bc={self.t_bc}\n')

    # ------------------------------------------------------------------ IMU (thread-safe)
    def add_gyro(self, t, w):
        self.imu_buf.add_gyro(t, np.asarray(w, float))
        self.logger.log_gyro(t, w)

    def add_accel(self, t, a):
        self.imu_buf.add_accel(t, np.asarray(a, float))
        self.logger.log_accel(t, a)

    # ------------------------------------------------------------------ per frame
    def process_frame(self, t, image, depth_mm):
        """
        t        : frame timestamp (s), header stamp of the colour image
        image    : HxWx3 (BGR or RGB, only grey is used) or HxW uint8
        depth_mm : HxW uint16 depth in mm aligned to the colour image, or None
        Returns the timing dict.
        """
        T = {}
        t0 = time.perf_counter()
        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        self.lm_mgr.now = t
        T['convert_ms'] = (time.perf_counter() - t0) * 1e3

        redetected = False
        t1 = time.perf_counter()
        if self._prev_gray is None:
            self._bootstrap(gray)
            T['klt_ms'] = (time.perf_counter() - t1) * 1e3
            T['redetect_ms'] = 0.0
        else:
            survived_points, survived_ids = self._propagate(gray)
            T['klt_ms'] = (time.perf_counter() - t1) * 1e3
            t2 = time.perf_counter()
            if len(survived_ids) < self.min_tracked:
                redetected = True
                occupied = [tuple(pt.ravel()) for pt in survived_points]
                new_points, new_ids = self._redetect_and_integrate(gray, occupied)
                if new_points:
                    arr = np.array(new_points, dtype=np.float32).reshape(-1, 1, 2)
                    survived_points = (np.concatenate([survived_points, arr], axis=0)
                                       if survived_points.shape[0] > 0 else arr)
                    survived_ids = survived_ids + new_ids
            T['redetect_ms'] = (time.perf_counter() - t2) * 1e3
            self._prev_gray = gray
            self._prev_points = survived_points
            self._prev_ids = survived_ids

        # depth -> 3D (no depth for this frame => NO measurements, never stale ones)
        t3 = time.perf_counter()
        if depth_mm is not None and self.intrinsics is not None:
            self.lm_mgr.update_depth(depth_mm, self.intrinsics)
        else:
            self.lm_mgr.deactivate_all()
        self.lm_mgr.prune_stale()
        for lm_id in [i for i in self.observer.state.landmarks if i not in self.lm_mgr.landmarks]:
            del self.observer.state.landmarks[lm_id]
        T['depth_ms'] = (time.perf_counter() - t3) * 1e3

        # IMU window + observer
        t4 = time.perf_counter()
        t_prev = self._prev_frame_t if self._prev_frame_t is not None else t - 1e-3
        gyro_s, accel_s = self.imu_buf.extract_window(t_prev, t)
        self._prev_frame_t = t
        fm = self._build_frame_measurement(t, gyro_s, accel_s)
        if self.R_bc is None:
            fm.landmarks = []          # never feed measurements in the wrong frame
        self.observer.process(fm)
        T['observer_ms'] = (time.perf_counter() - t4) * 1e3

        # logging
        t5 = time.perf_counter()
        wall = time.perf_counter()
        fps = 1.0 / (wall - self._prev_wall) if self._prev_wall else 0.0
        self._prev_wall = wall
        if depth_mm is not None and self.n_frames % 10 == 0:
            self.logger.log_depth_frame(t, depth_mm)
        if self.log_landmarks:
            self.logger.log_landmarks(t, self.lm_mgr)
        self.logger.log_frame_summary(t, self.lm_mgr, len(gyro_s), len(accel_s), redetected, fps)
        T['log_ms'] = (time.perf_counter() - t5) * 1e3
        T['total_ms'] = (time.perf_counter() - t0) * 1e3
        self._timing_fh.write(f"{t:.6f},{T['convert_ms']:.2f},{T['klt_ms']:.2f},{T['redetect_ms']:.2f},"
                              f"{T['depth_ms']:.2f},{T['observer_ms']:.2f},{T['log_ms']:.2f},{T['total_ms']:.2f},"
                              f"{len(gyro_s)},{len(accel_s)},{len(fm.landmarks)}\n")
        self.n_frames += 1
        if self.n_frames % 300 == 0:
            self.save()
        T['frame_measurement'] = fm
        return T

    def save(self):
        self.observer.save_diagnostics(os.path.join(self.log_dir, 'li_slam_diag.npz'))
        self._timing_fh.flush()

    def close(self):
        self.save()
        self.logger.close()
        self._timing_fh.close()
        try:
            from li_slam.observer.observer_diagnostics import plot_diagnostics
            plot_diagnostics(self.observer.diag, self.observer.state, save_dir=self.log_dir, show=False)
        except Exception as e:
            print(f'plot_diagnostics failed: {e}')

    # ------------------------------------------------------------------ tracking
    def _bootstrap(self, gray):
        kps, des = self.orb.detectAndCompute(gray, None)
        self._prev_gray = gray
        if des is None or len(des) == 0:
            self._prev_points = np.empty((0, 1, 2), np.float32)
            self._prev_ids = []
            return
        pts, ids = [], []
        for kp, d in zip(kps, des):
            ids.append(self.lm_mgr.create(d, kp.pt))
            pts.append(kp.pt)
        self._prev_points = np.array(pts, dtype=np.float32).reshape(-1, 1, 2)
        self._prev_ids = ids

    def _propagate(self, gray):
        if self._prev_points is None or len(self._prev_points) == 0:
            return np.empty((0, 1, 2), np.float32), []
        nxt, st, _ = cv2.calcOpticalFlowPyrLK(self._prev_gray, gray, self._prev_points, None)
        back, st_b, _ = cv2.calcOpticalFlowPyrLK(gray, self._prev_gray, nxt, None)
        fb = np.linalg.norm(self._prev_points - back, axis=2).reshape(-1)
        h, w = gray.shape[:2]
        b = self.BORDER_PX
        ok = ((st.ravel() == 1) & (st_b.ravel() == 1) & (fb < self.FB_MAX_ERR_PX)
              & (nxt[:, 0, 0] >= b) & (nxt[:, 0, 0] < w - b)
              & (nxt[:, 0, 1] >= b) & (nxt[:, 0, 1] < h - b))
        pts, ids = [], []
        for i, good in enumerate(ok):
            lm_id = self._prev_ids[i]
            if not good:
                self.lm_mgr.mark_lost(lm_id)
                continue
            self.lm_mgr.mark_tracked(lm_id, tuple(nxt[i].ravel()))
            pts.append(nxt[i]); ids.append(lm_id)
        pts = np.array(pts, dtype=np.float32).reshape(-1, 1, 2) if pts else np.empty((0, 1, 2), np.float32)
        return pts, ids

    def _redetect_and_integrate(self, gray, occupied):
        mask = np.full(gray.shape, 255, dtype=np.uint8)
        for x, y in occupied:
            cv2.circle(mask, (int(x), int(y)), self.EXCLUSION_RADIUS, 0, -1)
        kps, des = self.orb.detectAndCompute(gray, mask)
        if des is None or len(des) == 0:
            return [], []
        res = self.lm_mgr.integrate_new_detections(kps, des)
        return [p for (_i, p, _n) in res], [i for (i, _p, _n) in res]

    def _build_frame_measurement(self, t, gyro_s, accel_s):
        lms = []
        for lm in self.lm_mgr.get_active_landmarks():
            pb = None
            if lm.position_camera is not None and self.R_bc is not None:
                pb = self.R_bc @ np.asarray(lm.position_camera, np.float64) + self.t_bc
            lms.append(LandmarkMeasurement(id=lm.id, pixel=lm.pixel, descriptor=lm.descriptor,
                                           depth=lm.depth, position_camera=lm.position_camera,
                                           track_age=lm.track_age, confidence=lm.descriptor_quality,
                                           position_body=pb))
        return FrameMeasurement(timestamp=t, landmarks=lms,
                                gyro_samples=[(s.timestamp, s.value) for s in gyro_s],
                                accel_samples=[(s.timestamp, s.value) for s in accel_s],
                                camera_intrinsics=self.intrinsics)
