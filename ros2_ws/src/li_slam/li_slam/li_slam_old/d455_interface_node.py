#!/usr/bin/env python3
"""
D455 Interface Node — Feature Tracking + Landmark Management
for Landmark-Inertial SLAM (LI-SLAM) observer implementation.

KEY DESIGN DECISION (read this before touching the code) (claude@30-06-2026)
──────────────────────────────────────────────────────────
A landmark and the track that follows it are NOT two separate things that
need to be kept in sync — they are the SAME entity at different stages of
its life:

    DETECTED (new corner found) ──► TRACKED (KLT follows it frame-to-frame)
         ▲                                        │
         │                                        ▼ (KLT loses it)
         └──────── RE-IDENTIFIED ◄──────────── LOST
                 (descriptor match
                  against lost-but-
                  recent landmarks)

So there is ONE id space (`landmark_id`) and ONE dict (`self.landmarks`).
A `Landmark` simply has a `tracked: bool` flag. While `tracked=True`, KLT
optical flow owns its pixel position every frame — there is NO descriptor
re-matching happening, because there's nothing to re-identify: we already
know which landmark it is.

Descriptor matching (the expensive, ambiguous part) is ONLY invoked for
points that KLT has LOST and points freshly DETECTED in this frame — i.e.
exactly the redetect step, and only there. This is what was missing before:
descriptors were being recomputed and re-matched for already-tracked points
every single frame, which is redundant (we already know their identity) and
was the source of the runaway landmark count.
"""

import time
import numpy as np
import cv2

import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image, Imu
from cv_bridge import CvBridge


# ──────────────────────────────────────────────────────────────────────────────
# Data class
# ──────────────────────────────────────────────────────────────────────────────

class Landmark:
    """
    A persistent map entity. One id for its entire life, whether it's
    currently being tracked by KLT or sitting dormant after being lost.

    state machine:
        tracked=True              -> KLT updates `pixel` every frame
        tracked=False, recently   -> eligible for re-identification by
                                      descriptor match when a new detection
                                      lands near where it was last seen
        tracked=False, stale      -> pruned (see LandmarkManager.STALE_TIMEOUT)
    """
    __slots__ = ('id', 'descriptor', 'pixel', 'age', 'observations',
                 'last_seen', 'tracked')

    def __init__(self, landmark_id: int, descriptor: np.ndarray, pixel: tuple):
        self.id           = landmark_id
        self.descriptor   = descriptor    # (32,) uint8 ORB descriptor
        self.pixel        = pixel         # (u, v)
        self.age          = 1             # frames since first detected
        self.observations = 1             # times re-identified after a loss
        self.last_seen    = time.time()
        self.tracked      = True          # currently owned by KLT this frame


# ──────────────────────────────────────────────────────────────────────────────
# Landmark Manager
# ──────────────────────────────────────────────────────────────────────────────

class LandmarkManager:
    """
    Owns every Landmark. Responsibilities:

      1. mark_tracked() / mark_lost() — applied per point as KLT runs
      2. integrate_new_detections()   — for points KLT did NOT cover this
                                         frame (output of a redetect pass),
                                         either re-identify them as a
                                         returning landmark or create a new
                                         one.
      3. prune_stale()                — drop landmarks not seen for a while.

    Crucially, descriptor matching in (2) is only ever run against the
    SMALL set of currently-untracked-but-recent landmarks, not the whole
    database, and only for the SMALL set of newly detected points (not
    every tracked point every frame). Both sets are bounded by
    MIN_TRACKED_FEATURES (≈200), not by total feature count accumulated
    over time. This is what keeps the landmark count from running away.
    """

    MATCH_DISTANCE_THRESH = 64      # Hamming distance gate (ORB, 0-256 range)
    STALE_TIMEOUT         = 5.0     # seconds before a lost landmark is pruned
    REID_SEARCH_RADIUS    = 30.0    # px — only try to re-id within this range
                                     # of where the landmark was last seen

    def __init__(self):
        self.landmarks: dict[int, Landmark] = {}
        self._next_id:  int = 0
        self._matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

    # ------------------------------------------------------------------ public

    def create(self, descriptor: np.ndarray, pixel: tuple) -> int:
        lm = Landmark(self._next_id, descriptor, pixel)
        self.landmarks[self._next_id] = lm
        lm_id = self._next_id
        self._next_id += 1
        return lm_id

    def mark_tracked(self, landmark_id: int, pixel: tuple):
        """Called every frame for every landmark KLT successfully followed."""
        lm = self.landmarks.get(landmark_id)
        if lm is None:
            return
        lm.pixel     = pixel
        lm.age      += 1
        lm.tracked   = True
        lm.last_seen = time.time()

    def mark_lost(self, landmark_id: int):
        """Called when KLT drops a previously-tracked landmark."""
        lm = self.landmarks.get(landmark_id)
        if lm is not None:
            lm.tracked = False

    def integrate_new_detections(self,
                                  keypoints:   list,
                                  descriptors: np.ndarray) -> list[tuple]:
        """
        Given freshly-detected keypoints (already masked to exclude regions
        near actively-tracked landmarks), either re-identify each as a
        returning landmark or register it as new.

        Returns
        -------
        list of (landmark_id, pixel, is_new) for every input keypoint,
        so the caller can start KLT tracking on all of them going forward.
        """
        if descriptors is None or len(descriptors) == 0:
            return []

        results = []

        # Candidate pool for re-identification: landmarks NOT currently
        # tracked (i.e. KLT lost them) but not yet pruned. This pool is
        # small — bounded by how many tracks die per frame, not by total
        # landmark count — so matching stays cheap and selective.
        candidate_ids = [lid for lid, lm in self.landmarks.items()
                          if not lm.tracked]

        best_for_query = {}
        if candidate_ids:
            cand_descs = np.array(
                [self.landmarks[lid].descriptor for lid in candidate_ids],
                dtype=np.uint8)
            cand_pixels = np.array(
                [self.landmarks[lid].pixel for lid in candidate_ids],
                dtype=np.float32)

            matches = self._matcher.match(descriptors, cand_descs)
            # match.queryIdx -> index into `descriptors` (new detection)
            # match.trainIdx -> index into candidate_ids (lost landmark)
            for m in matches:
                if m.distance > self.MATCH_DISTANCE_THRESH:
                    continue
                # spatial gate: only accept if the candidate was last seen
                # near where this new detection appeared — prevents matching
                # a visually-similar-but-different corner across the frame
                kp_xy   = np.array(keypoints[m.queryIdx].pt, dtype=np.float32)
                cand_xy = cand_pixels[m.trainIdx]
                if np.linalg.norm(kp_xy - cand_xy) > self.REID_SEARCH_RADIUS:
                    continue
                prev = best_for_query.get(m.queryIdx)
                if prev is None or m.distance < prev.distance:
                    best_for_query[m.queryIdx] = m

        claimed_landmark_ids: set[int] = set()

        for i, (kp, des) in enumerate(zip(keypoints, descriptors)):
            m = best_for_query.get(i)
            if m is not None and candidate_ids[m.trainIdx] not in claimed_landmark_ids:
                lm_id = candidate_ids[m.trainIdx]
                lm = self.landmarks[lm_id]
                lm.descriptor    = des
                lm.pixel         = kp.pt
                lm.tracked       = True
                lm.observations += 1
                lm.last_seen     = time.time()
                claimed_landmark_ids.add(lm_id)
                results.append((lm_id, kp.pt, False))
            else:
                new_id = self.create(des, kp.pt)
                results.append((new_id, kp.pt, True))

        return results

    def prune_stale(self):
        now = time.time()
        stale = [lid for lid, lm in self.landmarks.items()
                 if not lm.tracked and (now - lm.last_seen) > self.STALE_TIMEOUT]
        for lid in stale:
            del self.landmarks[lid]

    def tracked_count(self) -> int:
        return sum(1 for lm in self.landmarks.values() if lm.tracked)


# ──────────────────────────────────────────────────────────────────────────────
# ROS2 Node
# ──────────────────────────────────────────────────────────────────────────────

class D455Interface(Node):
    """
    Pipeline per frame:
      1. KLT-propagate all currently-tracked landmarks (cheap, no descriptors).
      2. Landmarks KLT lost -> mark_lost() (kept around briefly for re-id).
      3. If tracked count < threshold, detect ORB features in unoccupied
         regions only, then integrate_new_detections() to either reattach
         them to a recently-lost landmark or create new ones.
      4. Visualise.

    There is exactly ONE descriptor computation per frame (only when
    redetecting), and it only covers the small set of newly detected
    points — never the full set of already-tracked landmarks. This is
    what keeps both the landmark count and the frame rate stable.
    """

    MIN_TRACKED_FEATURES = 200      # redetect when active landmarks fall below this
    EXCLUSION_RADIUS      = 15      # px — mask radius around tracked landmarks

    def __init__(self):
        super().__init__('d455_interface')

        self._bridge = CvBridge()
        self._orb    = cv2.ORB_create(nfeatures=500)
        self._lm_mgr = LandmarkManager()

        # Optical flow needs parallel arrays of points <-> landmark ids
        self._prev_gray:   np.ndarray | None = None
        self._prev_points: np.ndarray | None = None   # (N,1,2) float32
        self._prev_ids:    list = []                    # landmark id per point

        self._prev_time = time.time()

        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )

        self.create_subscription(Image, "/camera/camera/color/image_raw",
                                 self._rgb_callback, 10)
        self.create_subscription(Image,
                                 "/camera/camera/aligned_depth_to_color/image_raw",
                                 self._depth_callback, 10)
        self.create_subscription(Imu, "/camera/camera/gyro/sample",
                                 self._gyro_callback, sensor_qos)
        self.create_subscription(Imu, "/camera/camera/accel/sample",
                                 self._accel_callback, sensor_qos)

        self.get_logger().info("D455 Interface started")

    # ══════════════════════════════════════════════════════════════════ private

    def _bootstrap(self, gray: np.ndarray):
        """First frame: detect once, register every keypoint as a new landmark."""
        keypoints, descriptors = self._orb.detectAndCompute(gray, None)
        if descriptors is None or len(descriptors) == 0:
            return

        points, ids = [], []
        for kp, des in zip(keypoints, descriptors):
            lm_id = self._lm_mgr.create(des, kp.pt)
            points.append(kp.pt)
            ids.append(lm_id)

        self._prev_gray   = gray.copy()
        self._prev_points = np.array(points, dtype=np.float32).reshape(-1, 1, 2)
        self._prev_ids    = ids

    def _propagate(self, gray: np.ndarray):
        """
        Run KLT on all currently-tracked points. Updates LandmarkManager
        in place (mark_tracked / mark_lost) — no descriptor work here.

        Returns
        -------
        good_new, good_old   : arrays for visualisation
        survived_points      : (M,1,2) float32 — becomes next prev_points
        survived_ids         : list[int] — landmark ids, parallel to above
        """
        next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
            self._prev_gray, gray, self._prev_points, None)

        good_new, good_old = [], []
        survived_points, survived_ids = [], []

        for i, st in enumerate(status.flatten()):
            lm_id = self._prev_ids[i]
            if st == 0:
                self._lm_mgr.mark_lost(lm_id)
                continue

            new_px = tuple(next_pts[i].ravel())
            self._lm_mgr.mark_tracked(lm_id, new_px)

            good_new.append(next_pts[i])
            good_old.append(self._prev_points[i])
            survived_points.append(next_pts[i])
            survived_ids.append(lm_id)

        good_new = np.array(good_new, dtype=np.float32)
        good_old = np.array(good_old, dtype=np.float32)
        survived_points = (np.array(survived_points, dtype=np.float32).reshape(-1, 1, 2)
                          if survived_points else np.empty((0, 1, 2), dtype=np.float32))

        return good_new, good_old, survived_points, survived_ids

    def _build_exclusion_mask(self, gray: np.ndarray,
                               occupied_pixels: list) -> np.ndarray:
        """255 everywhere except circles around currently-tracked points."""
        mask = np.full(gray.shape, 255, dtype=np.uint8)
        for x, y in occupied_pixels:
            cv2.circle(mask, (int(x), int(y)), self.EXCLUSION_RADIUS, 0, -1)
        return mask

    def _redetect_and_integrate(self, gray: np.ndarray,
                                 occupied_pixels: list):
        """
        Detect ORB features in regions not already covered by active tracks,
        then hand them to LandmarkManager to be re-identified or created.

        Returns parallel lists (points, ids) to append to the tracking set.
        """
        mask = self._build_exclusion_mask(gray, occupied_pixels)
        keypoints, descriptors = self._orb.detectAndCompute(gray, mask)
        if descriptors is None or len(descriptors) == 0:
            return [], []

        results = self._lm_mgr.integrate_new_detections(keypoints, descriptors)
        points = [pixel for (_id, pixel, _is_new) in results]
        ids    = [_id for (_id, _pixel, _is_new) in results]
        return points, ids

    # --------------------------------------------------------------- callbacks

    def _rgb_callback(self, msg: Image):
        frame = self._bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if self._prev_gray is None:
            self._bootstrap(gray)
            return

        good_new, good_old, survived_points, survived_ids = self._propagate(gray)

        redetected = False
        if len(survived_ids) < self.MIN_TRACKED_FEATURES:
            redetected = True
            occupied = [tuple(pt.ravel()) for pt in survived_points]
            new_points, new_ids = self._redetect_and_integrate(gray, occupied)

            if new_points:
                new_points_arr = np.array(new_points, dtype=np.float32).reshape(-1, 1, 2)
                survived_points = (np.concatenate([survived_points, new_points_arr], axis=0)
                                   if survived_points.shape[0] > 0 else new_points_arr)
                survived_ids = survived_ids + new_ids

        self._prev_gray   = gray.copy()
        self._prev_points = survived_points
        self._prev_ids    = survived_ids

        self._lm_mgr.prune_stale()

        self._visualize(frame, good_new, good_old, redetected)

        # ── (Future) feed Xhat observer update here using:
        #    self._lm_mgr.landmarks  (id -> pixel, for currently-tracked ones)

    def _depth_callback(self, msg: Image):
        depth     = self._bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
        depth_vis = cv2.convertScaleAbs(depth, alpha=0.03)
        cv2.imshow("Depth", depth_vis)
        cv2.waitKey(1)

    def _gyro_callback(self, msg: Imu):
        # TODO: buffer angular velocity for observer propagation
        pass

    def _accel_callback(self, msg: Imu):
        # TODO: buffer acceleration for observer propagation
        pass

    # ------------------------------------------------------------- visualizer

    def _visualize(self, frame: np.ndarray,
                   good_new: np.ndarray, good_old: np.ndarray,
                   redetected: bool):
        vis = frame.copy()

        if good_new is not None and len(good_new) > 0:
            for new, old in zip(good_new, good_old):
                x_new, y_new = new.ravel()
                x_old, y_old = old.ravel()
                cv2.line(vis, (int(x_old), int(y_old)), (int(x_new), int(y_new)),
                         (0, 255, 0), 1)
                cv2.circle(vis, (int(x_new), int(y_new)), 3, (0, 0, 255), -1)

        now = time.time()
        fps = 1.0 / max(now - self._prev_time, 1e-6)
        self._prev_time = now

        label = "REDETECTING" if redetected else f"Tracked: {len(good_new)}"
        color = (0, 0, 255) if redetected else (0, 255, 0)
        cv2.putText(vis, label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        cv2.putText(vis, f"FPS: {fps:.1f}", (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
        cv2.putText(vis, f"Landmarks total: {len(self._lm_mgr.landmarks)}  "
                          f"active: {self._lm_mgr.tracked_count()}",
                    (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 0), 2)

        cv2.imshow("ORB Features", vis)
        cv2.waitKey(1)


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────

def main():
    rclpy.init()
    node = D455Interface()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()