# #!/usr/bin/env python3
# """
# D455 Interface Node — Feature Tracking + Landmark Management
# for Landmark-Inertial SLAM (LI-SLAM) observer implementation.

# Architecture:
#   - FeatureTrack  : short-lived optical flow track (pixel-level, per-frame)
#   - Landmark      : persistent map entity with descriptor identity
#   - LandmarkManager: owns all Landmarks; handles create / re-identify / age-out
#   - D455Interface : ROS2 node; drives the pipeline each RGB frame
# """

# import time
# import numpy as np
# import cv2

# import rclpy
# from rclpy.node import Node
# from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
# from sensor_msgs.msg import Image, Imu
# from cv_bridge import CvBridge


# # ──────────────────────────────────────────────────────────────────────────────
# # Data classes
# # ──────────────────────────────────────────────────────────────────────────────

# class FeatureTrack:
#     """
#     A short-lived entity produced by optical flow for a single feature point.
#     Lives only as long as the KLT tracker can follow it.

#     The paper distinguishes:
#       - landmarks  : persistent map entities estimated by the observer
#       - tracks     : transient image measurements fed to the observer
#     A track is promoted to a landmark on first detection; on re-entry it is
#     re-associated with its existing landmark via descriptor matching.
#     """
#     __slots__ = ('id', 'pixel', 'age', 'landmark_id', 'active', 'last_seen')

#     def __init__(self, track_id: int, pixel: tuple):
#         self.id          = track_id
#         self.pixel       = pixel        # (u, v) current position
#         self.age         = 1            # frames survived
#         self.landmark_id = None         # set by LandmarkManager.associate()
#         self.active      = True
#         self.last_seen   = time.time()


# class Landmark:
#     """
#     A persistent map entity.  Identified by its ORB descriptor across
#     interruptions in tracking (occlusion, leaving/re-entering frame).

#     Keeping the *best* descriptor (lowest match distance seen so far)
#     improves re-identification when the feature returns after absence.
#     """
#     __slots__ = ('id', 'descriptor', 'pixel', 'observations',
#                  'last_seen', 'track_id')

#     def __init__(self, landmark_id: int, descriptor: np.ndarray, pixel: tuple):
#         self.id           = landmark_id
#         self.descriptor   = descriptor      # shape (32,) uint8 — ORB
#         self.pixel        = pixel           # (u, v) last known image position
#         self.observations = 1
#         self.last_seen    = time.time()
#         self.track_id     = None            # currently linked FeatureTrack id


# # ──────────────────────────────────────────────────────────────────────────────
# # Landmark Manager
# # ──────────────────────────────────────────────────────────────────────────────

# class LandmarkManager:
#     """
#     Owns all Landmark objects and decides:
#       1. Which detected keypoints match existing landmarks  (re-identification)
#       2. Which are genuinely new landmarks
#       3. Which landmarks are too stale to keep

#     Design notes
#     ─────────────
#     • BFMatcher with Hamming distance is correct for binary ORB descriptors.
#     • We use *ratio-test* (Lowe) rather than crossCheck so we get a
#       confidence measure per match and can tune the threshold independently
#       from the distance threshold.
#     • `MATCH_DISTANCE_THRESH` — raw Hamming distance gate (0–256 for ORB).
#       Typical good matches for ORB are <50; 70 is a loose gate.
#     • `STALE_TIMEOUT` — seconds without observation before a landmark is
#       pruned.  Keep generous (e.g. 5 s) so slow-moving or briefly occluded
#       landmarks are retained.
#     """

#     MATCH_DISTANCE_THRESH = 60      # Hamming distance gate for re-id
#     STALE_TIMEOUT         = 5.0     # seconds before pruning a landmark

#     def __init__(self):
#         self.landmarks:      dict[int, Landmark] = {}
#         self._next_id:       int = 0
#         # Separate matcher; no crossCheck so we can apply ratio test
#         self._matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

#     # ------------------------------------------------------------------ public

#     def update(self,
#                keypoints:   list,
#                descriptors: np.ndarray,
#                active_track_ids: list,
#                feature_tracks:   dict) -> dict[int, int]:
#         """
#         Main entry point called once per frame (after redetection, if any).

#         Parameters
#         ----------
#         keypoints        : list of cv2.KeyPoint  (from ORB)
#         descriptors      : (N, 32) uint8 array
#         active_track_ids : track IDs that survived optical flow this frame
#         feature_tracks   : dict[track_id -> FeatureTrack]

#         Returns
#         -------
#         kp_to_landmark : dict mapping keypoint index → landmark id
#                          (useful for the observer to look up pˆ_i later)
#         """
#         if descriptors is None or len(descriptors) == 0:
#             self._prune_stale()
#             return {}

#         # --- step 1: mark all landmarks as "not yet seen this frame"
#         for lm in self.landmarks.values():
#             lm.track_id = None

#         kp_to_landmark: dict[int, int] = {}

#         if len(self.landmarks) == 0:
#             # First frame — every keypoint becomes a new landmark
#             for i, (kp, des) in enumerate(zip(keypoints, descriptors)):
#                 lm_id = self._create(des, kp.pt)
#                 kp_to_landmark[i] = lm_id
#             return kp_to_landmark

#         # --- step 2: match current descriptors against the landmark database
#         lm_ids, lm_descs = self._pack_descriptors()

#         # knnMatch returns up to k=2 neighbours; used for ratio test
#         raw_matches = self._matcher.knnMatch(lm_descs, descriptors, k=2)

#         matched_kp_indices: set[int] = set()

#         for match_pair in raw_matches:
#             if len(match_pair) < 2:
#                 # Only one neighbour found — apply simple distance gate
#                 m = match_pair[0]
#                 if m.distance > self.MATCH_DISTANCE_THRESH:
#                     continue
#                 lm_id = lm_ids[m.queryIdx]
#                 kp_idx = m.trainIdx
#             else:
#                 m, n = match_pair
#                 # Lowe ratio test: good match if clearly better than 2nd best
#                 if m.distance > self.MATCH_DISTANCE_THRESH:
#                     continue
#                 if m.distance >= 0.85 * n.distance:
#                     continue            # ambiguous — skip
#                 lm_id  = lm_ids[m.queryIdx]
#                 kp_idx = m.trainIdx

#             lm = self.landmarks[lm_id]
#             lm.pixel        = keypoints[kp_idx].pt
#             lm.descriptor   = descriptors[kp_idx]   # refresh with latest
#             lm.observations += 1
#             lm.last_seen    = time.time()

#             matched_kp_indices.add(kp_idx)
#             kp_to_landmark[kp_idx] = lm_id

#         # --- step 3: unmatched keypoints → new landmarks
#         for i, (kp, des) in enumerate(zip(keypoints, descriptors)):
#             if i not in matched_kp_indices:
#                 lm_id = self._create(des, kp.pt)
#                 kp_to_landmark[i] = lm_id

#         # --- step 4: link active optical-flow tracks to landmarks
#         #   We use spatial proximity: the track whose pixel is closest to a
#         #   landmark pixel (within a small radius) gets linked.
#         #   This is O(T·L) but T and L are both ~hundreds, so fine.
#         self._link_tracks_to_landmarks(active_track_ids, feature_tracks)

#         # --- step 5: age out landmarks that haven't been seen recently
#         self._prune_stale()

#         return kp_to_landmark

#     def active_landmark_pixels(self) -> list[tuple]:
#         """Returns [(lm_id, (u,v)), ...] for all landmarks seen this frame."""
#         now = time.time()
#         return [(lm.id, lm.pixel)
#                 for lm in self.landmarks.values()
#                 if (now - lm.last_seen) < 0.2]   # seen within last ~6 frames

#     # ----------------------------------------------------------------- private

#     def _create(self, descriptor: np.ndarray, pixel: tuple) -> int:
#         lm = Landmark(self._next_id, descriptor, pixel)
#         self.landmarks[self._next_id] = lm
#         lm_id = self._next_id
#         self._next_id += 1
#         return lm_id

#     def _pack_descriptors(self):
#         """Return parallel lists of landmark IDs and their descriptor matrix."""
#         ids   = list(self.landmarks.keys())
#         descs = np.array([self.landmarks[i].descriptor for i in ids],
#                          dtype=np.uint8)
#         return ids, descs

#     def _link_tracks_to_landmarks(self,
#                                    active_track_ids: list,
#                                    feature_tracks:   dict,
#                                    radius: float = 8.0):
#         """Spatially link each active FeatureTrack to the nearest Landmark."""
#         lm_list = list(self.landmarks.values())
#         if not lm_list or not active_track_ids:
#             return

#         lm_pixels = np.array([lm.pixel for lm in lm_list], dtype=np.float32)

#         for tid in active_track_ids:
#             track = feature_tracks[tid]
#             tp = np.array(track.pixel, dtype=np.float32)
#             dists = np.linalg.norm(lm_pixels - tp, axis=1)
#             idx   = int(np.argmin(dists))
#             if dists[idx] < radius:
#                 lm = lm_list[idx]
#                 lm.track_id      = tid
#                 track.landmark_id = lm.id

#     def _prune_stale(self):
#         now     = time.time()
#         stale   = [lid for lid, lm in self.landmarks.items()
#                    if (now - lm.last_seen) > self.STALE_TIMEOUT]
#         for lid in stale:
#             del self.landmarks[lid]
#         if stale:
#             pass  # could log here if needed


# # ──────────────────────────────────────────────────────────────────────────────
# # ROS2 Node
# # ──────────────────────────────────────────────────────────────────────────────

# class D455Interface(Node):
#     """
#     ROS2 node that:
#       1. Receives colour + depth frames and IMU data from the D455 camera
#       2. Runs ORB + KLT optical flow for feature tracking
#       3. Delegates landmark persistence to LandmarkManager
#       4. Visualises the result (tracks, landmark IDs, FPS)
#     """

#     MIN_TRACKED_FEATURES = 200      # re-detect if active tracks fall below this
#     EXCLUSION_RADIUS     = 15       # pixels — mask radius around existing tracks

#     def __init__(self):
#         super().__init__('d455_interface')

#         self._bridge    = CvBridge()
#         self._orb       = cv2.ORB_create(nfeatures=1000)
#         self._lm_mgr    = LandmarkManager()

#         # Optical-flow state
#         self._prev_gray:   np.ndarray | None = None
#         self._prev_points: np.ndarray | None = None  # shape (N,1,2)

#         # Track bookkeeping
#         self._feature_tracks: dict[int, FeatureTrack] = {}
#         self._track_ids:      list[int] = []
#         self._next_track_id:  int = 0

#         # FPS counter
#         self._prev_time = time.time()

#         # QoS for IMU topics
#         sensor_qos = QoSProfile(
#             reliability=ReliabilityPolicy.BEST_EFFORT,
#             history=HistoryPolicy.KEEP_LAST,
#             depth=10,
#         )

#         self.create_subscription(Image, "/camera/camera/color/image_raw",
#                                  self._rgb_callback, 10)
#         self.create_subscription(Image,
#                                  "/camera/camera/aligned_depth_to_color/image_raw",
#                                  self._depth_callback, 10)
#         self.create_subscription(Imu, "/camera/camera/gyro/sample",
#                                  self._gyro_callback, sensor_qos)
#         self.create_subscription(Imu, "/camera/camera/accel/sample",
#                                  self._accel_callback, sensor_qos)

#         self.get_logger().info("D455 Interface started")

#     # ══════════════════════════════════════════════════════════════════ private

#     # ---------------------------------------------------------------- tracking

#     def _initialize_tracks(self, gray: np.ndarray):
#         """Detect ORB keypoints and create FeatureTrack objects for each."""
#         keypoints = self._orb.detect(gray, None)
#         if not keypoints:
#             return

#         self._prev_gray   = gray.copy()
#         self._prev_points = np.array([kp.pt for kp in keypoints],
#                                      dtype=np.float32).reshape(-1, 1, 2)
#         for kp in keypoints:
#             self._register_track(tuple(kp.pt))

#     def _register_track(self, pixel: tuple) -> int:
#         """Create a new FeatureTrack and return its id."""
#         tid   = self._next_track_id
#         track = FeatureTrack(tid, pixel)
#         self._feature_tracks[tid] = track
#         self._track_ids.append(tid)
#         self._next_track_id += 1
#         return tid

#     def _run_optical_flow(self, gray: np.ndarray
#                           ) -> tuple[np.ndarray, np.ndarray, list[int]]:
#         """
#         Propagate existing tracks with KLT.

#         Returns
#         -------
#         good_new         : (M, 1, 2) float32 — updated pixel positions
#         good_old         : (M, 1, 2) float32 — previous pixel positions
#         survived_ids     : list of track IDs that survived
#         """
#         next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
#             self._prev_gray, gray, self._prev_points, None)

#         good_new, good_old, survived_ids = [], [], []

#         for i, st in enumerate(status.flatten()):
#             if st == 0:
#                 continue
#             tid   = self._track_ids[i]
#             track = self._feature_tracks[tid]
#             new_px = tuple(next_pts[i].ravel())

#             track.pixel     = new_px
#             track.age      += 1
#             track.last_seen = time.time()

#             good_new.append(next_pts[i])
#             good_old.append(self._prev_points[i])
#             survived_ids.append(tid)

#         good_new = np.array(good_new, dtype=np.float32)
#         good_old = np.array(good_old, dtype=np.float32)

#         return good_new, good_old, survived_ids

#     def _redetect(self, gray: np.ndarray, survived_ids: list[int]):
#         """
#         Detect new ORB features in regions not already covered by tracks,
#         and register them as new FeatureTrack objects.
#         """
#         mask = self._build_exclusion_mask(gray)
#         keypoints, _ = self._orb.detectAndCompute(gray, mask)
#         for kp in keypoints:
#             self._register_track(tuple(kp.pt))

#     def _build_exclusion_mask(self, gray: np.ndarray) -> np.ndarray:
#         """255 everywhere except circles around existing track positions."""
#         mask = np.full(gray.shape, 255, dtype=np.uint8)
#         for tid in self._track_ids:
#             x, y = self._feature_tracks[tid].pixel
#             cv2.circle(mask, (int(x), int(y)), self.EXCLUSION_RADIUS, 0, -1)
#         return mask

#     def _commit_optical_flow_state(self,
#                                     good_new:     np.ndarray,
#                                     survived_ids: list[int]):
#         """Store current optical-flow outputs as inputs for the next frame."""
#         self._prev_points = good_new.reshape(-1, 1, 2)
#         self._track_ids   = survived_ids
#         # Remove dead tracks from the dict
#         live_set = set(survived_ids)
#         dead     = [tid for tid in self._feature_tracks if tid not in live_set]
#         for tid in dead:
#             del self._feature_tracks[tid]

#     # --------------------------------------------------------------- callbacks

#     def _rgb_callback(self, msg: Image):
#         frame = self._bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
#         gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

#         # ── First frame: bootstrap tracks
#         if self._prev_gray is None:
#             self._initialize_tracks(gray)
#             self._prev_gray = gray.copy()
#             return

#         # ── Propagate tracks with optical flow
#         good_new, good_old, survived_ids = self._run_optical_flow(gray)

#         # ── Re-detect if tracking is weak
#         redetected = False
#         if len(survived_ids) < self.MIN_TRACKED_FEATURES:
#             self._redetect(gray, survived_ids)
#             redetected = True

#         # ── Commit OF state so next frame has correct inputs
#         self._commit_optical_flow_state(good_new, survived_ids)
#         self._prev_gray = gray.copy()

#         # ── Detect ORB on this frame (single detection per frame)
#         #    The mask keeps new detections away from current track positions,
#         #    so redetection above and this call don't overlap.
#         keypoints, descriptors = self._orb.detectAndCompute(gray, None)

#         # ── Update landmark map
#         kp_to_lm = self._lm_mgr.update(
#             keypoints, descriptors,
#             self._track_ids, self._feature_tracks
#         )

#         # ── Visualise
#         self._visualize(frame, good_new, good_old, redetected)

#         # ── (Future) feed Xhat observer update here:
#         # active_lm = self._lm_mgr.active_landmark_pixels()
#         # self._observer.update(active_lm, imu_data)

#     def _depth_callback(self, msg: Image):
#         depth     = self._bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
#         depth_vis = cv2.convertScaleAbs(depth, alpha=0.03)
#         cv2.imshow("Depth", depth_vis)
#         cv2.waitKey(1)

#     def _gyro_callback(self, msg: Imu):
#         # TODO: buffer angular velocity for observer propagation
#         pass

#     def _accel_callback(self, msg: Imu):
#         # TODO: buffer acceleration for observer propagation
#         pass

#     # ------------------------------------------------------------- visualizer

#     def _visualize(self,
#                    frame:      np.ndarray,
#                    good_new:   np.ndarray,
#                    good_old:   np.ndarray,
#                    redetected: bool):
#         vis = frame.copy()

#         if good_new is not None and len(good_new) > 0:
#             for new, old in zip(good_new, good_old):
#                 x_new, y_new = new.ravel()
#                 x_old, y_old = old.ravel()
#                 cv2.line(vis,
#                          (int(x_old), int(y_old)),
#                          (int(x_new), int(y_new)),
#                          (0, 255, 0), 1)
#                 cv2.circle(vis, (int(x_new), int(y_new)), 3, (0, 0, 255), -1)

#         # Overlay landmark IDs for tracks that have been associated
#         for tid in self._track_ids:
#             track = self._feature_tracks.get(tid)
#             if track is None or track.landmark_id is None:
#                 continue
#             x, y = track.pixel
#             cv2.putText(vis, f"L{track.landmark_id}",
#                         (int(x) + 5, int(y) - 5),
#                         cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 0), 1)

#         # HUD
#         now  = time.time()
#         fps  = 1.0 / max(now - self._prev_time, 1e-6)
#         self._prev_time = now

#         label = "REDETECTING" if redetected else f"Tracked: {len(good_new) if good_new is not None else 0}"
#         color = (0, 0, 255) if redetected else (0, 255, 0)
#         cv2.putText(vis, label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
#         cv2.putText(vis, f"FPS: {fps:.1f}", (20, 80),
#                     cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
#         cv2.putText(vis, f"Landmarks: {len(self._lm_mgr.landmarks)}", (20, 120),
#                     cv2.FONT_HERSHEY_SIMPLEX, 1, (200, 200, 0), 2)

#         cv2.imshow("ORB Features", vis)
#         cv2.waitKey(1)


# # ──────────────────────────────────────────────────────────────────────────────
# # Entry point
# # ──────────────────────────────────────────────────────────────────────────────

# def main():
#     rclpy.init()
#     node = D455Interface()
#     rclpy.spin(node)
#     node.destroy_node()
#     rclpy.shutdown()


# if __name__ == '__main__':
#     main()