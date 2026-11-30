# li_slam fixes (Nov 2026)

Every change is marked `FIX (Nov 2026)` / `FIX:` in the code. `li_slam_old/` and `observer_v0.py` are untouched.
`CHANGES.diff` is the full diff against the version you sent.

## Bugs found (ranked by impact)

| # | Where | Bug | Effect |
|---|---|---|---|
| 1 | `observer/observer.py` `_apply_correction` | `e3 = [0,0,+1]` hard-coded, but gravity is `[0,0,-9.81]` (z-up). The paper's e3 is the direction gravity points. | Attitude pulled to the upside-down equilibrium: **~172° in simulation** (same bug as old observer_v2) |
| 2 | `observer/propagator.py` | IMU timeline rebuilt inside each frame: the gap between frames is never integrated, and every gyro sample before the first accel sample of the frame is dropped (accel ~63 Hz) | Large loss of rotation: **IMU-only attitude error 32° after 7 s** (0.6° after the fix) |
| 3 | `d455_interface_node.py` | Single-threaded executor + IMU QoS depth 10, while the image callback does ORB, matching, 2× imshow, per-landmark CSV logging | IMU messages dropped while the image callback runs (to be confirmed with your logs) |
| 4 | `observer.py` | No outlier rejection; one depth pixel at a KLT corner (object edges mix foreground and background depth) | 2 % outliers → 2.5° attitude, 0.27 m/s velocity error in simulation |
| 5 | node | Depth not matched to the RGB frame by stamp; when no new depth arrives, last frame's 3D positions are re-sent | stale `y_i` |
| 6 | node / observer | camera frame assumed = IMU frame (no extrinsic) | lever arm ignored; any rotation offset biases the correction |
| 7 | observer | landmarks not seen this frame do not get the `Ω×p_i` rotation; map entries never removed | jump when a landmark is re-identified; map grows forever |
| 8 | node | `MIN_TRACKED_FEATURES=400` with ORB `nfeatures=500` | redetection (ORB + BF matching against all dormant landmarks) almost every frame |
| 9 | `mydata_logger.py` | logs every landmark incl. dormant ones every frame, line-buffered | slow callback |

## Fixes

1. `e3 = gravity / |gravity|` in the correction (consistent with `final_code/observer.py`).
2. Propagator keeps one continuous IMU timeline across frames (latest gyro/accel/time), integrates (ZOH) up to the frame time; counts gaps > 0.1 s and out-of-order samples; warns if the camera was not still during initialisation.
3. `MultiThreadedExecutor`, separate callback groups for IMU and camera; IMU QoS depth 500.
4. Outlier gate: a landmark is skipped this frame if `|r_i| > max(0.3 m, 3 × median |r|)`. The median term means a large state error is never gated away (tested: recovers from a 170° roll error exactly like the ungated observer).
5. Depth from the frame whose stamp is within 20 ms of the RGB frame; otherwise no measurements this frame. Depth = median of a 5×5 patch, ≥60 % valid, spread ≤ 5 %, range 0.3–4.5 m. KLT forward–backward check (< 1.5 px) + border check.
6. Camera→IMU extrinsic looked up from TF (`color_optical_frame → <gyro msg frame_id>`); logged to `d455_logs/extrinsic_cam_to_imu.txt`. Falls back to identity (with a warning) only if TF never arrives.
7. Unseen landmarks get the rotation term; observer map pruned together with the landmark manager.
8. `min_tracked` default 200 (parameter).
9. Logger: tracked landmarks only, normal buffering. Diagnostics npz now also has attitude `R`, rejected count, IMU gap counters; saved every 300 frames.

## Simulation check (your real `Observer`/`Propagator`/`IMUBuffer`, simulated D455: gyro 200 Hz, accel 63 Hz, camera 30 Hz, 40 s)

| configuration | att. error 30–40 s (deg) | body vel. error 30–40 s (m/s) |
|---|---|---|
| original, IMU only | 126.9 | 255.7 |
| original, 60 landmarks | 171.6 | 10.0 |
| e3 fix only | 8.2 | 0.58 |
| IMU-timeline fix only | 179.5 | 10.1 |
| both fixes, 60 / 300 landmarks | 0.52 / 0.50 | 0.029 / 0.023 |
| both + gate, 10 % outliers | 0.52 | 0.030 |

The remaining ~0.5° comes from the injected accelerometer bias (tilt and horizontal accel bias cannot be separated at start-up). The node itself (ROS parts) could only be compile-checked here; it has not been run.

## Parameters

```
ros2 run li_slam d455_interface --ros-args \
  -p gains:="[2.0, 2.0, 1.0, 4.0]" -p outlier_gate_m:=0.3 -p max_landmarks:=0 \
  -p min_tracked:=200 -p orb_features:=500 -p depth_max_dt:=0.02 \
  -p show_windows:=false -p log_dir:=d455_logs -p imu_frame:="" -p cam_to_imu_fallback:=identity
```
`outlier_gate_m:=0` gives the paper-form correction. `show_windows:=true` brings back the OpenCV windows (may misbehave with the multithreaded executor; leave off first).

## Tools (`tools/`, no ROS needed)

* `d455_bag_check.py <bag>`: sensor sanity check of a recorded bag → JSON
* `summarize_run.py d455_logs --tag <name>`: one-run summary (IMU, front-end, observer, return-to-start drift) → JSON + PNG

---

# Round 2 (after the first hardware runs, Nov 2026)

## What the first runs showed
* Replay: `closest depth dt = -10.7 s`, ~2 active landmarks/frame, map stuck at 416 → **depth callback starved**: colour and depth shared one mutually-exclusive callback group and the (slow) colour callback was always ready first. The vision correction effectively never ran.
* Live: frame dt 0.3–5 s, IMU gaps 0.1–2.2 s → the colour callback took far longer than 33 ms and everything queued behind it.
* My round-1 multithreading made `IMUBuffer` unsafe (no lock). Double `rclpy.shutdown()` on Ctrl-C.
* (Not a bug) roll ≈ −90° at start is correct: the body frame is the optical frame (z forward, y down), so a level camera has roll −90° in ZYX angles.

## Changes
1. **`pipeline.py` (new)**: the whole per-frame pipeline without ROS. Live node and offline runner both call it.
2. **Node rewritten as a thin wrapper**: colour+depth via `message_filters.ApproximateTimeSynchronizer` (slop 20 ms); callbacks only store; a worker thread processes the newest pair and counts skipped ones; waits briefly for IMU to reach the frame time; status line every 5 s; guarded shutdown.
3. **`tools/run_bag_offline.py` (new)**: processes every frame of a bag in timestamp order (deterministic, CPU-speed independent), extrinsic from the bag's `/tf_static`, writes the same logs + `timing.csv`.
4. `IMUBuffer` lock; buffer 5 s.
5. `LandmarkManager` uses frame time (not wall clock) for staleness; depth update vectorised (21 → 11 ms/frame).
6. `so3_exp`: Rodrigues instead of `scipy.linalg.expm` (identical to 2e-15, much faster).
7. Observer: `rejected` now counts only gated outliers (it also counted the `max_landmarks` cut); console line every 30 frames; optional attitude-gain sub-step rule (off: tested, no effect).
8. `summarize_run.py` reports per-stage timing.

## Synthetic end-to-end test (rendered textured wall+floor, 640x480 @30 Hz, aligned depth with noise, gyro 200 Hz / accel 100 Hz with the biases measured on your D455, your real /tf_static; 25 s, 3.1 m path)

| run | reduced attitude err mean / max (deg) | APE yaw+trans RMSE | median frame time |
|---|---|---|---|
| offline runner, all landmarks | 0.10 / 0.34 | 3 mm | 24 ms |
| offline, max_landmarks 80 | 0.12 / 0.42 | 3 mm | ~22 ms |
| **live node** (ROS stubbed), fed in real time | 0.10 / 0.37 | 3 mm | 30 ms, 17 % of frames skipped, 0 IMU gaps |

Synthetic data has no motion blur, exposure changes, IR-pattern depth artefacts or rolling shutter, so real numbers will be worse; it shows the plumbing and the maths are right.

---

# Round 3 (after the first good static runs)

* Static results: offline (bag, 1280x720) end drift 2.5 mm / 35 s, yaw change 0.08 deg; live (640x480) 13.5 mm / 24 s, yaw change 0.58 deg, with the drift growing steadily along x.
* The live drift is explained by a gyro-bias error about the vertical axis (body -y). The correction Omega = kR e3 x S has no vertical component, so yaw is never corrected (unobservable symmetry): the yaw error and the map rotate together, residuals stay ~3 mm, and with landmarks ~1.5 m away 0.58 deg gives ~15 mm of position shift. The gyro-y bias in the live start window differed from the bag's by ~5e-4 rad/s ≈ 0.024 deg/s, about the observed yaw rate.
* Changes: stationary init window 3 s (was ~1 s), and it restarts if the camera moves (`init_seconds` param / `--init-seconds`); Omega diagnostic now reports the largest value within each frame; no RViz publish after Ctrl-C.

---

# Round 4: live real-time visualisation

* `li_slam/live_viz.py` (new): TF world->li_slam_body and world->camera_link (whole RealSense tree follows the estimate), `/li_slam/odom` (body-frame twist), `/li_slam/path`, `/li_slam/map` (PointCloud2, every 5th frame), `/li_slam/markers` (active landmarks, velocity arrow 1 m/s = 1 m, HUD text), `/li_slam/tracks_image` (camera + tracked features; green = used, orange = tracked without valid depth; only rendered when someone subscribes).
* `launch/li_slam_live.launch.py` + `rviz/li_slam_live.rviz`: camera + observer + RViz in one command; `camera:=false use_sim_time:=true` for bag replay.
* Depth statistics via one sort instead of nanmedian/nanpercentile: depth stage 11 -> 1 ms (synthetic), accuracy identical.
* Live defaults: `stale_timeout` 10 s (map stays bounded; the loop run reached ~8000 map points with 60 s), `log_landmarks` false.
* Checked with the stubbed-ROS harness on the synthetic bag in real time: 757/758 frames processed, 0 IMU gaps, attitude 0.10 deg mean, APE 3 mm; all topics published with the expected content.
