#!/usr/bin/env python3
"""
Run the li_slam pipeline on a recorded ROS 2 bag, offline and deterministic.

    python3 tools/run_bag_offline.py <bag_dir> --out ~/li_slam_runs/<name> [options]
    python3 tools/summarize_run.py ~/li_slam_runs/<name> --tag <name>

* Needs: pip install rosbags  (+ numpy, opencv, which you already have); no ROS
  executor is involved, but the li_slam package must be importable: run it from
  the package root (the folder containing li_slam/ and tools/) or after sourcing
  the workspace.
* EVERY colour frame is processed (or every --every N-th), each one only after
  all IMU samples up to its timestamp have been fed, so results do not depend on
  CPU speed. timing.csv says how long each stage took -> whether live is feasible.
* Colour/depth are paired by header stamp (|dt| <= --depth-max-dt).
* Camera->IMU extrinsic is composed from the bag's /tf_static
  (colour optical frame -> frame_id of the gyro messages).
"""
import argparse, os, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))           # package root -> import li_slam
from li_slam.pipeline import SlamPipeline      # noqa: E402

from rosbags.highlevel import AnyReader         # noqa: E402
from rosbags.typesys import Stores, get_typestore   # noqa: E402

GYRO, ACCEL = '/camera/camera/gyro/sample', '/camera/camera/accel/sample'
COLOR, DEPTH = '/camera/camera/color/image_raw', '/camera/camera/aligned_depth_to_color/image_raw'
INFO = '/camera/camera/color/camera_info'


def stamp(h):
    return h.stamp.sec + h.stamp.nanosec * 1e-9


def quat_to_R(x, y, z, w):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class StaticTF:
    """Tiny /tf_static tree: pose of every frame in its root."""
    def __init__(self):
        self.parent = {}        # child -> (parent, T_parent_child 4x4)

    def add(self, msg):
        for tr in msg.transforms:
            T = np.eye(4)
            q, p = tr.transform.rotation, tr.transform.translation
            T[:3, :3] = quat_to_R(q.x, q.y, q.z, q.w)
            T[:3, 3] = [p.x, p.y, p.z]
            self.parent[tr.child_frame_id] = (tr.header.frame_id, T)

    def to_root(self, f):
        T = np.eye(4)
        while f in self.parent:
            par, Tpc = self.parent[f]
            T = Tpc @ T
            f = par
        return f, T

    def lookup(self, target, source):
        """T_target_source: p_target = R p_source + t."""
        r1, Tt = self.to_root(target)
        r2, Ts = self.to_root(source)
        if r1 != r2:
            return None
        return np.linalg.inv(Tt) @ Ts


def decode_image(m):
    if m.encoding in ('rgb8', 'bgr8'):
        a = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.step)[:, :m.width * 3]
        a = a.reshape(m.height, m.width, 3)
        return a[:, :, ::-1].copy() if m.encoding == 'rgb8' else a.copy()     # -> BGR
    if m.encoding in ('mono8',):
        return np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.step)[:, :m.width].copy()
    raise ValueError(f'unsupported colour encoding {m.encoding}')


def decode_depth(m):
    if m.encoding in ('16UC1', 'mono16'):
        return np.frombuffer(bytes(m.data), np.uint16).reshape(m.height, m.step // 2)[:, :m.width].copy()
    if m.encoding == '32FC1':
        z = np.frombuffer(bytes(m.data), np.float32).reshape(m.height, m.step // 4)[:, :m.width]
        return (np.nan_to_num(z) * 1000.0).astype(np.uint16)
    raise ValueError(f'unsupported depth encoding {m.encoding}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('bag'); ap.add_argument('--out', required=True)
    ap.add_argument('--every', type=int, default=1, help='process every N-th colour frame')
    ap.add_argument('--max-seconds', type=float, default=None)
    ap.add_argument('--depth-max-dt', type=float, default=0.02)
    ap.add_argument('--gains', type=float, nargs=4, default=[2.0, 2.0, 1.0, 4.0], metavar=('kR', 'kv', 'kx', 'kp'))
    ap.add_argument('--outlier-gate', type=float, default=0.3, help='m; <=0 disables (paper form)')
    ap.add_argument('--max-landmarks', type=int, default=0)
    ap.add_argument('--min-tracked', type=int, default=200)
    ap.add_argument('--orb-features', type=int, default=500)
    ap.add_argument('--identity-extrinsic', action='store_true', help='ignore TF, use identity (for comparison)')
    ap.add_argument('--attitude-substep-rule', action='store_true', help='also size sub-steps by kR*sum|p_i-x|')
    ap.add_argument('--stale-timeout', type=float, default=60.0, help='s a lost landmark is kept')
    ap.add_argument('--init-seconds', type=float, default=3.0, help='stationary init window (s)')
    ap.add_argument('--no-landmark-log', action='store_true', help='skip landmarks.csv (big)')
    a = ap.parse_args()

    pipe = SlamPipeline(log_dir=os.path.expanduser(a.out), min_tracked=a.min_tracked, orb_features=a.orb_features,
                        gains=a.gains, outlier_gate_m=(a.outlier_gate if a.outlier_gate > 0 else None),
                        max_landmarks=(a.max_landmarks or None), log_landmarks=not a.no_landmark_log,
                        stale_timeout=a.stale_timeout)
    pipe.observer.attitude_substep_rule = a.attitude_substep_rule
    pipe.observer.propagator.init_seconds = a.init_seconds
    tf = StaticTF()
    imu_frame = None
    last_imu_t = -np.inf
    pending_color = []             # (t, image)   waiting for depth + IMU
    depths = []                    # (t, depth)
    n_color = n_done = n_nodepth = 0
    t_first = None
    wall0 = time.time()

    def try_process(final=False):
        nonlocal n_done, n_nodepth
        while pending_color:
            tc, img = pending_color[0]
            if not final and last_imu_t < tc:
                return                                   # wait until IMU has passed this frame
            d = min(depths, key=lambda x: abs(x[0] - tc)) if depths else None
            if d is None or abs(d[0] - tc) > a.depth_max_dt:
                if not final and (not depths or depths[-1][0] < tc):
                    return                               # its depth may still come
                depth = None; n_nodepth += 1
            else:
                depth = d[1]
            pending_color.pop(0)
            if pipe.R_bc is None and imu_frame is not None and not a.identity_extrinsic:
                T = tf.lookup(imu_frame, color_frame[0])
                if T is not None:
                    pipe.set_extrinsic(T[:3, :3], T[:3, 3])
                    ang = np.degrees(np.arccos(np.clip((np.trace(T[:3, :3]) - 1) / 2, -1, 1)))
                    print(f'[extrinsic] {color_frame[0]} -> {imu_frame}: rotation {ang:.2f} deg, '
                          f't = {np.round(T[:3, 3], 4)} m')
            if pipe.R_bc is None and a.identity_extrinsic:
                pipe.set_extrinsic(np.eye(3), np.zeros(3)); print('[extrinsic] IDENTITY (forced)')
            pipe.process_frame(tc, img, depth)
            n_done += 1
            # drop depth frames that can no longer match
            while depths and depths[0][0] < tc - 1.0:
                depths.pop(0)

    color_frame = [None]
    ts = get_typestore(Stores.ROS2_JAZZY)
    with AnyReader([Path(os.path.expanduser(a.bag))], default_typestore=ts) as rd:
        conns = [c for c in rd.connections if c.topic in (GYRO, ACCEL, COLOR, DEPTH, INFO, '/tf_static')]
        for c, _trx, raw in rd.messages(connections=conns):
            m = rd.deserialize(raw, c.msgtype)
            if c.topic == '/tf_static':
                tf.add(m); continue
            t = stamp(m.header)
            if t_first is None:
                t_first = t
            if a.max_seconds is not None and t - t_first > a.max_seconds:
                break
            if c.topic == GYRO:
                imu_frame = imu_frame or m.header.frame_id
                v = m.angular_velocity; pipe.add_gyro(t, np.array([v.x, v.y, v.z]))
                last_imu_t = max(last_imu_t, t)
            elif c.topic == ACCEL:
                v = m.linear_acceleration; pipe.add_accel(t, np.array([v.x, v.y, v.z]))
            elif c.topic == INFO and pipe.intrinsics is None:
                pipe.set_intrinsics(m.k[0], m.k[4], m.k[2], m.k[5])
                print(f'[intrinsics] fx={m.k[0]:.1f} fy={m.k[4]:.1f} cx={m.k[2]:.1f} cy={m.k[5]:.1f} '
                      f'({m.width}x{m.height})')
            elif c.topic == DEPTH:
                depths.append((t, decode_depth(m)))
                if len(depths) > 60:
                    depths.pop(0)
            elif c.topic == COLOR:
                color_frame[0] = m.header.frame_id
                n_color += 1
                if (n_color - 1) % a.every == 0:
                    pending_color.append((t, decode_image(m)))
            try_process()
        try_process(final=True)
    pipe.close()
    wall = time.time() - wall0
    import pandas as pd
    T = pd.read_csv(os.path.join(os.path.expanduser(a.out), 'timing.csv'))
    print(f'\nprocessed {n_done} of {n_color} colour frames ({n_nodepth} without matching depth) in {wall:.1f} s wall')
    print('per-frame time, median / p90 (ms):')
    for col in ['convert_ms', 'klt_ms', 'redetect_ms', 'depth_ms', 'observer_ms', 'log_ms', 'total_ms']:
        print(f'  {col:12s} {T[col].median():7.1f} / {T[col].quantile(0.9):7.1f}')
    print(f'live 30 fps needs total < 33 ms; median active landmarks per frame: {T.n_active.median():.0f}')
    print(f'propagator: IMU gaps > 0.1 s: {pipe.observer.propagator.n_large_gaps}, '
          f'out-of-order: {pipe.observer.propagator.n_out_of_order}')


if __name__ == '__main__':
    main()
