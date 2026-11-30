#!/usr/bin/env python3
"""
D455 bag sanity check  (no ROS install needed:  pip install rosbags numpy)

    python3 d455_bag_check.py <bag_dir> [--still 3.0] [--out bag_check.json]

Reads a ROS 2 bag recorded from realsense2_camera and reports everything the observer
silently depends on:
  * IMU: rate, dt jitter / gaps / non-monotonic stamps, whether gyro+accel are united,
         stationary gyro bias, accel norm, which body axis gravity lies on (frame convention)
  * images / depth: rate, gaps, encoding, resolution, depth units, valid-pixel fraction
  * camera_info: intrinsics + frame_id
  * timing: header stamps vs bag receive time (latency), IMU coverage of each image
  * tf_static: IMU <-> camera extrinsic, if it was recorded
The first --still seconds must be with the camera at rest (bias / gravity check).
Writes a JSON so the numbers can be shared back verbatim.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
from rosbags.highlevel import AnyReader
from rosbags.typesys import Stores, get_typestore


def stamp(h):
    return h.stamp.sec + h.stamp.nanosec * 1e-9


def rate_report(t):
    t = np.asarray(t, float)
    if len(t) < 3:
        return dict(n=int(len(t)))
    dt = np.diff(t)
    med = float(np.median(dt))
    return dict(n=int(len(t)), duration_s=float(t[-1] - t[0]), rate_hz=float(1.0 / med) if med > 0 else None,
                dt_median_ms=med * 1e3, dt_max_ms=float(dt.max() * 1e3), dt_min_ms=float(dt.min() * 1e3),
                n_gaps_gt_2x=int(np.sum(dt > 2 * med)), n_nonpositive_dt=int(np.sum(dt <= 0)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('bag'); ap.add_argument('--still', type=float, default=3.0)
    ap.add_argument('--out', default='bag_check.json'); ap.add_argument('--max-depth-frames', type=int, default=50)
    a = ap.parse_args(argv)

    ts = get_typestore(Stores.ROS2_JAZZY)
    R = dict(bag=str(a.bag), topics={}, imu={}, images={}, camera_info={}, tf_static=[], warnings=[])
    imu = {}            # topic -> dict(lists)
    img = {}            # topic -> dict
    with AnyReader([Path(a.bag)], default_typestore=ts) as rd:
        for c in rd.connections:
            R['topics'][c.topic] = dict(type=c.msgtype, count=c.msgcount)
        for c, t_rx, raw in rd.messages():
            ty = c.msgtype
            if ty == 'sensor_msgs/msg/Imu':
                m = rd.deserialize(raw, ty)
                d = imu.setdefault(c.topic, dict(t=[], rx=[], w=[], a=[], frame=m.header.frame_id))
                d['t'].append(stamp(m.header)); d['rx'].append(t_rx * 1e-9)
                d['w'].append([m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z])
                d['a'].append([m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z])
            elif ty == 'sensor_msgs/msg/Image':
                m = rd.deserialize(raw, ty)
                d = img.setdefault(c.topic, dict(t=[], rx=[], frame=m.header.frame_id, enc=m.encoding,
                                                 w=int(m.width), h=int(m.height), depth=[]))
                d['t'].append(stamp(m.header)); d['rx'].append(t_rx * 1e-9)
                is_depth = m.encoding in ('16UC1', 'mono16', '32FC1')
                if is_depth and len(d['depth']) < a.max_depth_frames and len(d['t']) % 5 == 1:
                    dt_ = np.uint16 if m.encoding != '32FC1' else np.float32
                    z = np.frombuffer(bytes(m.data), dtype=dt_).reshape(m.height, -1)[:, :m.width].astype(float)
                    v = z[z > 0]
                    d['depth'].append(dict(valid=float(v.size / z.size), median=float(np.median(v)) if v.size else 0.0))
            elif ty == 'sensor_msgs/msg/CameraInfo' and c.topic not in R['camera_info']:
                m = rd.deserialize(raw, ty)
                R['camera_info'][c.topic] = dict(frame=m.header.frame_id, w=int(m.width), h=int(m.height),
                                                 K=[float(k) for k in m.k], D=[float(k) for k in m.d],
                                                 model=m.distortion_model)
            elif c.topic == '/tf_static' and not R['tf_static']:
                m = rd.deserialize(raw, ty)
                for tr in m.transforms:
                    T, q = tr.transform.translation, tr.transform.rotation
                    R['tf_static'].append(dict(parent=tr.header.frame_id, child=tr.child_frame_id,
                                               t=[T.x, T.y, T.z], q_xyzw=[q.x, q.y, q.z, q.w]))

    W = R['warnings']
    if not imu:
        W.append('NO sensor_msgs/Imu topic. Launch with enable_gyro:=true enable_accel:=true')
    for tp, d in imu.items():
        t = np.array(d['t']); w = np.array(d['w']); acc = np.array(d['a'])
        rr = rate_report(t)
        rr['frame_id'] = d['frame']
        rr['latency_rx_minus_stamp_ms'] = dict(median=float(np.median(np.array(d['rx']) - t) * 1e3),
                                               max=float(np.max(np.array(d['rx']) - t) * 1e3))
        # united IMU? (separate gyro/accel topics have one of the two all-zero)
        rr['gyro_all_zero'] = bool(np.allclose(w, 0)); rr['accel_all_zero'] = bool(np.allclose(acc, 0))
        st = t - t[0] <= a.still
        if st.sum() > 20:
            wm, am = w[st].mean(0), acc[st].mean(0)
            ax = int(np.argmax(np.abs(am)))
            rr['still_window'] = dict(seconds=a.still, n=int(st.sum()),
                                      gyro_mean_rad_s=wm.tolist(), gyro_std_rad_s=w[st].std(0).tolist(),
                                      accel_mean=am.tolist(), accel_norm_mean=float(np.linalg.norm(acc[st], axis=1).mean()),
                                      accel_norm_std=float(np.linalg.norm(acc[st], axis=1).std()),
                                      gravity_reaction_axis=f"{'+' if am[ax] > 0 else '-'}{'xyz'[ax]}")
            s = rr['still_window']
            if (not rr['gyro_all_zero'] and max(s['gyro_std_rad_s']) > 0.05) or (not rr['accel_all_zero'] and s['accel_norm_std'] > 0.3):
                W.append(f'{tp}: first {a.still}s is NOT stationary -> IMU init (roll/pitch, gyro bias) will be wrong')
            if not rr['accel_all_zero'] and abs(s['accel_norm_mean'] - 9.81) > 0.3:
                W.append(f"{tp}: |a| at rest = {s['accel_norm_mean']:.3f} (expected 9.81): accel scale/bias error, consider rs-imu-calibration")
            if np.linalg.norm(wm) > 0.02:
                W.append(f'{tp}: gyro bias {np.linalg.norm(wm):.4f} rad/s - must be subtracted (observer b_g)')
        rr['kind'] = ('gyro' if rr['accel_all_zero'] and not rr['gyro_all_zero'] else
                      'accel' if rr['gyro_all_zero'] and not rr['accel_all_zero'] else 'united')
        if rr['kind'] == 'united' and (rr['gyro_all_zero'] or rr['accel_all_zero']):
            W.append(f'{tp}: both gyro and accel all-zero?')
        if rr.get('n_nonpositive_dt', 0):
            W.append(f"{tp}: {rr['n_nonpositive_dt']} non-increasing IMU stamps (dt<=0) - observer must skip these")
        if rr.get('n_gaps_gt_2x', 0) > 0.01 * rr['n']:
            W.append(f"{tp}: {rr['n_gaps_gt_2x']} IMU gaps > 2x nominal dt (dropped messages / QoS / CPU)")
        R['imu'][tp] = rr

    t_imu_all = np.sort(np.concatenate([np.array(d['t']) for d in imu.values()])) if imu else np.array([])
    for tp, d in img.items():
        rr = rate_report(d['t'])
        rr.update(frame_id=d['frame'], encoding=d['enc'], width=d['w'], height=d['h'])
        rr['latency_rx_minus_stamp_ms'] = float(np.median(np.array(d['rx']) - np.array(d['t'])) * 1e3)
        if d['depth']:
            rr['depth_valid_fraction_mean'] = float(np.mean([x['valid'] for x in d['depth']]))
            med = float(np.median([x['median'] for x in d['depth']]))
            rr['depth_median_raw'] = med
            rr['depth_units_guess'] = 'millimetres (16UC1)' if d['enc'] in ('16UC1', 'mono16') else 'metres (32FC1)'
            if rr['depth_valid_fraction_mean'] < 0.5:
                W.append(f'{tp}: only {100*rr["depth_valid_fraction_mean"]:.0f}% valid depth pixels (texture/IR projector/range)')
        if len(t_imu_all):
            ti = np.array(d['t'])
            inside = np.mean((ti >= t_imu_all[0]) & (ti <= t_imu_all[-1]))
            rr['fraction_frames_inside_imu_time_range'] = float(inside)
            rr['image_minus_imu_start_s'] = float(ti[0] - t_imu_all[0])
            if inside < 0.9 or abs(ti[0] - t_imu_all[0]) > 1.0:
                W.append(f'{tp}: image and IMU clocks do not overlap well (check global_time_enabled / enable_sync)')
        R['images'][tp] = rr

    print(json.dumps(R, indent=2))
    print('\n==== WARNINGS ====' if W else '\n==== no warnings ====')
    for w in W:
        print(' -', w)
    with open(a.out, 'w') as f:
        json.dump(R, f, indent=2)
    print(f'\n[saved] {a.out}')


if __name__ == '__main__':
    sys.exit(main())
