#!/usr/bin/env python3
"""
Summarise one li_slam hardware run (no ROS needed: numpy + pandas + matplotlib).

    python3 summarize_run.py d455_logs [--tag b3_loop] [--still 3]

Reads  d455_logs/{imu_gyro,imu_accel,frame_summary,landmarks}.csv  and  li_slam_diag.npz
Writes d455_logs/run_summary_<tag>.json  and  run_summary_<tag>.png
Send me the JSON + PNG (+ the console output of the node if anything looks odd).

Ground-truth-free checks it reports
  * IMU: rates, gaps, out-of-order stamps, stationary bias at the start
  * front-end: active/tracked landmarks, track lifetime, redetect fraction, fps
  * observer: residuals, rejected outliers, IMU gaps seen by the propagator
  * roll/pitch at the end vs start  (for a return-to-start test they should match)
  * yaw change start->end            (for return-to-start: should be ~0 -> yaw drift)
  * end-point position error / path length  (for return-to-start: drift in %)
"""
import argparse, json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def rate(t):
    t = np.asarray(t, float)
    if len(t) < 3:
        return dict(n=int(len(t)))
    dt = np.diff(t); med = float(np.median(dt))
    return dict(n=int(len(t)), rate_hz=1 / med if med > 0 else None, dt_max_ms=float(dt.max() * 1e3),
                gaps_gt_2x=int((dt > 2 * med).sum()), nonpositive_dt=int((dt <= 0).sum()))


def rpy_deg(R):
    # ZYX (yaw-pitch-roll) of body->world R
    pitch = np.degrees(np.arcsin(np.clip(-R[:, 2, 0], -1, 1)))
    roll = np.degrees(np.arctan2(R[:, 2, 1], R[:, 2, 2]))
    yaw = np.degrees(np.arctan2(R[:, 1, 0], R[:, 0, 0]))
    return roll, pitch, yaw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('log_dir'); ap.add_argument('--tag', default='run'); ap.add_argument('--still', type=float, default=3.0)
    a = ap.parse_args()
    L = lambda f: os.path.join(a.log_dir, f)
    S = dict(tag=a.tag, warnings=[])
    W = S['warnings']

    g = pd.read_csv(L('imu_gyro.csv')); acc = pd.read_csv(L('imu_accel.csv'))
    S['gyro'] = rate(g.timestamp); S['accel'] = rate(acc.timestamp)
    t0 = min(g.timestamp.iloc[0], acc.timestamp.iloc[0])
    gs = g[g.timestamp - t0 < a.still][['wx', 'wy', 'wz']].values
    as_ = acc[acc.timestamp - t0 < a.still][['ax', 'ay', 'az']].values
    if len(gs) > 10 and len(as_) > 10:
        S['start_window'] = dict(gyro_mean=gs.mean(0).tolist(), gyro_std=gs.std(0).tolist(),
                                 accel_mean=as_.mean(0).tolist(),
                                 accel_norm_mean=float(np.linalg.norm(as_, axis=1).mean()),
                                 accel_norm_std=float(np.linalg.norm(as_, axis=1).std()))
        if max(S['start_window']['gyro_std']) > 0.05 or S['start_window']['accel_norm_std'] > 0.3:
            W.append('start was not stationary')
    for k in ('gyro', 'accel'):
        if S[k].get('gaps_gt_2x', 0) > 0.01 * S[k]['n']:
            W.append(f"{k}: {S[k]['gaps_gt_2x']} gaps > 2x nominal dt (dropped IMU messages?)")

    fs = pd.read_csv(L('frame_summary.csv'))
    S['frames'] = dict(**rate(fs.timestamp), mean_active=float(fs.active_landmarks.mean()),
                       min_active=int(fs.active_landmarks.min()),
                       frac_frames_active_lt_10=float((fs.active_landmarks < 10).mean()),
                       mean_tracked=float(fs.tracked_landmarks.mean()),
                       redetect_fraction=float(fs.redetected.astype(str).str.lower().isin(['true', '1']).mean()),
                       fps_median=float(fs.fps.median()),
                       gyro_per_frame_median=float(fs.gyro_samples_in_window.median()),
                       accel_per_frame_median=float(fs.accel_samples_in_window.median()),
                       frames_with_0_gyro=int((fs.gyro_samples_in_window == 0).sum()))
    if os.path.exists(L('landmarks.csv')):
        lm = pd.read_csv(L('landmarks.csv'), usecols=['landmark_id', 'timestamp', 'active'])
        act = lm[lm.active.astype(str).str.lower().isin(['true', '1'])]
        life = act.groupby('landmark_id').timestamp.agg(lambda x: x.max() - x.min())
        S['track_lifetime_s'] = dict(n_ids=int(len(life)), median=float(life.median()) if len(life) else 0,
                                     p90=float(life.quantile(0.9)) if len(life) else 0)

    if os.path.exists(L('timing.csv')):
        tm = pd.read_csv(L('timing.csv'))
        S['timing_ms_median'] = {c: float(tm[c].median()) for c in tm.columns if c.endswith('_ms')}
        S['timing_ms_p90_total'] = float(tm.total_ms.quantile(0.9))
        if S['timing_ms_median']['total_ms'] > 33:
            W.append(f"median frame time {S['timing_ms_median']['total_ms']:.0f} ms > 33 ms: live 30 fps will skip frames")
    d = np.load(L('li_slam_diag.npz'), allow_pickle=True)
    t = d['t']; m = ~np.isnan(d['residual_mean']) if 'residual_mean' in d else np.ones_like(t, bool)
    S['observer'] = dict(frames=int(len(t)),
                         frac_frames_corrected=float(np.mean(d['correction_applied'])),
                         residual_mean_median_m=float(np.nanmedian(d['residual_mean'])),
                         residual_max_p95_m=float(np.nanpercentile(d['residual_max'], 95)) if m.any() else None,
                         landmarks_used_mean=float(np.mean(d['num_landmarks'])))
    if 'num_rejected' in d:
        S['observer'].update(rejected_mean=float(np.mean(d['num_rejected'])),
                             imu_large_gaps=int(d['imu_large_gaps'][-1]),
                             imu_out_of_order=int(d['imu_out_of_order'][-1]))
    x = d['x']; corr = np.asarray(d['correction_applied'], bool)
    if corr.any():
        i0 = int(np.argmax(corr))                       # first corrected frame = observer start
        xs = x[i0:]; path = float(np.sum(np.linalg.norm(np.diff(xs, axis=0), axis=1)))
        S['trajectory'] = dict(path_length_m=path, start=xs[0].tolist(), end=xs[-1].tolist(),
                               end_minus_start_m=float(np.linalg.norm(xs[-1] - xs[0])),
                               end_error_pct_of_path=float(100 * np.linalg.norm(xs[-1] - xs[0]) / max(path, 1e-9)),
                               max_speed_mps=float(np.max(d['v_norm'][i0:])))
        if 'R' in d:
            r, p_, y = rpy_deg(d['R'][i0:])
            S['attitude_deg'] = dict(roll_start=float(r[0]), roll_end=float(r[-1]), pitch_start=float(p_[0]),
                                     pitch_end=float(p_[-1]),
                                     yaw_change_start_to_end=float((y[-1] - y[0] + 180) % 360 - 180))
    else:
        W.append('observer never applied a correction (no landmarks reached it?)')

    print(json.dumps(S, indent=2))
    with open(L(f'run_summary_{a.tag}.json'), 'w') as f:
        json.dump(S, f, indent=2)

    fig, ax = plt.subplots(3, 2, figsize=(13, 9)); tt = t - t[0]
    ax[0, 0].plot(fs.timestamp - fs.timestamp.iloc[0], fs.active_landmarks, label='active'); ax[0, 0].plot(fs.timestamp - fs.timestamp.iloc[0], fs.tracked_landmarks, label='tracked'); ax[0, 0].legend(); ax[0, 0].set_title('landmarks')
    ax[0, 1].semilogy(tt, d['residual_mean'], label='mean'); ax[0, 1].semilogy(tt, d['residual_max'], alpha=.5, label='max'); ax[0, 1].legend(); ax[0, 1].set_title('residual (m)')
    if 'R' in d:
        r, p_, y = rpy_deg(d['R']); ax[1, 0].plot(tt, r, label='roll'); ax[1, 0].plot(tt, p_, label='pitch'); ax[1, 0].plot(tt, y, label='yaw'); ax[1, 0].legend(); ax[1, 0].set_title('attitude (deg)')
    ax[1, 1].plot(tt, d['v_norm']); ax[1, 1].set_title('|v| (m/s)')
    ax[2, 0].plot(x[:, 0], x[:, 1]); ax[2, 0].plot(x[0, 0], x[0, 1], 'go'); ax[2, 0].plot(x[-1, 0], x[-1, 1], 'rx'); ax[2, 0].set_aspect('equal', 'datalim'); ax[2, 0].set_title('x-y path (m)')
    ax[2, 1].plot(tt, x); ax[2, 1].legend(['x', 'y', 'z']); ax[2, 1].set_title('position (m)')
    plt.suptitle(a.tag); plt.tight_layout(); plt.savefig(L(f'run_summary_{a.tag}.png'), dpi=120)
    print('\nWARNINGS:' if W else '\nno warnings', *W, sep='\n - ')


if __name__ == '__main__':
    main()
