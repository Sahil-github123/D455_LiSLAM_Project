import numpy as np
from dataclasses import dataclass

from .math_utils import skew, project_to_so3, so3_exp, rotation_from_two_vectors
from .observer_state import ObserverState
from li_slam.frame_measurement import FrameMeasurement


@dataclass
class IMUEvent:
    timestamp: float
    gyro: np.ndarray
    accel: np.ndarray


class Propagator:
    '''Propagates the observer state forward in time using IMU measurements.'''

    def __init__(self):
        self.gravity = np.array([0.0, 0.0, -9.81])
        self.accel_init_samples = []
        # A single RGB frame may contain only one or two accelerometer samples. Instead, initialize using a stationary window.
        self.initialized = False
        self.init_accel_samples = []
        self.init_gyro_samples = []
        self.accel_residuals = []
        self.corrected_gyro_samples = []
        
        self.accel_bias = np.zeros(3)
        self.gyro_bias = np.zeros(3, dtype=np.float64)

    # FIX (Nov 2026): the old propagate() rebuilt the gyro/accel timeline from
    # scratch inside every camera frame. That (a) never integrated the interval
    # between the last IMU sample of one frame and the first of the next, and
    # (b) dropped every gyro sample that came before the first ACCEL sample of
    # the frame (accel is only ~63 Hz, so often half the frame). In simulation
    # this lost ~30 deg of attitude in 7 s with IMU only. The new version keeps
    # one continuous timeline across frames: it remembers the latest gyro,
    # accel and time, and integrates (ZOH) from there up to the frame time.
    MAX_IMU_GAP = 0.1   # s; a larger gap is not integrated (and is counted)
    init_seconds = 3.0            # stationary window for gravity + bias
    STILL_GYRO_STD = 0.01         # rad/s  (D455 at rest: ~0.002)
    STILL_ACCEL_NORM_STD = 0.1    # m/s^2  (D455 at rest: ~0.008)

    def propagate(self, state: ObserverState, frame: FrameMeasurement):
        '''Propagate the observer state from the last IMU time up to frame.timestamp.'''
        samples = sorted(
            [(t, 0, g) for t, g in frame.gyro_samples] +
            [(t, 1, a) for t, a in frame.accel_samples],
            key=lambda s: s[0])

        if not self.initialized:
            self.init_accel_samples.extend(frame.accel_samples)
            self.init_gyro_samples.extend(frame.gyro_samples)
            for t, kind, val in samples:          # keep latest values for a seamless start
                self._remember(t, kind, val)
            # FIX (round 3): time-based window (default 3 s instead of ~1 s) and a
            # stillness check that RESTARTS collection if the camera moved.
            # The gyro bias estimated here is never updated later, and any error
            # in its vertical component becomes yaw drift (unobservable).
            if (len(self.init_accel_samples) < 20 or len(self.init_gyro_samples) < 20):
                return
            span = min(self.init_accel_samples[-1][0] - self.init_accel_samples[0][0],
                       self.init_gyro_samples[-1][0] - self.init_gyro_samples[0][0])
            if span < self.init_seconds:
                return
            g_std = np.array([g for _, g in self.init_gyro_samples]).std(axis=0).max()
            a_std = np.linalg.norm(np.array([a for _, a in self.init_accel_samples]), axis=1).std()
            if g_std > self.STILL_GYRO_STD or a_std > self.STILL_ACCEL_NORM_STD:
                print(f"[init] camera moved during initialisation (gyro std {g_std:.4f} rad/s, "
                      f"|a| std {a_std:.3f}); restarting - keep it still")
                self.init_accel_samples, self.init_gyro_samples = [], []
                return
            self.initialize_from_stationary(state, self.init_accel_samples, self.init_gyro_samples)
            self.initialized = True
            print("Observer initialized from stationary IMU samples")
            return   # Skip propagation during initialization

        # integrate to every sample time, then to the frame time itself
        for t, kind, val in samples + [(frame.timestamp, 2, None)]:
            self._integrate_to(state, t)
            self._remember(t, kind, val)

    # continuous-timeline state (survives across frames)
    _last_t = None
    _last_gyro = None
    _last_accel = None
    n_large_gaps = 0
    n_out_of_order = 0

    def _remember(self, t, kind, val):
        if kind == 0:
            self._last_gyro = np.asarray(val, dtype=np.float64)
        elif kind == 1:
            self._last_accel = np.asarray(val, dtype=np.float64)
        if self._last_t is None or t > self._last_t:
            self._last_t = t

    def _integrate_to(self, state, t):
        if self._last_t is None or self._last_gyro is None or self._last_accel is None:
            return
        dt = t - self._last_t
        if dt <= 0.0:
            if dt < 0.0:
                self.n_out_of_order += 1     # late sample: already integrated past it
            return
        if dt > self.MAX_IMU_GAP:
            self.n_large_gaps += 1
            print(f"[Propagator] WARNING: IMU gap of {dt*1e3:.1f} ms not integrated "
                  f"(total {self.n_large_gaps})")
            return
        corrected_gyro = self._last_gyro - self.gyro_bias
        corrected_accel = self._last_accel - self.accel_bias
        a_world = state.R @ corrected_accel + self.gravity
        state.x += state.v * dt + 0.5 * a_world * dt * dt
        state.v += a_world * dt
        state.R = project_to_so3(state.R @ so3_exp(corrected_gyro * dt))

    def propagate_old_unused(self, state: ObserverState, frame: FrameMeasurement):
        '''OLD version, kept for reference only (see FIX note above).'''
        if not frame.accel_samples:
            return
        if not self.initialized:
            return
        
        # print(f'state.R: {state.R}')
        
        # # Verify stationary accelerometer magnitude
        # for _, accel in frame.accel_samples:
        #     self.accel_init_samples.append(accel.copy())
        #     if len(self.accel_init_samples) >= 100:
        #         mean_accel = np.mean(self.accel_init_samples, axis=0)
        #         print("Mean stationary accel:",    mean_accel,
        #               "norm:",        np.linalg.norm(mean_accel)   )
        #         self.accel_init_samples.clear()
        #     else:
        #         print(f"Collecting stationary accel samples: {len(self.accel_init_samples)}/100")
        
        # This means: if either sensor has no measurements for this frame interval, skip propagation rather than trying to integrate with fake zero measurements.
        if not frame.gyro_samples:
            return
        
        events = self._build_timeline(frame.gyro_samples, frame.accel_samples)
        if len(events) < 2:
            return
        
        # print(f"{len(events)} IMU events")
        # for e in events:
        #     print(e.timestamp, e.gyro, e.accel)
        
        for prev, curr in zip(events[:-1], events[1:]):

            dt = curr.timestamp - prev.timestamp
            if dt <= 0.0:
                continue

            # --- 1. Orientation propagation ---
            corrected_gyro = prev.gyro - self.gyro_bias         # mathematically a zero-order hold assumption, ω(t)=ω_prev​ and a(t)=a_prev​
            dtheta = corrected_gyro * dt
            state.R = (state.R  @  so3_exp(dtheta) )
            state.R = project_to_so3(state.R)

            # --- 2. Acceleration in world frame ---
            corrected_accel = prev.accel - self.accel_bias
            a_world = (state.R @ corrected_accel + self.gravity )
            # a_world = (state.R @ prev.accel + self.gravity )

            # --- 3. Position propagation ---
            # state.x += state.v * dt             # Simple forward Euler integration
            state.x += state.v * dt + 0.5 * a_world * dt * dt   # Forward Euler integration with acceleration term
            
            # --- 4. Velocity propagation ---
            state.v += a_world * dt
            
            # Our diagnostic was just printing the instantaneous |a_world|. Instead, add a running or per-frame average.
            self.accel_residuals.append(np.linalg.norm(a_world))
            # print("Mean |a_world|:", np.mean(self.accel_residuals[-100:]))
            self.corrected_gyro_samples.append(corrected_gyro.copy())
            mean_gyro = np.mean(self.corrected_gyro_samples[-100:], axis=0)
            # Format each element in the array to 5 decimal places
            formatted_gyro = [f"{x:.5f}" for x in mean_gyro]
            # print(f"Mean corrected gyro: {formatted_gyro}  |  "
                #   f"norm: {np.linalg.norm(mean_gyro):.5f}" )      # This is more meaningful than individual samples because the IMU has noise

            # print(  "a_body:", prev.accel,
            #         "a_world:", a_world,
            #         "norm:", np.linalg.norm(a_world) )
            # print(f"dt={dt:.5f} | "
            #       f"|a_world|={np.linalg.norm(a_world):.5f} | "
            #       f"|gyro_raw|={np.linalg.norm(prev.gyro):.5f} | "
            #       f"|gyro_corrected|={np.linalg.norm(corrected_gyro):.5f} | "
            #       f"|v|={np.linalg.norm(state.v):.5f} | "
            #       f"|x|={np.linalg.norm(state.x):.5f}"
            # )
    
    
    def _build_timeline(self, gyro_samples, accel_samples):
        '''Build a timeline of IMU events from gyro and accel samples.'''

        events = []
        # latest_gyro = np.zeros(3, dtype=np.float64)
        # latest_accel = np.zeros(3, dtype=np.float64)
        latest_gyro = None
        latest_accel = None
        gyro_idx = 0
        accel_idx = 0

        while gyro_idx < len(gyro_samples) or accel_idx < len(accel_samples):

            next_gyro = (gyro_samples[gyro_idx][0] 
                    if gyro_idx < len(gyro_samples)
                    else np.inf
            )
            next_accel = (accel_samples[accel_idx][0]
                    if accel_idx < len(accel_samples)
                    else np.inf
            )

            if next_gyro <= next_accel:
                timestamp, gyro = gyro_samples[gyro_idx]
                latest_gyro = gyro.copy()
                gyro_idx += 1

            else:
                timestamp, accel = accel_samples[accel_idx]
                latest_accel = accel.copy()
                accel_idx += 1
            
            # Only create an event once both sensors have valid values
            if latest_gyro is not None and latest_accel is not None:
                events.append(
                    IMUEvent(timestamp, latest_gyro.copy(), latest_accel.copy() )
                )

        return events
    
    def initialize_from_stationary(
        self,
        state: ObserverState,
        accel_samples, gyro_samples
    ):
        """
        Initialize body-to-world orientation using stationary
        accelerometer measurements.

        Assumes accelerometer measures specific force.
        """

        if not accel_samples:
            return False

        accel_values = np.array(
            [accel for _, accel in accel_samples],
            dtype=np.float64
        )
        gyro_values = np.array(
            [gyro for _, gyro in gyro_samples],
            dtype=np.float64
        )

        mean_accel = np.mean(accel_values, axis=0)

        # Specific force at rest is approximately -gravity
        gravity_body = -mean_accel

        gravity_world = np.array(
            [0.0, 0.0, -1.0],
            dtype=np.float64
        )

        state.R = rotation_from_two_vectors(
            gravity_body,
            gravity_world
        )

        state.R = project_to_so3(state.R)
        
        # Expected stationary accelerometer measurement
        expected_accel = ( state.R.T @ (-self.gravity) )
        self.accel_bias = mean_accel - expected_accel
        
        self.gyro_bias = np.mean(gyro_values, axis=0)
        
        acc_norm = np.linalg.norm(accel_values, axis=1)
        gyro_std = gyro_values.std(axis=0)
        print(f"[init] |accel| mean {acc_norm.mean():.3f} std {acc_norm.std():.3f} m/s^2, "
              f"gyro std {np.array2string(gyro_std, precision=4)} rad/s")
        if acc_norm.std() > 0.3 or gyro_std.max() > 0.05:
            print("[init] WARNING: camera was NOT still during initialisation -> "
                  "roll/pitch and gyro bias will be wrong. Restart with the camera at rest.")
        print("Mean accel:", mean_accel)
        print("Expected accel:", expected_accel)
        print("Estimated accel bias:", self.accel_bias)
        print("Estimated gyro bias:", self.gyro_bias)

        return True
