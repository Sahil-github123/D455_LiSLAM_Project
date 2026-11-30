
import numpy as np
from .observer_state import ObserverState
from .propagator import Propagator
from .math_utils import skew, so3_exp, project_to_so3


class Observer:
    """
    Section 4.2 / Theorem 1 observer.

    process() runs, once per image frame:
      1. IMU prediction  (propagator.py — Eq. 2 dynamics, unchanged)
      2. New-landmark initialization
      3. Landmark residuals  y_i - yhat_i
      4. Measurement correction (Theorem 1): feeds the residuals back
         into R, v, x and every mapped landmark via the correction
         terms Omega_delta, W_delta.

    Step 4 is the part that was missing — without it this class was a
    pure IMU integrator with no feedback, and would drift without bound.
    """

    def __init__(self, kR: float = 2.0, kv: float = 2.0,
                 kx: float = 1.0, kp: float = 4.0):
        """
        Gains as used in the paper's own simulation (Section 5):
        kv=2.0, kx=1.0, kp=4.0, kR=2.0. Required: kR>0, kv>0, kp>0,
        kp + n*kx > 0 (n = number of landmarks used in the correction
        this frame).
        """
        self.state = ObserverState()
        self.propagator = Propagator()

        self.kR = kR
        self.kv = kv
        self.kx = kx
        self.kp = kp

        self._prev_frame_t = None   # for dt between frames

    def process(self, frame):
        # dt since the previous frame — needed to integrate the
        # correction terms, which (unlike propagate()) only update once
        # per frame rather than once per IMU sample.
        dt = None
        if self._prev_frame_t is not None:
            dt = frame.timestamp - self._prev_frame_t
        self._prev_frame_t = frame.timestamp

        # 1. IMU prediction
        self.propagator.propagate(self.state, frame)

        # 2. Initialize unseen landmarks
        self._initialize_new_landmarks(frame)
        print(f"Map size: {len(self.state.landmarks)}")

        # 3. Compute residuals for known landmarks
        residuals = self._compute_landmark_residuals(frame)

        if residuals:
            residual_vectors = np.array([
                r[3] for r in residuals
            ])

            residual_norms = np.linalg.norm(residual_vectors, axis=1)

            print(
                f"Residual percentiles: "
                f"p10={np.percentile(residual_norms, 10):.4f} | "
                f"p25={np.percentile(residual_norms, 25):.4f} | "
                f"p50={np.percentile(residual_norms, 50):.4f} | "
                f"p75={np.percentile(residual_norms, 75):.4f} | "
                f"p90={np.percentile(residual_norms, 90):.4f} | "
                f"p99={np.percentile(residual_norms, 99):.4f}"
            )
            
            print(f"Landmarks: {len(residuals)} | "
                f"mean residual: "
                f"{np.mean(residual_norms):.5f} m | "
                f"median: "
                f"{np.median(residual_norms):.5f} m | "
                f"max: "
                f"{np.max(residual_norms):.5f} m"
            )
            
            mean_residual = np.mean(
                residual_vectors,
                axis=0
            )

            print(
                f"Mean residual vector: "
                f"[{mean_residual[0]:.4f}, "
                f"{mean_residual[1]:.4f}, "
                f"{mean_residual[2]:.4f}]"
            )

        # 4. Measurement correction (Theorem 1 / Section 4.2). Skipped
        # until the propagator has an initial orientation/bias estimate,
        # until we have at least one landmark residual to correct with,
        # and on the very first frame (no dt yet to integrate over).
        if (self.propagator.initialized and residuals
                and dt is not None and dt > 0.0):
            self._apply_correction(residuals, dt)

        return self.state

    def _initialize_new_landmarks(self, frame):
        R = self.state.R
        x = self.state.x

        for landmark in frame.landmarks:
            # Skip invalid measurements
            if (landmark.position_camera is None or landmark.depth <= 0.0 ):
                continue

            landmark_id = landmark.id

            # Already initialized
            if landmark_id in self.state.landmarks:
                continue

            p_camera = np.asarray(landmark.position_camera, dtype=np.float64)

            # Assuming camera frame == IMU/body frame
            p_world = (x + R @ p_camera)

            self.state.landmarks[landmark_id] = p_world.copy()      # persistent world-frame landmark positions
    
    def _compute_landmark_residuals(self, frame):

        residuals = []
        R = self.state.R
        x = self.state.x

        for landmark in frame.landmarks:
            # Must have a valid 3D measurement
            if (landmark.position_camera is None or landmark.depth <= 0.0 ):
                continue

            landmark_id = landmark.id

            # Only use landmarks already in the observer map
            if landmark_id not in self.state.landmarks:
                continue

            p_world = self.state.landmarks[landmark_id]

            p_camera_measured = np.asarray(landmark.position_camera, dtype=np.float64)

            # Predict where this world landmark should appear
            # in the current camera frame
            p_camera_predicted = (R.T @ (p_world - x))

            # residual = y_i - yhat_i  (Section 4.2 notation)
            residual = p_camera_measured - p_camera_predicted

            residuals.append(
                (
                    landmark_id,
                    p_camera_measured,
                    p_camera_predicted,
                    residual
                )
            )
        
        if len(residuals) > 0:
            residual_vectors = np.array([r[3] for r in residuals ])
            print("Residual component means:", np.mean(residual_vectors, axis=0))
            print("Residual component std:", np.std(residual_vectors, axis=0))

        return residuals

    # Sub-stepping safety margin for the correction integration (see
    # docstring below). Keep dt_sub * |dominant_pole| well under the
    # explicit-Euler stability limit of 2.
    _CORRECTION_STABILITY_SAFETY = 0.2
    _CORRECTION_MAX_SUBSTEPS = 200

    def _apply_correction(self, residuals, dt):
        """
        Theorem 1 correction terms:

            Omega_delta = kR * (e3x @ sum_i R(y_i - yhat_i))
            R  <- exp(Omega_delta * dt) @ R           (world-frame, left-mult)
            v  <- v + dt*(-kv * S + Omega_delta_x @ (v - vZ))
            x  <- x + dt*(-kx * S + Omega_delta_x @ (x - xZ))
            p_i<- p_i + dt*(kp * r_i + Omega_delta_x @ p_i)

        where S = sum_i r_i, r_i = R(y_i - yhat_i), and
            vZ = (kp + n*kx)/(n*kv) * g_vec
            xZ = 1/(n*kv) * g_vec
        with g_vec the same gravity vector used by the propagator
        (already sign-consistent with the paper's "g*e3" convention).

        Numerical note
        --------------
        Theorem 1 proves this is globally exponentially stable in
        *continuous time*. The (v, x, p_i) subsystem's linearization has
        poles at -kp and -(kp+n*kx)/2 +- sqrt(...)/2, whose magnitude
        grows with n (the number of landmarks in the sum this frame).
        With hundreds of landmarks at a normal camera frame rate, a
        single explicit-Euler step over dt is far outside the stability
        region (dt * |pole| >> 2) and will visibly diverge even though
        the underlying dynamics are stable. We sub-step dt into pieces
        small enough to stay inside that region, re-evaluating the
        residuals from the updated state each sub-step (measurements
        y_i are fixed for the frame; only R, x, p_i change).

        residuals: output of _compute_landmark_residuals — list of
                   (landmark_id, p_measured, p_predicted, residual).
        dt: time elapsed since the previous frame.
        """
        n = len(residuals)
        if n == 0:
            return
        
        lm_ids = [lm_id for lm_id, _, _, _ in residuals]
        
        R_before = self.state.R.copy()
        v_before = self.state.v.copy()
        x_before = self.state.x.copy()
        P_before = np.array(
            [self.state.landmarks[i].copy() for i in lm_ids]
        )

        e3 = np.array([0.0, 0.0, 1.0])
        g_vec = self.propagator.gravity   # == g*e3 in the paper's sign convention

        Y = np.array([p_meas for _, p_meas, _, _ in residuals])   # (n,3), fixed y_i

        vZ = (self.kp + n * self.kx) / (n * self.kv) * g_vec
        xZ = (1.0 / (n * self.kv)) * g_vec

        dominant_pole = max(self.kp, self.kp + n * self.kx)
        num_substeps = int(np.ceil(dt * dominant_pole / self._CORRECTION_STABILITY_SAFETY))
        num_substeps = max(1, min(num_substeps, self._CORRECTION_MAX_SUBSTEPS))
        dt_sub = dt / num_substeps

        P = np.array([self.state.landmarks[i] for i in lm_ids])   # (n,3)

        for _ in range(num_substeps):
            R = self.state.R
            x = self.state.x

            # r_i = R(y_i - yhat_i) = R y_i - (p_i - x), stacked (n,3)
            r_all = Y @ R.T - (P - x)
            S = r_all.sum(axis=0)

            Omega_delta = self.kR * (skew(e3) @ S)
            Omega_delta_x = skew(Omega_delta)

            self.state.R = so3_exp(Omega_delta * dt_sub) @ R
            self.state.R = project_to_so3(self.state.R)

            self.state.v = self.state.v + dt_sub * (
                -self.kv * S + Omega_delta_x @ (self.state.v - vZ)
            )
            self.state.x = self.state.x + dt_sub * (
                -self.kx * S + Omega_delta_x @ (self.state.x - xZ)
            )

            # p_i <- p_i + dt_sub * (kp * r_i + Omega_delta_x @ p_i), vectorized
            P = P + dt_sub * (self.kp * r_all + P @ Omega_delta_x.T)

        for idx, lm_id in enumerate(lm_ids):
            self.state.landmarks[lm_id] = P[idx]
        
        rotation_change = np.linalg.norm(
            self.state.R - R_before
        )

        velocity_change = np.linalg.norm(
            self.state.v - v_before
        )

        position_change = np.linalg.norm(
            self.state.x - x_before
        )

        landmark_change = np.mean(
            np.linalg.norm(P - P_before, axis=1)
        )

        print(
            f"CORRECTION | "
            f"dR={rotation_change:.6f} | "
            f"dv={velocity_change:.6f} | "
            f"dx={position_change:.6f} | "
            f"dP_mean={landmark_change:.6f}"
        )



'''
import numpy as np
from .observer_state import ObserverState
from .propagator import Propagator
from .math_utils import skew, so3_exp, project_to_so3


class Observer:
    """
    Section 4.2 / Theorem 1 observer.

    process() runs, once per image frame:
      1. IMU prediction  (propagator.py — Eq. 2 dynamics, unchanged)
      2. New-landmark initialization
      3. Landmark residuals  y_i - yhat_i
      4. Measurement correction (Theorem 1): feeds the residuals back
         into R, v, x and every mapped landmark via the correction
         terms Omega_delta, W_delta.

    Step 4 is the part that was missing — without it this class was a
    pure IMU integrator with no feedback, and would drift without bound.
    """

    def __init__(self, kR: float = 2.0, kv: float = 2.0,
                 kx: float = 1.0, kp: float = 4.0):
        """
        Gains as used in the paper's own simulation (Section 5):
        kv=2.0, kx=1.0, kp=4.0, kR=2.0. Required: kR>0, kv>0, kp>0,
        kp + n*kx > 0 (n = number of landmarks used in the correction
        this frame).
        """
        self.state = ObserverState()
        self.propagator = Propagator()

        self.kR = kR
        self.kv = kv
        self.kx = kx
        self.kp = kp

        self._prev_frame_t = None   # for dt between frames

    def process(self, frame):
        # dt since the previous frame — needed to integrate the
        # correction terms, which (unlike propagate()) only update once
        # per frame rather than once per IMU sample.
        dt = None
        if self._prev_frame_t is not None:
            dt = frame.timestamp - self._prev_frame_t
        self._prev_frame_t = frame.timestamp

        # 1. IMU prediction
        self.propagator.propagate(self.state, frame)

        # 2. Initialize unseen landmarks
        self._initialize_new_landmarks(frame)
        print(f"Map size: {len(self.state.landmarks)}")

        # 3. Compute residuals for known landmarks
        residuals = self._compute_landmark_residuals(frame)

        if residuals:
            residual_vectors = np.array([
                r[3]
                for r in residuals
            ])

            residual_norms = np.linalg.norm(residual_vectors, axis=1)

            print(f"Landmarks: {len(residuals)} | "
                f"mean residual: "
                f"{np.mean(residual_norms):.5f} m | "
                f"median: "
                f"{np.median(residual_norms):.5f} m | "
                f"max: "
                f"{np.max(residual_norms):.5f} m"
            )

        # 4. Measurement correction (Theorem 1 / Section 4.2). Skipped
        # until the propagator has an initial orientation/bias estimate,
        # until we have at least one landmark residual to correct with,
        # and on the very first frame (no dt yet to integrate over).
        if (self.propagator.initialized and residuals
                and dt is not None and dt > 0.0):
            self._apply_correction(residuals, dt)

        return self.state

    def _initialize_new_landmarks(self, frame):
        R = self.state.R
        x = self.state.x

        for landmark in frame.landmarks:
            # Skip invalid measurements
            if (landmark.position_camera is None or landmark.depth <= 0.0 ):
                continue

            landmark_id = landmark.id

            # Already initialized
            if landmark_id in self.state.landmarks:
                continue

            p_camera = np.asarray(landmark.position_camera, dtype=np.float64)

            # Assuming camera frame == IMU/body frame
            p_world = (x + R @ p_camera)

            self.state.landmarks[landmark_id] = p_world.copy()      # persistent world-frame landmark positions
    
    def _compute_landmark_residuals(self, frame):

        residuals = []
        R = self.state.R
        x = self.state.x

        for landmark in frame.landmarks:
            # Must have a valid 3D measurement
            if (landmark.position_camera is None or landmark.depth <= 0.0 ):
                continue

            landmark_id = landmark.id

            # Only use landmarks already in the observer map
            if landmark_id not in self.state.landmarks:
                continue

            p_world = self.state.landmarks[landmark_id]

            p_camera_measured = np.asarray(landmark.position_camera, dtype=np.float64)

            # Predict where this world landmark should appear
            # in the current camera frame
            p_camera_predicted = (R.T @ (p_world - x))

            # residual = y_i - yhat_i  (Section 4.2 notation)
            residual = p_camera_measured - p_camera_predicted

            residuals.append(
                (
                    landmark_id,
                    p_camera_measured,
                    p_camera_predicted,
                    residual
                )
            )

        return residuals

    def _apply_correction(self, residuals, dt):
        """
        Theorem 1 correction terms:

            Omega_delta = kR * (e3x @ sum_i R(y_i - yhat_i))
            R  <- exp(Omega_delta * dt) @ R           (world-frame, left-mult)
            v  <- v + dt*(-kv * S + Omega_delta_x @ (v - vZ))
            x  <- x + dt*(-kx * S + Omega_delta_x @ (x - xZ))
            p_i<- p_i + dt*(kp * r_i + Omega_delta_x @ p_i)

        where S = sum_i R(y_i - yhat_i), r_i = R(y_i - yhat_i), and
            vZ = (kp + n*kx)/(n*kv) * g_vec
            xZ = 1/(n*kv) * g_vec
        with g_vec the same gravity vector used by the propagator
        (already sign-consistent with the paper's "g*e3" convention).

        residuals: output of _compute_landmark_residuals — list of
                   (landmark_id, p_measured, p_predicted, residual)
                   where residual is in the CAMERA/BODY frame.
        dt: time elapsed since the previous frame.
        """
        R = self.state.R
        n = len(residuals)
        e3 = np.array([0.0, 0.0, 1.0])
        g_vec = self.propagator.gravity   # == g*e3 in the paper's sign convention

        # Rotate each residual into the world frame: r_i = R (y_i - yhat_i)
        r_world = {lm_id: R @ residual for lm_id, _, _, residual in residuals}
        S = np.sum(list(r_world.values()), axis=0)

        # Attitude correction term
        Omega_delta = self.kR * (skew(e3) @ S)
        Omega_delta_x = skew(Omega_delta)

        # Constant offsets vZ, xZ (Eq. 19)
        vZ = (self.kp + n * self.kx) / (n * self.kv) * g_vec
        xZ = (1.0 / (n * self.kv)) * g_vec

        # --- Orientation: left-multiplicative correction ---
        self.state.R = so3_exp(Omega_delta * dt) @ self.state.R
        self.state.R = project_to_so3(self.state.R)

        # --- Velocity ---
        self.state.v = self.state.v + dt * (
            -self.kv * S + Omega_delta_x @ (self.state.v - vZ)
        )

        # --- Position ---
        self.state.x = self.state.x + dt * (
            -self.kx * S + Omega_delta_x @ (self.state.x - xZ)
        )

        # --- Landmarks ---
        for lm_id, r_i in r_world.items():
            p_i = self.state.landmarks[lm_id]
            self.state.landmarks[lm_id] = p_i + dt * (
                self.kp * r_i + Omega_delta_x @ p_i
            )
'''

'''
import numpy as np
from .observer_state import ObserverState
from .propagator import Propagator

class Observer:

    def __init__(self):

        self.state = ObserverState()
        self.propagator = Propagator()

    def process(self, frame):
        # 1. IMU prediction
        self.propagator.propagate(self.state, frame)
        
        # 2. Initialize unseen landmarks
        self._initialize_new_landmarks(frame)
        print(f"Map size: {len(self.state.landmarks)}")
        
        # 3. Compute residuals for known landmarks
        residuals = self._compute_landmark_residuals(frame)
        
        if residuals:
            residual_vectors = np.array([
                r[3]
                for r in residuals
            ])

            residual_norms = np.linalg.norm(residual_vectors, axis=1)

            print(f"Landmarks: {len(residuals)} | "
                f"mean residual: "
                f"{np.mean(residual_norms):.5f} m | "
                f"median: "
                f"{np.median(residual_norms):.5f} m | "
                f"max: "
                f"{np.max(residual_norms):.5f} m"
            )
        
        # print("State after propagation:")
        # print("R:", self.state.R)
        # print("v:", self.state.v)
        # print("x:", self.state.x)
        # print("Prediction")
        # print("Correction")
        # print("State updated")
        
        return self.state
    
    def _initialize_new_landmarks(self, frame):
        R = self.state.R
        x = self.state.x

        for landmark in frame.landmarks:
            # Skip invalid measurements
            if (landmark.position_camera is None or landmark.depth <= 0.0 ):
                continue

            landmark_id = landmark.id

            # Already initialized
            if landmark_id in self.state.landmarks:
                continue

            p_camera = np.asarray(landmark.position_camera, dtype=np.float64)

            # Assuming camera frame == IMU/body frame
            p_world = (x + R @ p_camera)

            self.state.landmarks[landmark_id] = p_world.copy()      # persistent world-frame landmark positions
    
    def _compute_landmark_residuals(self, frame):

        residuals = []
        R = self.state.R
        x = self.state.x

        for landmark in frame.landmarks:
            # Must have a valid 3D measurement
            if (landmark.position_camera is None or landmark.depth <= 0.0 ):
                continue

            landmark_id = landmark.id

            # Only use landmarks already in the observer map
            if landmark_id not in self.state.landmarks:
                continue

            p_world = self.state.landmarks[landmark_id]

            p_camera_measured = np.asarray(landmark.position_camera, dtype=np.float64)

            # Predict where this world landmark should appear
            # in the current camera frame
            p_camera_predicted = (R.T @ (p_world - x))

            residual = p_camera_measured - p_camera_predicted

            residuals.append(
                (
                    landmark_id,
                    p_camera_measured,
                    p_camera_predicted,
                    residual
                )
            )

        return residuals


# Testing math_utils functions
# from .math_utils import skew, so3_exp
# import numpy as np
# print(skew(np.array([1.,2.,3.])))
# print(so3_exp(np.zeros(3)))
'''