"""
Closed-loop harness for the VFAL peg-in-movable-hole scene (envs/vfal_scene.py).

Three clocks, like the real system in the paper (Sec. IV-A: control and force at 125 Hz, force
averaged from a 250 Hz sensor, vision at 20 Hz):

  1 kHz   physics step. The inner workspace controller tracks the current peg-tip reference
          (the robot's own position controller). Between outer samples the reference is
          extrapolated with the commanded velocity, p_ref + v_ref (t - t_k), which is what a
          position controller that accepts a target velocity does. The base servo follows
          base_traj(t).
  250 Hz  F/T sample: gravity-compensated (the peg's weight is removed analytically for the
          current orientation) and sign-flipped, so it is the contact wrench ON the peg, world
          frame, about the F/T site.
  125 Hz  outer_fn(obs) -> (p_ref, v_ref, info). The approach logic and, later, VFAL. obs holds
          the mean of the last two F/T samples and the vision messages released since the last
          call.
  20 Hz   camera: render peg_cam, segment the magenta marker, back-project its centroid onto the
          marker plane, subtract the marker offset -> hole_top estimate. The message is stamped
          with its capture time t0 and released to outer_fn only at t0 + latency.

obs['truth'] carries the true hole pose and velocity for logging and cheat baselines only; a
controller under test must not read it.
"""
import time
from collections import deque

import numpy as np
import mujoco

from envs import vfal_scene as vs
from control.workspace_controller import WorkspaceController
from perception.detector import camera_intrinsics, pixel_to_plane

N = vs.N_ARM
G = 9.81


# ------------------------------------------------------------------------------- base motions
def _clip(y):
    return float(np.clip(y, -vs.BASE_RANGE + 0.005, vs.BASE_RANGE - 0.005))


def base_still(y0=0.0):
    return lambda t: _clip(y0)


def base_const_velocity(v, y0=0.0, t_start=0.0):
    return lambda t: _clip(y0 + v*max(t - t_start, 0.0))


def base_back_and_forth(amplitude, speed, t_start=0.0):
    """Triangle wave between -amplitude and +amplitude at constant speed, starting at 0."""
    period = 4*amplitude/speed
    def f(t):
        s = (max(t - t_start, 0.0) + period/4) % period       # phase so that f(t_start) = 0
        y = -amplitude + speed*s if s < period/2 else 3*amplitude - speed*s
        return _clip(y)
    return f


def base_sine(amplitude, freq, t_start=0.0):
    return lambda t: _clip(amplitude*np.sin(2*np.pi*freq*max(t - t_start, 0.0)))


def base_shift(v1, t_shift, v2, y0=0.0, t_start=0.0):
    """Constant velocity v1, then v2 from t_shift on (a 'target motion shift')."""
    def f(t):
        t = max(t - t_start, 0.0)
        ts = max(t_shift - t_start, 0.0)
        return _clip(y0 + v1*min(t, ts) + v2*max(t - ts, 0.0))
    return f


# ------------------------------------------------------------------------------------ sensing
def ft_gravity_bias(model, data):
    """World-frame F/T reading (hand on peg) that the peg's weight alone produces, about ft_site."""
    m = model.body('peg').mass[0]
    r = data.body('peg').xipos - data.site('ft_site').xpos       # COM relative to the sensor
    f = np.array([0.0, 0.0, m*G])                                # hand holds the peg up
    return np.concatenate([f, np.cross(r, f)])


def contact_wrench(model, data):
    """Contact wrench ON the peg, world frame, about ft_site (gravity-compensated, sign-flipped)."""
    return -(vs.ft_world(model, data) - ft_gravity_bias(model, data))


class MarkerCamera:
    """peg_cam + magenta-marker detector. Returns the hole_top estimate or None."""

    def __init__(self, model, width=640, height=480):
        self.r = mujoco.Renderer(model, height, width)
        self.K = camera_intrinsics(model, 'peg_cam', height, width)
        self.z_marker = vs.HOLE_TOP_Z + 0.001
        self.last_rgb = None
        self.last_uv = None

    def detect(self, model, data):
        self.r.update_scene(data, 'peg_cam')
        rgb = self.r.render()
        self.last_rgb = rgb
        c = rgb.astype(np.int16)
        mask = (c[..., 0] > 150) & (c[..., 2] > 150) & (c[..., 1] < 90)
        n = int(mask.sum())
        if n < 20:
            self.last_uv = None
            return None, n
        v, u = np.nonzero(mask)
        uv = (u.mean() + 0.5, v.mean() + 0.5)
        self.last_uv = uv
        p = pixel_to_plane(uv[0], uv[1], self.K, model, data, 'peg_cam', self.z_marker)
        if p is None:
            return None, n
        # marker is MARKER_X along base x (the base does not rotate) and 1 mm above the top face
        return p - np.array([vs.MARKER_X, 0.0, 0.001]), n

    def close(self):
        self.r.close()


# ------------------------------------------------------------------------------------ harness
def default_inner(q_null):
    kp, kr, kn = 400.0, 400.0, 10.0
    return WorkspaceController(kp*np.eye(3), kr*np.eye(3), 2*np.sqrt(kp)*np.eye(3),
                               2*np.sqrt(kr)*np.eye(3), Kn=kn*np.eye(7),
                               Dn=2*np.sqrt(kn)*np.eye(7), q_null=q_null,
                               compensation_passive=True)


def run_vfal(outer_fn, T, q0, base_traj, Ts=0.008, cam_dt=0.05, latency=0.1, sim_dt=0.001,
             ft_dt=0.004, inner=None, snap_times=(), snap_cam=None, cam_frames_at=()):
    """Run the closed loop for T seconds.

    outer_fn(obs) -> (p_ref (3,), v_ref (3,), info dict). obs keys: t, q, dq, tip, tip_vel, R,
    ft (6, mean of the last two 250 Hz samples), vision (list of messages released since the last
    call, each dict(t0, t_release, p, n_px)), truth (dict(hole, hole_vel), logging/cheat only).

    snap_times: sim times at which to render the free camera snap_cam (dict lookat, distance,
    azimuth, elevation). cam_frames_at: capture times (s) at which to keep the peg_cam image and
    detected centroid.
    """
    n_outer = int(round(Ts/sim_dt))
    n_cam = int(round(cam_dt/sim_dt))
    n_ft = int(round(ft_dt/sim_dt))
    for name, n, per in (('Ts', n_outer, Ts), ('cam_dt', n_cam, cam_dt), ('ft_dt', n_ft, ft_dt)):
        if n < 1 or abs(n*sim_dt - per) > 1e-12:
            raise ValueError(f"{name} = {per} must be a positive multiple of sim_dt = {sim_dt}")

    y0 = base_traj(0.0)
    model, data = vs.make_vfal_sim(q0, sim_dt, base_y0=y0)
    inner = inner or default_inner(q0)
    cam = MarkerCamera(model)
    act = model.actuator('base_act').id
    jb = model.joint('base_y')
    base_qadr, base_vadr = jb.qposadr[0], jb.dofadr[0]
    peg_geom = model.geom('peg_geom').id

    free = None
    if snap_times:
        free = mujoco.Renderer(model, 540, 720)
        fcam = mujoco.MjvCamera()
        fcam.lookat[:] = snap_cam['lookat']
        fcam.distance = snap_cam['distance']
        fcam.azimuth = snap_cam['azimuth']
        fcam.elevation = snap_cam['elevation']
    snap_k = {int(round(s/sim_dt)) for s in snap_times}
    frame_k = {int(round(s/sim_dt)) for s in cam_frames_at}

    pending = deque()                      # vision messages not yet released
    ft_buf = deque(maxlen=2)
    p_ref = data.site('peg_tip').xpos.copy()
    v_ref = np.zeros(3)
    t_ref = 0.0
    info_held = {}

    log = {k: [] for k in ('t', 'tip', 'p_ref', 'v_ref', 'hole', 'hole_vel', 'base', 'base_cmd',
                           'ft', 'n_contact', 'tau')}
    out_log = {k: [] for k in ('t', 'ft')}
    msgs_all, snaps, cam_frames = [], [], []
    n_calls = 0
    collapsed = False
    wall0 = time.perf_counter()

    for k in range(int(round(T/sim_dt))):
        t = k*sim_dt
        data.ctrl[act] = base_traj(t)
        mujoco.mj_step1(model, data)

        hole = data.site('hole_top').xpos.copy()
        hole_vel = np.array([0.0, data.qvel[base_vadr], 0.0])

        if k % n_ft == 0:
            ft_buf.append(contact_wrench(model, data))

        if k % n_cam == 0:
            p_est, n_px = cam.detect(model, data)
            pending.append(dict(t0=t, t_release=t + latency, p=p_est, n_px=n_px, true=hole.copy()))
            if k in frame_k:
                cam_frames.append(dict(t=t, rgb=cam.last_rgb.copy(), uv=cam.last_uv,
                                       p=p_est, true=hole.copy()))

        q, dq = data.qpos[:N].copy(), data.qvel[:N].copy()
        if k % n_outer == 0:
            released = []
            while pending and pending[0]['t_release'] <= t + 1e-12:
                released.append(pending.popleft())
            msgs_all.extend(released)
            J = np.zeros((3, model.nv))
            mujoco.mj_jacSite(model, data, J, None, model.site('peg_tip').id)
            obs = dict(t=t, q=q, dq=dq, tip=data.site('peg_tip').xpos.copy(),
                       tip_vel=J[:, :N] @ dq, R=data.site('peg_tip').xmat.reshape(3, 3).copy(),
                       ft=np.mean(ft_buf, axis=0), vision=released,
                       truth=dict(hole=hole, hole_vel=hole_vel))
            p_ref, v_ref, info = outer_fn(obs)
            p_ref = np.asarray(p_ref, dtype=float)
            v_ref = np.asarray(v_ref, dtype=float)
            t_ref = t
            info_held = {key: np.array(val, dtype=float, copy=True) for key, val in info.items()}
            n_calls += 1
            out_log['t'].append(t)
            out_log['ft'].append(obs['ft'])

        p_cmd = p_ref + v_ref*(t - t_ref)
        tau, _, _ = inner.compute_torque(q, dq, vs.hand_target_for_tip(p_cmd), vs.R_DOWN,
                                         np.r_[v_ref, 0, 0, 0], None, model, data)
        data.qfrc_applied[:N] = tau

        n_con = sum(peg_geom in (data.contact[i].geom1, data.contact[i].geom2)
                    for i in range(data.ncon))
        log['t'].append(t)
        log['tip'].append(data.site('peg_tip').xpos.copy())
        log['p_ref'].append(p_cmd)
        log['v_ref'].append(v_ref)
        log['hole'].append(hole)
        log['hole_vel'].append(hole_vel)
        log['base'].append(data.qpos[base_qadr])
        log['base_cmd'].append(data.ctrl[act])
        log['ft'].append(ft_buf[-1])
        log['n_contact'].append(n_con)
        log['tau'].append(tau)
        for key, val in info_held.items():
            log.setdefault(key, []).append(val)

        if k in snap_k:
            free.update_scene(data, fcam)
            snaps.append(dict(t=t, rgb=free.render().copy()))

        mujoco.mj_step2(model, data)
        if not np.all(np.isfinite(data.qpos)):
            collapsed = True
            break

    wall = time.perf_counter() - wall0
    cam.close()
    if free is not None:
        free.close()
    out = {k: np.array(v) for k, v in log.items()}
    out['outer_t'] = np.array(out_log['t'])
    out['outer_ft'] = np.array(out_log['ft'])
    out.update(msgs=msgs_all, pending=list(pending), snaps=snaps, cam_frames=cam_frames,
               n_calls=n_calls, collapsed=collapsed, wall_time=wall, T=T, Ts=Ts, cam_dt=cam_dt,
               latency=latency, sim_dt=sim_dt, model=model)
    return out
