"""
Closed-loop simulation harness for the end-effector interaction tasks (Bonus Tasks 1 and 2).

Plant: the Panda in MuJoCo, torque controlled (the menagerie position servos are disabled),
integrated with a physics step sim_dt (default 1 ms):

    M qdd + C dq + G + Fv dq = tau(t) + J_P^T f_ext(t)

Control: zero-order hold. The controller callback runs every n_hold = Ts / sim_dt physics steps
and its torque is held in between. The external force (push + wall) is evaluated at every
physics step from the current hand position, which is the MuJoCo counterpart of the
assignment's "evaluate f_ext at every RK4 stage". The force at the sample instant is passed to
the controller as an ideal force-sensor reading.

The controller is any callable

    ctrl_fn(t, q, dq, f_meas, model, data) -> (tau, info)

with tau (7,) and info a dict of arrays to log (e.g. 'p_des', 'p_c'). The harness does not know
which controller it runs; a controller with its own state (admittance) keeps it in the callback.
info is logged as HELD from the last sample, like tau, so a time-varying reference in the log is
on average Ts/2 old; compare p against the reference re-evaluated at the logged times.
"""
import numpy as np
import mujoco

from envs.pick_scene import PANDA_SCENE_PATH
from planning.ik import geometric_jacobian

N_ARM = 7


def make_sim(q0, sim_dt=0.001):
    """Panda scene with the 7 arm servos turned into pure torque inputs, at rest at q0."""
    model = mujoco.MjModel.from_xml_path(PANDA_SCENE_PATH)
    model.opt.timestep = sim_dt
    for i in range(N_ARM):          # gripper actuator (index 7) is left as is so the fingers hold
        model.actuator_gainprm[i, 0] = 0.0
        model.actuator_biasprm[i, 1] = 0.0
        model.actuator_biasprm[i, 2] = 0.0
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    data.qpos[:N_ARM] = q0
    mujoco.mj_forward(model, data)
    return model, data


def ext_torque(model, data, body, f):
    """Joint torque J_P^T f of a world-frame force f applied at the body origin (from mj_applyFT)."""
    qfrc = np.zeros(model.nv)
    mujoco.mj_applyFT(model, data, np.asarray(f, dtype=float), np.zeros(3), data.xpos[body], body, qfrc)
    return qfrc[:N_ARM]


def wall_force(p, n, s, k_e):
    """One-sided spring wall {x : n^T x > s}: pushes back along -n in proportion to penetration."""
    pen = n @ p - s
    if pen > 0:
        return -k_e*pen*np.asarray(n, dtype=float)
    return np.zeros(3)


def run(ctrl_fn, Ts, T, q0, force_fn=None, wall=None, sim_dt=0.001):
    """Closed-loop run of ctrl_fn with a zero-order hold over Ts.

    force_fn(t) -> (3,) external push, or None.
    wall: dict(n=(3,), s=float, k_e=float), or None.
    Returns a dict of arrays, one row per physics step (t, q, dq, p, R, tau, f_ext, sigma_min,
    plus every key the controller put in info), and the scalars sat_frac, collapsed, n_samples,
    tau_lim, sim_dt, Ts.
    """
    n_hold = int(round(Ts/sim_dt))
    if n_hold < 1 or abs(n_hold*sim_dt - Ts) > 1e-12:
        raise ValueError(f"Ts = {Ts} must be a positive integer multiple of sim_dt = {sim_dt}")

    model, data = make_sim(q0, sim_dt)
    hand = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'hand')
    tau_lim = model.actuator_forcerange[:N_ARM, 1].copy()
    p0 = data.xpos[hand].copy()

    log = {k: [] for k in ('t', 'q', 'dq', 'p', 'R', 'tau', 'f_ext', 'sigma_min')}
    info_held = {}
    tau = np.zeros(N_ARM)
    n_samples = n_sat = 0
    collapsed = False

    for k in range(int(round(T/sim_dt))):
        t = k*sim_dt
        mujoco.mj_step1(model, data)            # kinematics, M, qfrc_bias, qfrc_passive at time t
        q = data.qpos[:N_ARM].copy()
        dq = data.qvel[:N_ARM].copy()
        p = data.xpos[hand].copy()

        f = np.zeros(3) if force_fn is None else np.asarray(force_fn(t), dtype=float)
        if wall is not None:
            f = f + wall_force(p, wall['n'], wall['s'], wall['k_e'])

        if k % n_hold == 0:                     # controller sample: ideal sensor reads f at t_k
            tau, info = ctrl_fn(t, q, dq, f.copy(), model, data)
            tau = np.asarray(tau, dtype=float)
            n_samples += 1
            if np.any(np.abs(tau) >= tau_lim):
                n_sat += 1
            tau = np.clip(tau, -tau_lim, tau_lim)
            info_held = {key: np.array(val, dtype=float, copy=True) for key, val in info.items()}

        # the force changes every step even while tau is held
        data.qfrc_applied[:N_ARM] = tau + (ext_torque(model, data, hand, f) if np.any(f) else 0.0)

        log['t'].append(t)
        log['q'].append(q)
        log['dq'].append(dq)
        log['p'].append(p)
        log['R'].append(data.xmat[hand].reshape(3, 3).copy())
        log['tau'].append(tau.copy())
        log['f_ext'].append(f)
        log['sigma_min'].append(np.linalg.svd(geometric_jacobian(q), compute_uv=False)[-1])
        for key, val in info_held.items():
            log.setdefault(key, []).append(val)

        mujoco.mj_step2(model, data)
        if not np.all(np.isfinite(data.qpos)) or np.linalg.norm(p - p0) > 1.0:
            collapsed = True
            break

    out = {k: np.array(v) for k, v in log.items()}
    out.update(sat_frac=n_sat/max(n_samples, 1), collapsed=collapsed, n_samples=n_samples,
               tau_lim=tau_lim, sim_dt=sim_dt, Ts=Ts)
    return out


def rmse(t, p_des, p, t0, t1):
    """RMSE of ||p_des - p|| over t0 <= t <= t1."""
    w = (t >= t0) & (t <= t1)
    return np.sqrt(np.mean(np.sum((p_des[w] - p[w])**2, axis=1)))
