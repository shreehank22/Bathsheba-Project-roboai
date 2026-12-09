"""
Verification of WorkspaceController (Bonus Task 1, workspace computed torque control).

Controller law under test:

    a   = xdd_d + K_D (xd_d - J dq) + K_P e,      e = [p_d - p; log(R_d R^T)]
    tau = J^T [Lambda (a - Jdot dq) - [f_ext; 0]] + h + N^T (Kn (q_null - q) - Dn dq)
    Lambda = (J M^-1 J^T)^-1,  N = I - M^-1 J^T Lambda J,  h = qfrc_bias - qfrc_passive

Every check compares the controller against quantities taken from MuJoCo directly
(mj_jac, mj_jacDot, mj_applyFT, mj_fullM), not from planning/fk.py or planning/ik.py,
so a bug in our kinematics cannot hide behind the same bug in the reference.
The 7x7 arm block of M is used throughout, i.e. the finger joints are treated as
fixed, which is the same model the controller uses.

1. Unit checks (no time stepping):
   U0  fk position / geometric_jacobian agree with MuJoCo at the hand body (to 1e-10);
       the rotation only to ~3e-8, because the MJCF hand quaternion is written to 8 digits,
       so the reference pose error in U3/U5 uses fk (J, Jdot, M, h stay MuJoCo's)
   U1  jacobian_dot agrees with mj_jacDot
   U2  on target, at rest, a_d = 0, q_null = q:  tau = qfrc_bias (gravity only)
   U3  J qdd + Jdot dq = a, with qdd = M^-1 (tau - h)  (exact task acceleration)
   U4  J M^-1 (tau(q_null1) - tau(q_null2)) = 0       (posture term invisible to the task)
       plus an INFO row showing the same quantity with N instead of N^T is not zero
   U5  with f_ext applied to the plant through mj_applyFT and passed to the controller,
       J qdd + Jdot dq = a still holds                 (force cancellation)
   U6  constructor guards raise ValueError

2. Closed-loop checks (envs/interaction_scene.run: Ts = 0.01 s zero-order hold, 1 ms physics):
   W1  constant target 1 cm along +x from the start pose. The ideal closed loop is
       e_dd + 20 e_d + 100 e = 0 (critically damped, omega_n = 10), so with e(0) = e0, e_d(0) = 0
           e_x(t) = e0 (1 + 10 t) exp(-10 t)   ->  0.736, 0.199, 0.040 of e0 at 0.1, 0.3, 0.5 s
       with no overshoot and no motion on the other axes (y, z, rotation). The hold moves the
       response ~2% of e0 AHEAD of the continuous solution (each held command uses the error from
       the start of the sample, larger than the error during the hold), so the judged prediction
       is the sampled-data one: the ideal task-space loop with a_k held over Ts (sampled_axis),
       with tolerance 1% of e0. The continuous values are shown alongside.
   W2  the Bonus 1 circle (eq. 2 moved to the Panda): c = p0 - (0.05, 0, 0), r = 0.05 m,
       period 5 s, two revolutions, R_d = R0, starting at rest with p_d(0) = p0.
       Start-up: e(0) = 0 but e_d(0) = (0, r Omega, 0) because the arm starts at rest, so
           e_y(t) = r Omega t exp(-10 t),  peak r Omega / (10 e) = 2.31 mm at t = 0.1 s
       in continuous time; the sampled-data loop predicts 2.153 mm at 0.094 s (judged, 2%).
       Steady tracking (5-10 s): e = 0 in continuous time; the hold leaves a few hundredths of a
       mm, so the RMSE bound is 0.1 mm. It is that tight on purpose: dropping xdd_d or Jdot dq
       would leave ~0.8 mm, which a 1 mm bound would let through.
       The harness logs p_des as held from the last sample (Ts/2 old on average), which on the
       circle reads as a fake 0.31 mm along-path error, so W2 re-evaluates the reference at the
       logged times before computing the error.

Run:  python scripts/test_control_planning/test13_workspace_verification.py [--show]
"""
import os
import sys
import argparse

PROJECT_ROOT = os.environ.get("PROJECT_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import mujoco

from control.workspace_controller import WorkspaceController
from envs.interaction_scene import run, rmse
from planning.circle_trajectory import CircleTrajectory
from planning.fk import fk
from planning.ik import geometric_jacobian, jacobian_dot, log_SO3

MODEL_PATH = os.path.join(os.environ.get('MUJOCO_MENAGERIE', os.path.expanduser('~/mujoco_menagerie')),
                          'franka_emika_panda', 'scene.xml')

N_ARM = 7
Q_HOME = np.array([0.0, -np.pi/4, 0.0, -3*np.pi/4, 0.0, np.pi/2, np.pi/4])

# Bonus 1 gains: omega_n = 10 rad/s, zeta = 1 on every task axis
KP, DP = 100.0, 20.0
KN = 10.0
N_RANDOM = 5            # random states per identity check
F_TEST = np.array([0.0, 0.0, -2.0])     # Scenario A push magnitude [N]
TOL_EXACT = 1e-10       # identities with no matrix inversion in the loop
TOL_DYN = 1e-8          # identities that pass through Lambda and M^-1

# closed loop
TS = 0.01               # controller sample time [s] (zero-order hold)
OMEGA_N = np.sqrt(KP)   # 10 rad/s; DP = 2 sqrt(KP) gives zeta = 1
W1_OFFSET = np.array([0.01, 0.0, 0.0])  # W1 target offset from the start pose [m]
W1_T = 1.5              # W1 duration [s]
W1_TIMES = (0.1, 0.3, 0.5)
W1_TOL = 0.01           # fraction of e0, against the sampled-data prediction
CIRCLE_R = 0.05         # W2 circle radius [m]
CIRCLE_PERIOD = 5.0     # W2 circle period [s]
W2_T = 10.0             # two revolutions
W2_RMSE_WINDOW = (5.0, 10.0)
W2_RMSE_BOUND = 1e-4    # [m]; missing xdd_d or Jdot dq would give ~8e-4
W2_PEAK_TOL = 0.02      # fraction of the sampled-data start-up peak

results = []            # rows of (test, prediction, result, status)


def record(test, prediction, result, ok):
    """ok=None marks an informational row that is reported but not judged."""
    results.append((test, prediction, result, "INFO" if ok is None else ("PASS" if ok else "FAIL")))


# ---------------------------------------------------------------- helpers

def make_sim():
    model = mujoco.MjModel.from_xml_path(MODEL_PATH)
    data = mujoco.MjData(model)
    return model, data


def set_state(model, data, q, dq):
    """Arm at (q, dq), fingers at rest at their reset position; recompute everything the controller reads."""
    mujoco.mj_resetData(model, data)
    data.qpos[:N_ARM] = q
    data.qvel[:N_ARM] = dq
    mujoco.mj_forward(model, data)


def make_controller(q_null=Q_HOME, passive=True):
    I3 = np.eye(3)
    return WorkspaceController(KP*I3, KP*I3, DP*I3, DP*I3,
                               Kn=KN*np.eye(N_ARM), Dn=2*np.sqrt(KN)*np.eye(N_ARM),
                               q_null=q_null, compensation_passive=passive)


def hand_id(model):
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'hand')


def mj_arm_mass(model, data):
    M = np.zeros((model.nv, model.nv))
    mujoco.mj_fullM(model, data, M)
    return M[:N_ARM, :N_ARM]


def mj_jacobian(model, data, body):
    jp, jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    mujoco.mj_jac(model, data, jp, jr, data.xpos[body], body)
    return np.vstack([jp, jr])[:, :N_ARM]


def mj_jacobian_dot(model, data, body):
    jp, jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    mujoco.mj_jacDot(model, data, jp, jr, data.xpos[body], body)
    return np.vstack([jp, jr])[:, :N_ARM]


def mj_ext_torque(model, data, body, force):
    """Joint torque of a world-frame force applied at the hand body origin (the controlled point)."""
    qfrc = np.zeros(model.nv)
    mujoco.mj_applyFT(model, data, force, np.zeros(3), data.xpos[body], body, qfrc)
    return qfrc[:N_ARM]


def random_case(rng):
    """Random arm state and random targets near the current hand pose."""
    q = Q_HOME + 0.3*rng.standard_normal(N_ARM)
    dq = rng.standard_normal(N_ARM)
    T = fk(q)
    p_des = T[:3, 3] + 0.01*rng.standard_normal(3)
    R_des = T[:3, :3]
    v_des = rng.standard_normal(6)
    a_des = rng.standard_normal(6)
    return q, dq, p_des, R_des, v_des, a_des


def reference_accel(model, data, body, ctrl, p_des, R_des, v_des, a_des):
    """The task acceleration a the law should produce. The pose error uses fk, because the MJCF
    hand quaternion is stored to 8 digits and MuJoCo's hand rotation differs from the exact one by
    ~3e-8 (U0b); K_P would turn that into ~3e-6 of apparent error. J is MuJoCo's."""
    T = fk(data.qpos[:N_ARM])
    p, R = T[:3, 3], T[:3, :3]
    J = mj_jacobian(model, data, body)
    e = np.r_[p_des - p, log_SO3(R_des @ R.T)]
    e_dot = v_des - J @ data.qvel[:N_ARM]
    return a_des + ctrl.K_D @ e_dot + ctrl.K_P @ e


def task_accel(model, data, body, tau, f=None):
    """J qdd + Jdot dq of the plant M qdd + h = tau + J_P^T f, all from MuJoCo."""
    M = mj_arm_mass(model, data)
    h = data.qfrc_bias[:N_ARM] - data.qfrc_passive[:N_ARM]
    rhs = tau - h
    if f is not None:
        rhs = rhs + mj_ext_torque(model, data, body, f)
    qdd = np.linalg.solve(M, rhs)
    dq = data.qvel[:N_ARM]
    return mj_jacobian(model, data, body) @ qdd + mj_jacobian_dot(model, data, body) @ dq


# ================================================================ 1. unit checks

def unit_checks():
    model, data = make_sim()
    hand = hand_id(model)
    rng = np.random.default_rng(0)
    cases = [random_case(rng) for _ in range(N_RANDOM)]

    # U0: our kinematics agree with MuJoCo (so MuJoCo is a valid independent reference below)
    err, err_R = 0.0, 0.0
    for q, dq, *_ in cases:
        set_state(model, data, q, dq)
        T = fk(q)
        err = max(err, np.abs(T[:3, 3] - data.xpos[hand]).max(),
                  np.abs(geometric_jacobian(q) - mj_jacobian(model, data, hand)).max())
        err_R = max(err_R, np.abs(T[:3, :3] - data.xmat[hand].reshape(3, 3)).max())
    record("U0 fk position / geometric_jacobian vs MuJoCo 'hand'", f"~0 (<{TOL_EXACT:g})", f"{err:.1e}",
           err < TOL_EXACT)
    record("U0b fk rotation vs MuJoCo (MJCF quat has 8 digits)", "~0 (<1e-6)", f"{err_R:.1e}", err_R < 1e-6)

    # U1: analytic Jdot against mj_jacDot
    err = 0.0
    for q, dq, *_ in cases:
        set_state(model, data, q, dq)
        err = max(err, np.abs(jacobian_dot(q, dq) - mj_jacobian_dot(model, data, hand)).max())
    record("U1 jacobian_dot vs mj_jacDot", f"~0 (<{TOL_EXACT:g})", f"{err:.1e}", err < TOL_EXACT)

    # U2: on target, at rest, a_d = 0, q_null = q  ->  tau = qfrc_bias (pure gravity)
    set_state(model, data, Q_HOME, np.zeros(N_ARM))
    T0 = fk(Q_HOME)
    ctrl = make_controller(q_null=Q_HOME)
    tau, e_p, e_r = ctrl.compute_torque(Q_HOME, np.zeros(N_ARM), T0[:3, 3], T0[:3, :3],
                                        np.zeros(6), np.zeros(6), model, data)
    err = np.abs(tau - data.qfrc_bias[:N_ARM]).max()
    record("U2 at q_d, rest: |tau - qfrc_bias|", f"~0 (<{TOL_EXACT:g})", f"{err:.1e}", err < TOL_EXACT)
    record("U2b returned errors e_p, e_r at target", f"~0 (<{TOL_EXACT:g})",
           f"{max(np.abs(e_p).max(), np.abs(e_r).max()):.1e}", max(np.abs(e_p).max(), np.abs(e_r).max()) < TOL_EXACT)

    # U3: exact task acceleration J qdd + Jdot dq = a
    err, a_mag, sig = 0.0, 0.0, np.inf
    ctrl = make_controller()
    for q, dq, p_des, R_des, v_des, a_des in cases:
        set_state(model, data, q, dq)
        tau, _, _ = ctrl.compute_torque(q, dq, p_des, R_des, v_des, a_des, model, data)
        a_ref = reference_accel(model, data, hand, ctrl, p_des, R_des, v_des, a_des)
        err = max(err, np.abs(task_accel(model, data, hand, tau) - a_ref).max())
        a_mag = max(a_mag, np.abs(a_ref).max())
        sig = min(sig, np.linalg.svd(mj_jacobian(model, data, hand), compute_uv=False)[-1])
    record("U3 J qdd + Jdot dq = a  (random states)", f"~0 (<{TOL_DYN:g})",
           f"{err:.1e}  (max |a| {a_mag:.1f})", err < TOL_DYN)
    record("U3 info: smallest sigma_min(J) over the states", "away from 0", f"{sig:.3f}", None)

    # U4: posture term produces no task acceleration
    err, dtau, err_wrong = 0.0, 0.0, 0.0
    c1, c2 = make_controller(q_null=Q_HOME), make_controller(q_null=Q_HOME + 0.2)
    for q, dq, p_des, R_des, v_des, a_des in cases:
        set_state(model, data, q, dq)
        t1, _, _ = c1.compute_torque(q, dq, p_des, R_des, v_des, a_des, model, data)
        t2, _, _ = c2.compute_torque(q, dq, p_des, R_des, v_des, a_des, model, data)
        M = mj_arm_mass(model, data)
        J = mj_jacobian(model, data, hand)
        err = max(err, np.abs(J @ np.linalg.solve(M, t1 - t2)).max())
        dtau = max(dtau, np.linalg.norm(t1 - t2))
        # negative control: the same change of posture torque projected with N instead of N^T
        Lam = np.linalg.inv(J @ np.linalg.solve(M, J.T))
        N = np.eye(N_ARM) - np.linalg.solve(M, J.T) @ Lam @ J
        d_tau0 = c1.Kn @ (c1.q_null - c2.q_null)
        err_wrong = max(err_wrong, np.abs(J @ np.linalg.solve(M, N @ d_tau0)).max())
    record("U4 J M^-1 (tau(q_null1) - tau(q_null2))", f"~0 (<{TOL_DYN:g})", f"{err:.1e}", err < TOL_DYN)
    record("U4 info: |delta tau| from the posture change", "O(1) N.m, not 0", f"{dtau:.2f} N.m", dtau > 1e-3)
    record("U4 info: same with N instead of N^T (bug)", "clearly nonzero", f"{err_wrong:.2e}", None)

    # U5: measured force passed to the controller is cancelled exactly
    err, push = 0.0, 0.0
    for q, dq, p_des, R_des, v_des, a_des in cases:
        set_state(model, data, q, dq)
        tau, _, _ = ctrl.compute_torque(q, dq, p_des, R_des, v_des, a_des, model, data, f_ext=F_TEST)
        a_ref = reference_accel(model, data, hand, ctrl, p_des, R_des, v_des, a_des)
        err = max(err, np.abs(task_accel(model, data, hand, tau, f=F_TEST) - a_ref).max())
        # without passing f_ext the push leaks in as Lambda^-1 [f; 0]
        tau_nc, _, _ = ctrl.compute_torque(q, dq, p_des, R_des, v_des, a_des, model, data)
        push = max(push, np.abs(task_accel(model, data, hand, tau_nc, f=F_TEST) - a_ref).max())
    record(f"U5 f_ext = {F_TEST.tolist()} N cancelled: J qdd + Jdot dq = a", f"~0 (<{TOL_DYN:g})",
           f"{err:.1e}", err < TOL_DYN)
    record("U5 info: same push without f_ext passed", "Lambda^-1 [f;0], nonzero", f"{push:.3f} m/s^2", push > 1e-3)

    # U6: constructor guards
    I3 = np.eye(3)
    guards = []
    for kwargs in (dict(q_null=Q_HOME),                                          # no Kn, Dn
                   dict(Kn=np.eye(N_ARM), Dn=np.eye(N_ARM), q_null=np.zeros(6))):  # wrong shape
        try:
            WorkspaceController(I3, I3, I3, I3, **kwargs)
            guards.append(False)
        except ValueError:
            guards.append(True)
    no_null = WorkspaceController(I3, I3, I3, I3)
    record("U6 guards: q_null w/o gains, wrong shape -> ValueError; none -> q_null is None",
           "True, True, True", f"{guards[0]}, {guards[1]}, {no_null.q_null is None}",
           all(guards) and no_null.q_null is None)


# ================================================================ 2. closed-loop checks

def make_ws_callback(ctrl, ref_fn):
    """Harness callback for the workspace controller; ref_fn(t) -> p_d, v_d (6,), a_d (6,), R_d."""
    def cb(t, q, dq, f_meas, model, data):
        p_d, v_d, a_d, R_d = ref_fn(t)
        tau, _, _ = ctrl.compute_torque(q, dq, p_d, R_d, v_d, a_d, model, data)
        return tau, {'p_des': p_d}
    return cb


def run_ok(tag, log):
    """Record the sanity row; False means the run is broken and its other rows are skipped."""
    ok = (not log['collapsed']) and log['sat_frac'] == 0.0
    record(f"{tag} run sane: no collapse, no torque saturation", "collapsed False, sat 0%",
           f"collapsed {log['collapsed']}, sat {log['sat_frac']*100:.1f}%", ok)
    return ok


def at(log, t):
    """Index of the first logged step at or after time t."""
    return int(np.searchsorted(log['t'], t - 1e-9))


def sampled_axis(ref, T, Ts=TS, dt=0.001, x0=0.0, v0=0.0):
    """Sampled-data prediction for one task axis: the ideal closed loop xdd = a_k with
    a_k = xdd_d(t_k) + Kd (xd_d(t_k) - v_k) + Kp (x_d(t_k) - x_k) held over each Ts, integrated
    exactly (constant acceleration) on the harness's 1 ms grid. ref(t) -> (x_d, xd_d, xdd_d).
    Returns t and e = x_d(t) - x(t)."""
    n_hold = int(round(Ts/dt))
    x, v, a = x0, v0, 0.0
    t_log, e_log = [], []
    for k in range(int(round(T/dt))):
        t = k*dt
        xd, vd, ad = ref(t)
        if k % n_hold == 0:
            a = ad + DP*(vd - v) + KP*(xd - x)
        t_log.append(t)
        e_log.append(xd - x)
        x, v = x + v*dt + 0.5*a*dt**2, v + a*dt
    return np.array(t_log), np.array(e_log)


def scenario_w1():
    """W1: 1 cm step along x, constant target, compared with the critically damped solution."""
    T0 = fk(Q_HOME)
    p0, R0 = T0[:3, 3], T0[:3, :3]
    p_d = p0 + W1_OFFSET
    e0 = W1_OFFSET[0]

    # prediction first: continuous e_x(t) = e0 (1 + w t) exp(-w t), and the same loop with the
    # commanded acceleration held over Ts (the judged prediction)
    cont = {t: (1 + OMEGA_N*t)*np.exp(-OMEGA_N*t) for t in W1_TIMES}
    t_s, e_s = sampled_axis(lambda t: (e0, 0.0, 0.0), W1_T)
    pred = {t: e_s[np.searchsorted(t_s, t - 1e-9)]/e0 for t in W1_TIMES}

    ref = lambda t: (p_d, np.zeros(6), np.zeros(6), R0)
    log = run(make_ws_callback(make_controller(q_null=Q_HOME), ref), TS, W1_T, Q_HOME)
    log['e'] = log['p_des'] - log['p']
    log['e_r'] = np.array([log_SO3(R0 @ R.T) for R in log['R']])
    log['pred_t'] = log['t']
    log['pred_ex'] = e0*(1 + OMEGA_N*log['t'])*np.exp(-OMEGA_N*log['t'])
    log['pred_ex_zoh'] = np.interp(log['t'], t_s, e_s)
    if not run_ok("W1", log):
        return log

    for t in W1_TIMES:
        ratio = log['e'][at(log, t), 0]/e0
        record(f"W1 e_x/e0 at t = {t:.1f} s (sampled-data; continuous {cont[t]:.3f})",
               f"{pred[t]:.4f} +/- {W1_TOL:.2f}", f"{ratio:.4f}", abs(ratio - pred[t]) < W1_TOL)
    ex_min = log['e'][:, 0].min()/e0
    record("W1 no overshoot: min e_x/e0", ">= -0.01", f"{ex_min:.4f}", ex_min >= -0.01)
    off = np.abs(log['e'][:, 1:]).max()
    record("W1 straight line: max |e_y|, |e_z|", f"< {0.01*e0*1e3:.2f} mm (1% of e0)", f"{off*1e3:.4f} mm",
           off < 0.01*e0)
    er = np.linalg.norm(log['e_r'], axis=1).max()
    record("W1 no tilt: max |e_r|", "< 1 mrad", f"{er*1e3:.4f} mrad", er < 1e-3)
    return log


def scenario_w2():
    """W2: the Bonus 1 circle, two revolutions, starting at rest on the circle."""
    T0 = fk(Q_HOME)
    p0, R0 = T0[:3, 3], T0[:3, :3]
    circle = CircleTrajectory(p0 - np.array([CIRCLE_R, 0.0, 0.0]), CIRCLE_R, CIRCLE_PERIOD,
                              "counterclockwise", W2_T, R0)
    Omega = 2*np.pi/CIRCLE_PERIOD

    # prediction first: start-up lag from the velocity mismatch, continuous e_y = v0 t exp(-w t),
    # and the sampled-data version of the y axis (the judged prediction)
    v0 = CIRCLE_R*Omega
    peak_cont = v0/(OMEGA_N*np.e)
    y_ref = lambda t: (CIRCLE_R*np.sin(Omega*t), CIRCLE_R*Omega*np.cos(Omega*t), -CIRCLE_R*Omega**2*np.sin(Omega*t))
    t_s, e_s = sampled_axis(y_ref, 0.5)
    i_s = np.argmax(np.abs(e_s))
    peak_pred, t_peak_pred = np.abs(e_s[i_s]), t_s[i_s]

    log = run(make_ws_callback(make_controller(q_null=Q_HOME), circle.evaluate), TS, W2_T, Q_HOME)
    # the harness logs p_des as held from the last sample (on average Ts/2 old); the tracking
    # error must compare p with the reference at the same instant, so re-evaluate it at each t
    log['p_des'] = np.array([circle.evaluate(ti)[0] for ti in log['t']])
    log['e'] = log['p_des'] - log['p']
    log['e_r'] = np.array([log_SO3(R0 @ R.T) for R in log['R']])
    log['center'], log['p0'] = circle.center, p0
    log['pred_ey'] = v0*log['t']*np.exp(-OMEGA_N*log['t'])
    if not run_ok("W2", log):
        return log

    e_start = np.linalg.norm(log['e'][0])
    record("W2 start error |p_d(0) - p(0)|", "~0 (<1e-9 m)", f"{e_start:.1e} m", e_start < 1e-9)

    early = log['t'] < 0.5
    i_pk = np.argmax(np.abs(log['e'][early, 1]))
    peak, t_peak = np.abs(log['e'][i_pk, 1]), log['t'][i_pk]
    record(f"W2 start-up peak |e_y| (sampled-data; continuous {peak_cont*1e3:.3f} mm)",
           f"{peak_pred*1e3:.3f} mm +/- {W2_PEAK_TOL*100:.0f}%",
           f"{peak*1e3:.3f} mm ({(peak/peak_pred - 1)*100:+.1f}%)", abs(peak/peak_pred - 1) < W2_PEAK_TOL)
    record("W2 time of the start-up peak", f"{t_peak_pred:.3f} +/- 0.005 s", f"{t_peak:.3f} s",
           abs(t_peak - t_peak_pred) < 0.005)

    r = rmse(log['t'], log['p_des'], log['p'], *W2_RMSE_WINDOW)
    log['rmse'] = r
    record(f"W2 RMSE |p_d - p| over {W2_RMSE_WINDOW[0]:g}-{W2_RMSE_WINDOW[1]:g} s",
           f"< {W2_RMSE_BOUND*1e3:.2f} mm (hold effect only)", f"{r*1e3:.4f} mm", r < W2_RMSE_BOUND)
    er = np.linalg.norm(log['e_r'], axis=1).max()
    record("W2 max |e_r|", "< 1 mrad", f"{er*1e3:.4f} mrad", er < 1e-3)
    s_min = log['sigma_min'].min()
    record("W2 min sigma_min(J) along the run", f"> 0.15 (start {log['sigma_min'][0]:.3f})", f"{s_min:.4f}",
           s_min > 0.15)
    ratio = (np.abs(log['tau']).max(axis=0)/log['tau_lim'])
    record("W2 info: max |tau_j| as % of limit", "reported",
           f"{ratio.max()*100:.1f}% on joint {np.argmax(ratio) + 1}", None)
    return log


def closed_loop_checks():
    return dict(w1=scenario_w1(), w2=scenario_w2())


def plot(logs, show):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(3, 3, figsize=(16, 13.5))
    ax = axs[0]

    w1 = logs['w1']
    e0 = W1_OFFSET[0]
    a = ax[0]
    a.plot(w1['t'], w1['e'][:, 0]*1e3, label="MuJoCo, Ts = 0.01 s")
    a.plot(w1['t'], w1['pred_ex']*1e3, "--", label="continuous e0 (1 + 10t) exp(-10t)")
    a.plot(w1['t'], w1['pred_ex_zoh']*1e3, ":", color="k", label="sampled-data (Ts hold)")
    for t in W1_TIMES:
        a.axvline(t, color="k", lw=0.5, ls=":")
    a.set(title="W1: 1 cm step along x", xlabel="t [s]", ylabel="e_x [mm]")

    a = ax[1]
    a.plot(w1['t'], (w1['e'][:, 0] - w1['pred_ex'])/e0*100, label="vs continuous")
    a.plot(w1['t'], (w1['e'][:, 0] - w1['pred_ex_zoh'])/e0*100, label="vs sampled-data")
    a.axhline(W1_TOL*100, color="r", lw=0.8, ls="--", label="tolerance (sampled-data)")
    a.axhline(-W1_TOL*100, color="r", lw=0.8, ls="--")
    a.set(title="W1: deviation from the predictions", xlabel="t [s]", ylabel="% of e0")

    a = ax[2]
    a.plot(w1['t'], w1['e'][:, 1]*1e3, label="e_y [mm]")
    a.plot(w1['t'], w1['e'][:, 2]*1e3, label="e_z [mm]")
    a.plot(w1['t'], np.linalg.norm(w1['e_r'], axis=1)*1e3, label="|e_r| [mrad]")
    a.set(title="W1: off-axis error (should stay ~0)", xlabel="t [s]")

    w2 = logs['w2']
    t, p, pd = w2['t'], w2['p'], w2['p_des']
    # desired: thick light band underneath; tracked: thin dark line on top
    a = axs[1, 0]                                   # x_i(t) with x_d,i(t)
    for i, (lbl, c) in enumerate(zip("xyz", ("C0", "C1", "C2"))):
        a.plot(t, pd[:, i], color=c, lw=7, alpha=0.25, solid_capstyle="butt", label=f"desired p_d,{lbl}")
        a.plot(t, p[:, i], color=c, lw=1.0, label=f"tracked p_{lbl}")
    a.set(title="W2: hand position (band = desired, line = tracked)", xlabel="t [s]", ylabel="[m]")

    a = axs[1, 1]                                   # x-y path
    th = np.linspace(0, 2*np.pi, 400)
    a.plot(w2['center'][0] + CIRCLE_R*np.cos(th), w2['center'][1] + CIRCLE_R*np.sin(th), color="0.6",
           lw=8, alpha=0.4, solid_capstyle="butt", label="desired circle")
    a.plot(p[:, 0], p[:, 1], color="C0", lw=1.0, label="tracked path")
    a.plot(*w2['p0'][:2], "o", color="k", ms=5, label="start")
    a.set(title="W2: x-y path", xlabel="x [m]", ylabel="y [m]", aspect="equal")

    a = axs[1, 2]                                   # e_i(t)
    e = w2['e']
    for i, lbl in enumerate("xyz"):
        a.plot(t, e[:, i]*1e3, label=f"e_{lbl}")
    a.plot(t, w2['pred_ey']*1e3, "k:", lw=1, label="r Omega t exp(-10t)")
    a.plot(t, np.linalg.norm(w2['e_r'], axis=1)*1e3, label="|e_r| [mrad]")
    a.axvspan(*W2_RMSE_WINDOW, color="g", alpha=0.08, label="RMSE window")
    a.set(title=f"W2: tracking error (RMSE 5-10 s = {w2.get('rmse', np.nan)*1e3:.4f} mm)",
          xlabel="t [s]", ylabel="mm / mrad")

    a = axs[2, 0]
    for j in range(N_ARM):
        a.plot(t, w2['q'][:, j], label=f"q{j + 1}")
    a.set(title="W2: joint positions", xlabel="t [s]", ylabel="[rad]")

    a = axs[2, 1]
    for j in range(N_ARM):
        a.plot(t, w2['tau'][:, j], label=f"tau{j + 1}")
    a.set(title="W2: control torques", xlabel="t [s]", ylabel="[N.m]")

    a = axs[2, 2]
    a.plot(t, w2['sigma_min'])
    a.axhline(0.15, color="r", lw=0.8, ls="--", label="check bound")
    a.set(title="W2: sigma_min(J) (singularity distance)", xlabel="t [s]", ylim=(0, None))

    for a in axs.flat:
        a.grid(True, alpha=0.3)
        if a.get_legend_handles_labels()[0]:
            a.legend(fontsize=8)
    fig.suptitle("WorkspaceController closed loop (Kp = 100, Kd = 20)")
    plt.tight_layout()
    path = os.path.join(PROJECT_ROOT, "assets", "test13_workspace_verification.png")
    plt.savefig(path, dpi=150)
    print(f"plot saved to {path}")
    if show:
        plt.show()


# ---------------------------------------------------------------- report

def print_table():
    w = [max(len(str(row[i])) for row in results + [("Test", "Prediction", "Result", "")]) for i in range(4)]
    w = [min(x, 70) for x in w]
    fmt = "  ".join("{:<%d}" % x for x in w)
    print("\n" + fmt.format("Test", "Prediction", "Result", ""))
    print("  ".join("-"*x for x in w))
    for row in results:
        print(fmt.format(*row))
    n_fail = sum(r[3] == "FAIL" for r in results)
    n_judged = sum(r[3] != "INFO" for r in results)
    print(f"\n{n_judged - n_fail}/{n_judged} checks passed ({len(results) - n_judged} informational rows)")
    return n_fail


def main(show=False):
    print("WorkspaceController verification")
    print("1. unit checks")
    unit_checks()
    print("2. closed-loop checks (Ts = 0.01 s ZOH, sim dt = 1 ms)")
    logs = closed_loop_checks()
    n_fail = print_table()
    plot(logs, show)
    return n_fail


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", action="store_true", help="show the plot window")
    sys.exit(1 if main(ap.parse_args().show) else 0)
