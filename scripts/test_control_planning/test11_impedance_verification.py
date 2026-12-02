"""
Verification of CS_Impedance_Controller against hand-derived predictions.

Two levels, mirroring the original 4-DOF verification but re-derived for the
7-DOF Panda and for this controller's law

    tau = J^T Lambda (K e + D e_v) + qfrc_bias + N^T (Kn (q_null - q) - Dn dq),
    Lambda = (J M^-1 J^T + alpha I)^-1.

Because K and D are multiplied by Lambda, the closed loop behaves like a unit
apparent mass: x_dd ~= K e + D e_v. Two consequences drive every prediction:
  * steady state under an external wrench w is  K e = -Lambda^-1 w  (not K e = -w),
    so deflections depend on the configuration through Lambda^-1;
  * the damping eigenvalues are ~D itself, so sampled-data stability needs Ts*D < 2.

1. Unit checks on compute_Torque (no simulation).
2. Closed-loop MuJoCo checks with a zero-order-hold controller at Ts = 0.01 s
   (sim dt = 1 ms, torque held for 10 steps), compared with closed-form and
   linearised-model predictions.
3. Large-displacement checks: a sideways push (scenario S), a forward pull on the
   hand, away from the base (scenario F) and a 10-120 N sideways force
   sweep, all released after 4 s. The law K e = -Lambda^-1(q) w must still hold at the
   configuration the arm settles in, and the arm must return to the target.

Run:  python scripts/test_control_planning/test11_impedance_verification.py [--show]
"""
import os
import sys
import argparse

PROJECT_ROOT = os.environ.get("PROJECT_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import mujoco
from scipy.linalg import expm, block_diag

from control.CS_impedance_controller import CS_Impedance_Controller
from planning.fk import fk
from planning.ik import geometric_jacobian, log_SO3

MODEL_PATH = os.path.join(os.environ.get('MUJOCO_MENAGERIE', os.path.expanduser('~/mujoco_menagerie')), 'franka_emika_panda', 'scene.xml')

N_ARM = 7
SIM_DT = 0.001          # physics step; controller period Ts is a multiple of it
ALPHA = 1e-4            # Lambda regulariser, must match CS_impedance_controller.py
Q_HOME = np.array([0.0, -np.pi/4, 0.0, -3*np.pi/4, 0.0, np.pi/2, np.pi/4])

# scenario parameters
K_POS = 100.0           # translational stiffness [N/m per unit apparent mass]
D_SPEC = 20.0           # nominal (critical) translational damping, 2*sqrt(K)
D_LIGHT = 5.0           # lightly damped run, zeta = 0.25
D_HIGH = 300.0          # chosen so Ts*D = 3 at 10 ms (unstable), 0.3 at 1 ms (stable)
F_EXT = np.array([0.0, 0.0, -10.0])     # Scenario A: constant push on the flange [N]
F_SIDE = np.array([0.0, 40.0, 0.0])     # Scenario S: sideways push, ~4x A's displacement [N]
F_FRONT = np.array([40.0, 0.0, 0.0])    # Scenario F: forward pull on the hand, away from the base [N]
                                        # (torque saturates at ~160 N; pushing back (-x) saturates
                                        #  wrist joint 6 already at ~80-100 N)
SIDE_ON, SIDE_OFF = 1.0, 5.0            # Scenarios S/F: push applied over [1, 5) s, then released
SWEEP_FORCES = [10.0, 20.0, 40.0, 60.0, 80.0, 120.0]   # sideways sweep magnitudes [N]
WALL_N = np.array([0.0, 1.0, 0.0])      # Scenario B: wall normal (into the wall)
WALL_GAP = 0.01         # wall plane is 1 cm from the home flange position
WALL_DEPTH = 0.02       # target is commanded 2 cm beyond the wall
K_WALL = 1000.0         # wall stiffness [N/m]
CIRCLE_R = 0.04         # free-motion circle radius [m]
CIRCLE_T = 2.5          # circle period [s]

# controller variant; test12_decoupled_verification.py switches these before calling main()
DECOUPLED = False       # True: block-diagonal Lambda for the task wrench (orientation held under pure forces)
KR = 200.0              # rotational stiffness; keeps push-induced rotation ~30 mrad with the full Lambda
OUT_NAME = "test11_impedance_verification.png"
TITLE = "CS impedance controller (full Lambda)"

results = []            # rows of (test, prediction, result, pass)


def record(test, prediction, result, ok):
    """ok=None marks an informational row that is reported but not judged."""
    results.append((test, prediction, result, "INFO" if ok is None else ("PASS" if ok else "FAIL")))


# ---------------------------------------------------------------- setup helpers

def make_sim():
    model = mujoco.MjModel.from_xml_path(MODEL_PATH)
    model.opt.timestep = SIM_DT
    for i in range(N_ARM):          # torque control: disable the position servos
        model.actuator_gainprm[i, 0] = 0.0
        model.actuator_biasprm[i, 1] = 0.0
        model.actuator_biasprm[i, 2] = 0.0
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    data.qpos[:N_ARM] = Q_HOME
    mujoco.mj_forward(model, data)
    return model, data


def make_gains(Dp=D_SPEC, Kp=K_POS, Kr=None, Kn=10.0):
    Kr = KR if Kr is None else Kr
    return dict(Kp=np.diag([Kp]*3), Dp=np.diag([Dp]*3),
                Kr=np.diag([Kr]*3), Dr=np.diag([2*np.sqrt(Kr)]*3),
                Kn=np.diag([Kn]*N_ARM), Dn=np.diag([2*np.sqrt(Kn)]*N_ARM))


def make_controller(g):
    return CS_Impedance_Controller(g['Kp'], g['Kr'], g['Dp'], g['Dr'], g['Kn'], g['Dn'], q_null=Q_HOME,
                                   decoupled=DECOUPLED)


def task_lambda(C):
    """The Lambda the controller multiplies K e + D e_v by, from C = J M^-1 J^T + alpha I."""
    if not DECOUPLED:
        return np.linalg.inv(C)
    return block_diag(np.linalg.inv(C[:3, :3]), np.linalg.inv(C[3:, 3:]))


def arm_mass(model, data):
    M = np.zeros((model.nv, model.nv))
    mujoco.mj_fullM(model, data, M)
    return M[:N_ARM, :N_ARM]


def mj_jacobian(model, data, body):
    """MuJoCo's own 6x7 Jacobian at the body origin, independent of planning/ik.py."""
    jp, jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    mujoco.mj_jac(model, data, jp, jr, data.xpos[body], body)
    return np.vstack([jp, jr])[:, :N_ARM]


def ext_torque(model, data, body, force):
    """Joint torque of a world-frame force applied at the body origin (the controlled point)."""
    qfrc = np.zeros(model.nv)
    mujoco.mj_applyFT(model, data, force, np.zeros(3), data.xpos[body], body, qfrc)
    return qfrc[:N_ARM]


# ---------------------------------------------------------------- linear model

def linear_model(model, data, g):
    """Joint-space linearisation of the closed loop about q_home at rest."""
    M = arm_mass(model, data)
    Mi = np.linalg.inv(M)
    J = geometric_jacobian(Q_HOME)
    C = J @ Mi @ J.T + ALPHA*np.eye(6)       # = Lambda^-1 as the controller builds it
    Lam = np.linalg.inv(C)                   # full Lambda: null-space projector
    Lt = task_lambda(C)                      # Lambda used for the task wrench
    K6 = block_diag(g['Kp'], g['Kr'])
    D6 = block_diag(g['Dp'], g['Dr'])
    Jbar = Mi @ J.T @ Lam
    N = np.eye(N_ARM) - Jbar @ J
    S = J.T @ Lt @ K6 @ J + N.T @ g['Kn']            # controller stiffness  (e ~= -J dq)
    Bc = J.T @ Lt @ D6 @ J + N.T @ g['Dn']           # controller damping
    Bp = np.diag(model.dof_damping[:N_ARM])          # passive joint damping (plant)
    Ct = np.linalg.inv(Lt)                   # steady state: p - p_d = K^-1 Ct w
    A = (C - ALPHA*np.eye(6)) @ Lt           # task acceleration per unit of (K e + D e_v)
    return dict(M=M, Mi=Mi, J=J, C=C, Lam=Lam, Lt=Lt, Ct=Ct, A=A, K6=K6, D6=D6, Jbar=Jbar, N=N, S=S, Bc=Bc, Bp=Bp)


def plant_zoh(lm, h):
    """Exact discretisation over h of  M q_dd = u - Bp q_d  with u held constant."""
    n = N_ARM
    A = np.block([[np.zeros((n, n)), np.eye(n)], [np.zeros((n, n)), -lm['Mi'] @ lm['Bp']]])
    B = np.vstack([np.zeros((n, n)), lm['Mi']])
    big = np.zeros((3*n, 3*n))
    big[:2*n, :2*n] = A*h
    big[:2*n, 2*n:] = B*h
    E = expm(big)
    return E[:2*n, :2*n], E[:2*n, 2*n:]


def feedback(lm):
    return np.hstack([lm['S'], lm['Bc']])


def damping_index(lm, Ts):
    """Ts * max eig(M^-1 Bc): the direct analogue of Ts*eig(Mt\\D) < 2."""
    return Ts*np.max(np.abs(np.linalg.eigvals(lm['Mi'] @ lm['Bc'])))


def spectral_radius(lm, Ts):
    Phi, Gam = plant_zoh(lm, Ts)
    return np.max(np.abs(np.linalg.eigvals(Phi - Gam @ feedback(lm))))


def linear_response(lm, Ts, tau_ext, t_on, T):
    """Task-space displacement J dq of the linear sampled-data loop, logged like run()."""
    Phi, Gam = plant_zoh(lm, SIM_DT)
    F = feedback(lm)
    n_hold = int(round(Ts/SIM_DT))
    x, u = np.zeros(2*N_ARM), np.zeros(N_ARM)
    t_log, X = [], []
    for k in range(int(round(T/SIM_DT))):
        t = k*SIM_DT
        t_log.append(t)
        X.append(lm['J'] @ x[:N_ARM])
        if k % n_hold == 0:
            u = -F @ x
        x = Phi @ x + Gam @ (u + (tau_ext if t >= t_on else 0.0))
    return np.array(t_log), np.array(X)


# ---------------------------------------------------------------- simulation

def run(g, Ts, T, force_fn=None, traj_fn=None, wall=False, snapshot_t=None):
    """Closed-loop MuJoCo run with the controller held over Ts (zero-order hold).
    Torques are clipped to the Panda limits and saturated samples are counted.
    snapshot_t stores q and M at that time (e.g. just before a force is released)."""
    model, data = make_sim()
    hand = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'hand')
    tau_lim = model.actuator_forcerange[:N_ARM, 1]
    ctrl = make_controller(g)
    T0 = fk(Q_HOME)
    p0, R0 = T0[:3, 3], T0[:3, :3]
    s_wall = WALL_N @ p0 + WALL_GAP
    n_hold = int(round(Ts/SIM_DT))

    log = {k: [] for k in ('t', 'p', 'p_des', 'e_r', 'tau', 'f_wall')}
    n_samples = n_sat = 0
    tau = np.zeros(N_ARM)
    collapsed = False
    snap = {}
    for k in range(int(round(T/SIM_DT))):
        t = k*SIM_DT
        mujoco.mj_step1(model, data)            # kinematics and qfrc_bias at time t
        if snapshot_t is not None and not snap and t >= snapshot_t - 1e-9:
            snap = dict(q_snap=data.qpos[:N_ARM].copy(), M_snap=arm_mass(model, data))
        p = data.xpos[hand].copy()
        R = data.xmat[hand].reshape(3, 3)
        p_des, v_des = traj_fn(t, p0) if traj_fn else (p0, np.zeros(3))

        if k % n_hold == 0:
            q, dq = data.qpos[:N_ARM].copy(), data.qvel[:N_ARM].copy()
            tau, _, _ = ctrl.compute_Torque(q, dq, p_des, R0, model, data, v_des=np.r_[v_des, np.zeros(3)])
            n_samples += 1
            if np.any(np.abs(tau) >= tau_lim):
                n_sat += 1
            tau = np.clip(tau, -tau_lim, tau_lim)

        f = force_fn(t) if force_fn else np.zeros(3)
        f_wall = 0.0
        if wall:
            pen = WALL_N @ p - s_wall
            if pen > 0:
                f_wall = K_WALL*pen
                f = f - f_wall*WALL_N
        data.qfrc_applied[:N_ARM] = tau + (ext_torque(model, data, hand, f) if np.any(f) else 0.0)

        log['t'].append(t)
        log['p'].append(p)
        log['p_des'].append(p_des)
        log['e_r'].append(log_SO3(R0 @ R.T))
        log['tau'].append(tau.copy())
        log['f_wall'].append(f_wall)

        mujoco.mj_step2(model, data)
        if not np.all(np.isfinite(data.qpos)) or np.linalg.norm(p - p0) > 1.0:
            collapsed = True
            break

    out = {k: np.array(v) for k, v in log.items()}
    mujoco.mj_forward(model, data)
    out.update(sat_frac=n_sat/max(n_samples, 1), collapsed=collapsed, p0=p0, s_wall=s_wall, tau_lim=tau_lim,
               q_final=data.qpos[:N_ARM].copy(), M_final=arm_mass(model, data), **snap)
    return out


def equilibrium_prediction(r, g, w, at='final'):
    """K^-1 Lambda^-1(q) w evaluated at the configuration the run actually settled in
    (at='final' for the end of the run, at='snap' for the snapshot_t configuration)."""
    J = geometric_jacobian(r['q_' + at])
    C = J @ np.linalg.solve(r['M_' + at], J.T) + ALPHA*np.eye(6)
    return np.linalg.solve(block_diag(g['Kp'], g['Kr']), np.linalg.solve(task_lambda(C), w))


def orientation_rows(tag, r, t0, t1):
    """Peak transient rotation (reported) and, for the decoupled law, the settled rotation (judged)."""
    er = np.linalg.norm(r['e_r'], axis=1)
    settled = er[window(r, t0, t1)].mean()
    record(f"{tag} orientation: peak transient |e_r| [mrad]", "reported",
           f"peak {er.max()*1e3:.2f} mrad, settled {settled*1e3:.3f} mrad", None)
    if DECOUPLED:
        record(f"{tag} orientation held at steady state (pure force)", "settled |e_r| < 0.1 mrad",
               f"{settled*1e3:.4f} mrad", settled < 1e-4)


def window(r, t0, t1):
    return (r['t'] >= t0) & (r['t'] < t1)


def smooth_step(s):
    s = np.clip(s, 0.0, 1.0)
    return 0.5*(1 - np.cos(np.pi*s)), 0.5*np.pi*np.sin(np.pi*s)   # value, d/ds


def wall_trajectory(t, p0):
    """1 s rest, 2 s into the wall, 2 s hold, 2 s back out, then a free-space circle in x-z."""
    target = WALL_GAP + WALL_DEPTH
    w = 2*np.pi/CIRCLE_T
    if t < 1.0:
        return p0, np.zeros(3)
    if t < 3.0:
        s, ds = smooth_step((t - 1.0)/2.0)
        return p0 + target*s*WALL_N, target*ds/2.0*WALL_N
    if t < 5.0:
        return p0 + target*WALL_N, np.zeros(3)
    if t < 7.0:
        s, ds = smooth_step((t - 5.0)/2.0)
        return p0 + target*(1 - s)*WALL_N, -target*ds/2.0*WALL_N
    tau = t - 7.0
    p = p0 + CIRCLE_R*np.array([np.cos(w*tau) - 1, 0.0, np.sin(w*tau)])
    v = CIRCLE_R*w*np.array([-np.sin(w*tau), 0.0, np.cos(w*tau)])
    return p, v


# ================================================================ 1. unit checks

def unit_checks():
    model, data = make_sim()
    hand = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'hand')
    g = make_gains()
    ctrl = make_controller(g)
    T0 = fk(Q_HOME)
    p0, R0 = T0[:3, 3], T0[:3, :3]
    q, dq = Q_HOME.copy(), np.zeros(N_ARM)
    bias = data.qfrc_bias[:N_ARM].copy()

    # U0: our kinematics agree with MuJoCo (makes MuJoCo a valid independent reference)
    J_mj = mj_jacobian(model, data, hand)
    kin_err = max(np.abs(T0[:3, 3] - data.xpos[hand]).max(),
                  np.abs(T0[:3, :3] - data.xmat[hand].reshape(3, 3)).max(),
                  np.abs(geometric_jacobian(q) - J_mj).max())
    record("U0 fk / geometric_jacobian vs MuJoCo 'hand'", "~0 (<1e-6)", f"{kin_err:.1e}", kin_err < 1e-6)

    # U1: on target, at rest -> gravity compensation only; bias cross-checked against sum m J_com^T g
    tau0, _, _ = ctrl.compute_Torque(q, dq, p0, R0, model, data)
    g_err = np.linalg.norm(tau0 - bias)
    G = np.zeros(N_ARM)
    for b in range(1, model.nbody):
        jp = np.zeros((3, model.nv))
        mujoco.mj_jacBodyCom(model, data, jp, None, b)
        G += jp[:, :N_ARM].T @ (-model.body_mass[b]*model.opt.gravity)
    g_cross = np.linalg.norm(bias - G)
    record("U1 at q_d, rest: ||tau - qfrc_bias||", "~0 (<1e-10)", f"{g_err:.1e}", g_err < 1e-10)
    record("U1b qfrc_bias vs sum m_i J_com,i^T g", "~0 (<1e-8)", f"{g_cross:.1e}", g_cross < 1e-8)

    # U2: target 1 cm up in z -> tau - b = J^T Lambda [0,0,K*0.01,0,0,0], built from MuJoCo's J
    tau1, _, _ = ctrl.compute_Torque(q, dq, p0 + np.array([0, 0, 0.01]), R0, model, data)
    M = arm_mass(model, data)
    Lam_mj = task_lambda(J_mj @ np.linalg.solve(M, J_mj.T) + ALPHA*np.eye(6))
    w_spring = Lam_mj @ np.r_[0, 0, K_POS*0.01, 0, 0, 0]
    pred = J_mj.T @ w_spring
    got = tau1 - bias
    s_err = np.abs(got - pred).max()
    record("U2 x_d +1 cm z: (tau - b) vs J^T Lambda K e",
           np.array2string(pred, precision=4, suppress_small=True),
           np.array2string(got, precision=4, suppress_small=True) + f"  (err {s_err:.1e})", s_err < 1e-9)
    # note for the reader: the Cartesian wrench is Lambda*[0,0,1 N,...], not 1 N
    print(f"  U2 note: K e = 1 N/unit mass, but the commanded wrench is Lambda K e = "
          f"{np.array2string(w_spring, precision=3, suppress_small=True)} (force z = {w_spring[2]:.3f} N)")

    # U2c: the external-force injection used below equals J^T [f; 0]
    f2 = np.array([0, 0, -2.0])
    pred2 = geometric_jacobian(q).T @ np.r_[f2, 0, 0, 0]
    got2 = ext_torque(model, data, hand, f2)
    record("U2c mj_applyFT(f=[0,0,-2]) vs J^T [f;0]",
           np.array2string(pred2, precision=4, suppress_small=True),
           f"err {np.abs(got2 - pred2).max():.1e}", np.abs(got2 - pred2).max() < 1e-9)

    # U3-U5: sampled-data stability of the explicit damping
    for label, Dp, Ts, expect_stable in [("U3 spec D=%g, Ts=0.01" % D_SPEC, D_SPEC, 0.01, True),
                                         ("U3b light D=%g, Ts=0.01" % D_LIGHT, D_LIGHT, 0.01, True),
                                         ("U4 D=%g, Ts=0.01" % D_HIGH, D_HIGH, 0.01, False),
                                         ("U5 D=%g, Ts=0.001" % D_HIGH, D_HIGH, 0.001, True)]:
        lm = linear_model(model, data, make_gains(Dp=Dp))
        idx = damping_index(lm, Ts)
        rho = spectral_radius(lm, Ts)
        ok = (idx < 2 and rho < 1) if expect_stable else (idx > 2 and rho > 1)
        Mi = lm['Mi']
        i_task = Ts*np.max(np.abs(np.linalg.eigvals(Mi @ lm['J'].T @ lm['Lt'] @ lm['D6'] @ lm['J'])))
        i_null = Ts*np.max(np.abs(np.linalg.eigvals(Mi @ lm['N'].T @ make_gains(Dp=Dp)['Dn'])))
        print(f"  {label.split(':')[0]} note: task-damping part {i_task:.3f}, null-space part {i_null:.3f}")
        record(f"{label}: Ts*max eig(M^-1 Bc), ZOH rho",
               ("stable: <2, rho<1" if expect_stable else "unstable: >2, rho>1"),
               f"{idx:.3f}, rho={rho:.4f}", ok)


# ================================================================ 2. closed-loop checks

def scenario_a():
    """Constant -10 N z push at t = 1 s, lightly damped (D = 5), Ts = 0.01."""
    model, data = make_sim()
    g = make_gains(Dp=D_LIGHT)
    lm = linear_model(model, data, g)
    w = np.r_[F_EXT, 0, 0, 0]
    pred_ss = np.linalg.solve(lm['K6'], lm['Ct'] @ w)         # p - p_des = K^-1 Lambda_task^-1 w

    r = run(g, 0.01, 6.0, force_fn=lambda t: F_EXT if t >= 1.0 else np.zeros(3))
    dev = r['p'] - r['p_des']
    ss = window(r, 5.0, 6.0)
    meas_p = dev[ss].mean(axis=0)
    meas_r = -r['e_r'][ss].mean(axis=0)
    meas = np.r_[meas_p, meas_r]
    err = np.linalg.norm(meas_p - pred_ss[:3])/np.linalg.norm(pred_ss[:3])
    record("A steady state p - p_d [mm], K e = -Lambda^-1(q_home) w",
           np.array2string(pred_ss[:3]*1e3, precision=3, suppress_small=True),
           np.array2string(meas_p*1e3, precision=3, suppress_small=True) + f"  ({err*100:.2f}% off)", err < 0.03)
    record("A steady-state rotation [mrad] (coupling via Lambda^-1)",
           np.array2string(pred_ss[3:]*1e3, precision=2, suppress_small=True),
           np.array2string(meas_r*1e3, precision=2, suppress_small=True),
           np.linalg.norm(meas_r - pred_ss[3:]) < max(0.05*np.linalg.norm(pred_ss[3:]), 1e-4))
    orientation_rows("A", r, 5.0, 6.0)
    pred_eq = equilibrium_prediction(r, g, w)
    err_eq = np.linalg.norm(meas - pred_eq)/np.linalg.norm(pred_eq)
    record("A same relation at the settled q (6D, exact law check)", "<0.1% off",
           f"{err_eq*100:.4f}% off", err_eq < 1e-3)

    # transient: overshoot and peak time vs the linear sampled-data model
    t_lin, X_lin = linear_response(lm, 0.01, ext_torque(model, data, mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'hand'), F_EXT), 1.0, 6.0)

    def os_tp(t, z, z_ss):
        after = t >= 1.0
        i = np.argmax(np.abs(z[after]))
        return (np.abs(z[after][i]) - abs(z_ss))/abs(z_ss), t[after][i] - 1.0

    os_lin, tp_lin = os_tp(t_lin, X_lin[:, 2], X_lin[-1000:, 2].mean())
    os_sim, tp_sim = os_tp(r['t'], dev[:, 2], meas_p[2])
    zeta = D_LIGHT/(2*np.sqrt(K_POS))
    os_ideal = np.exp(-np.pi*zeta/np.sqrt(1 - zeta**2))
    record("A transient z: overshoot / peak time (lightly damped, D=5)",
           f"{os_lin*100:.1f}% / {tp_lin:.3f} s (lin. model; ideal zeta={zeta:.2f}: {os_ideal*100:.1f}%)",
           f"{os_sim*100:.1f}% / {tp_sim:.3f} s",
           abs(os_sim - os_lin) < 0.03 and abs(tp_sim - tp_lin) < 0.1*tp_lin)

    eig = np.linalg.eigvals(np.block([[np.zeros((7, 7)), np.eye(7)],
                                      [-lm['Mi'] @ lm['S'], -lm['Mi'] @ (lm['Bc'] + lm['Bp'])]]))
    osc = eig[eig.imag > 1e-6]
    slow = osc[np.argmax(osc.real)]
    print(f"  A note: slowest oscillatory closed-loop mode s = {slow.real:.3f} +/- {slow.imag:.3f}j "
          f"(decay {-slow.real:.2f} 1/s, {slow.imag/(2*np.pi):.2f} Hz)")
    return r, pred_ss, t_lin, X_lin


def scenario_b():
    """Push 2 cm into a K_WALL spring wall, hold, retract, then track a free-space circle (D = 20)."""
    model, data = make_sim()
    g = make_gains()
    lm = linear_model(model, data, g)

    # quasi-static: delta = d / (1 + k_e n^T K^-1 Lambda^-1 n)  (reduces to K(d - delta) = k_e delta if decoupled)
    n6 = np.r_[WALL_N, 0, 0, 0]
    gn = n6 @ np.linalg.solve(lm['K6'], lm['Ct'] @ n6)
    delta_pred = WALL_DEPTH/(1 + K_WALL*gn)
    print(f"  B note: effective wall-normal stiffness K/(n^T Lambda^-1 n) = {1/gn:.1f} N/m")

    r = run(g, 0.01, 13.0, traj_fn=wall_trajectory, wall=True)
    hold = window(r, 4.0, 5.0)
    pen = r['p'] @ WALL_N - r['s_wall']
    d_meas, f_meas = pen[hold].mean(), r['f_wall'][hold].mean()
    err = abs(d_meas - delta_pred)/delta_pred
    record("B quasi-static penetration / force",
           f"{delta_pred*1e3:.3f} mm / {K_WALL*delta_pred:.3f} N",
           f"{d_meas*1e3:.3f} mm / {f_meas:.3f} N (end of hold {pen[hold][-1]*1e3:.3f} mm)", err < 0.03)

    # free-motion tracking: analytic RMSE from the error dynamics
    #   e_dd + (A D + P) e_d + A K e = p_dd_d + P v_d,  A = I - alpha Lambda, P = J M^-1 (Bp + N^T Dn) Jbar
    w = 2*np.pi/CIRCLE_T
    A = lm['A']
    P = lm['J'] @ lm['Mi'] @ (lm['Bp'] + lm['N'].T @ g['Dn']) @ lm['Jbar']
    zoh = np.exp(-1j*w*0.01/2)                     # half-sample delay of the held torque
    Pd = CIRCLE_R*np.array([1, 0, -1j, 0, 0, 0])   # phasor of p_d - p0 (x = r cos, z = r sin)
    H = -w**2*np.eye(6) + 1j*w*P + zoh*A @ (lm['K6'] + 1j*w*lm['D6'])
    E = np.linalg.solve(H, (-w**2*np.eye(6) + 1j*w*P) @ Pd)
    rmse_pred = np.sqrt(0.5*np.sum(np.abs(E[:3])**2))

    track = window(r, 9.0, 13.0)
    e_track = np.linalg.norm(r['p_des'] - r['p'], axis=1)
    rmse = np.sqrt(np.mean(e_track[track]**2))
    base = run(g, 0.01, 13.0, traj_fn=wall_trajectory, wall=False)
    rmse_base = np.sqrt(np.mean(np.linalg.norm(base['p_des'] - base['p'], axis=1)[window(base, 9.0, 13.0)]**2))
    record("B free-motion tracking RMSE, 9-13 s (after the wall)",
           f"{rmse_pred*1e3:.3f} mm analytic; no-wall run {rmse_base*1e3:.3f} mm",
           f"{rmse*1e3:.3f} mm",
           abs(rmse - rmse_pred) < 0.15*rmse_pred and abs(rmse - rmse_base) < 0.05*rmse_base)
    return r, delta_pred, rmse_pred


def high_damping(pred_ss):
    g = make_gains(Dp=D_HIGH)
    push = lambda t: F_EXT if t >= 1.0 else np.zeros(3)

    r10 = run(g, 0.01, 6.0, force_fn=push)
    dev10 = np.linalg.norm(r10['p'] - r10['p_des'], axis=1)
    record(f"D={D_HIGH:g} rerun of A at Ts=0.01",
           "unstable (U4)",
           f"tau saturated in {r10['sat_frac']*100:.1f}% of samples, max |p - p_d| {dev10.max()*1e3:.0f} mm"
           + (", arm collapsed" if r10['collapsed'] else ""),
           r10['sat_frac'] > 0.5 or r10['collapsed'] or dev10.max() > 5*np.linalg.norm(pred_ss[:3]))

    r1 = run(g, 0.001, 20.0, force_fn=push)
    meas = (r1['p'] - r1['p_des'])[window(r1, 19.0, 20.0)].mean(axis=0)
    err = np.linalg.norm(meas - pred_ss[:3])/np.linalg.norm(pred_ss[:3])
    err_eq = np.linalg.norm(meas - equilibrium_prediction(r1, g, np.r_[F_EXT, 0, 0, 0])[:3])/np.linalg.norm(pred_ss[:3])
    record(f"D={D_HIGH:g} rerun of A at Ts=0.001",
           f"stable (U5), z deflection {pred_ss[2]*1e3:.2f} mm, no saturation",
           f"z deflection {meas[2]*1e3:.2f} mm ({err*100:.2f}% off; {err_eq*100:.2f}% at settled q), "
           f"saturated {r1['sat_frac']*100:.1f}%",
           err < 0.03 and err_eq < 0.01 and r1['sat_frac'] == 0.0)
    return r10, r1


def side_push(F, g, lm, direction=F_SIDE):
    """Push of magnitude F along direction over [SIDE_ON, SIDE_OFF), then released. Returns the run and metrics."""
    f = F*direction/np.linalg.norm(direction)
    w = np.r_[f, 0, 0, 0]
    r = run(g, 0.01, SIDE_OFF + 4.0, force_fn=lambda t: f if SIDE_ON <= t < SIDE_OFF else np.zeros(3),
            snapshot_t=SIDE_OFF)
    dev = r['p'] - r['p_des']
    hold = window(r, SIDE_OFF - 1.0, SIDE_OFF)
    meas = np.r_[dev[hold].mean(axis=0), -r['e_r'][hold].mean(axis=0)]
    pred_home = np.linalg.solve(lm['K6'], lm['Ct'] @ w)
    pred_eq = equilibrium_prediction(r, g, w, at='snap')
    return r, dict(F=F, meas=meas, pred_home=pred_home,
                   err_home=np.linalg.norm(meas[:3] - pred_home[:3])/np.linalg.norm(pred_home[:3]),
                   err_eq=np.linalg.norm(meas - pred_eq)/np.linalg.norm(pred_eq),
                   end_err=np.linalg.norm(dev[-1]), end_rot=np.linalg.norm(r['e_r'][-1]),
                   tau_ratio=np.max(np.abs(r['tau']).max(axis=0)/r['tau_lim']), sat=r['sat_frac'])


def scenario_push(tag, force, label):
    """Large push (held 4 s, then released): law at the settled q, recovery, torque headroom."""
    model, data = make_sim()
    g = make_gains()
    lm = linear_model(model, data, g)
    r, m = side_push(np.linalg.norm(force), g, lm, direction=force)
    S = tag
    record(f"{S} {np.linalg.norm(force):g} N {label}: deflection [mm] vs prediction at q_home",
           np.array2string(m['pred_home'][:3]*1e3, precision=1, suppress_small=True),
           np.array2string(m['meas'][:3]*1e3, precision=1, suppress_small=True)
           + f"  ({m['err_home']*100:.1f}% off: Lambda changes over the motion)", None)
    record(f"{S} same relation at the settled q (6D, exact law check)", "<0.1% off",
           f"{m['err_eq']*100:.4f}% off, rotation {np.linalg.norm(m['meas'][3:])*1e3:.0f} mrad", m['err_eq'] < 1e-3)
    record(f"{S} after release: back on target at t = 9 s", "|e_p| < 0.5 mm, |e_r| < 1 mrad",
           f"|e_p| = {m['end_err']*1e3:.3f} mm, |e_r| = {m['end_rot']*1e3:.3f} mrad",
           m['end_err'] < 5e-4 and m['end_rot'] < 1e-3)
    orientation_rows(S, r, SIDE_OFF - 1.0, SIDE_OFF)
    ratios = np.abs(r['tau']).max(axis=0)/r['tau_lim']
    record(f"{S} torque: max |tau_j| / limit", "below limits, 0% saturation",
           f"worst {m['tau_ratio']*100:.1f}% of limit (joint {np.argmax(ratios) + 1}), sat {m['sat']*100:.1f}%",
           m['tau_ratio'] < 1 and m['sat'] == 0.0)
    return r


def force_sweep():
    """Sideways force sweep: the law must hold exactly at every settled q, and the arm must recover."""
    model, data = make_sim()
    g = make_gains()
    lm = linear_model(model, data, g)
    sweep = [side_push(F, g, lm)[1] for F in SWEEP_FORCES]
    print("\n  sideways force sweep (held 4 s, then released):")
    print("     F [N]   |dp| [mm]  q_home pred [mm]  q_home err  settled-q err  rot [mrad]  return [mm]  max tau/limit  sat")
    for m in sweep:
        print(f"    {m['F']:6.0f}   {np.linalg.norm(m['meas'][:3])*1e3:9.1f}   {np.linalg.norm(m['pred_home'][:3])*1e3:15.1f}"
              f"   {m['err_home']*100:8.1f}%   {m['err_eq']*100:11.4f}%   {np.linalg.norm(m['meas'][3:])*1e3:9.0f}"
              f"   {m['end_err']*1e3:10.3f}   {m['tau_ratio']*100:12.0f}%   {m['sat']*100:.0f}%")
    worst_eq = max(m['err_eq'] for m in sweep)
    worst_end = max(m['end_err'] for m in sweep)
    worst_tau = max(m['tau_ratio'] for m in sweep)
    big = sweep[-1]
    record(f"Sweep {SWEEP_FORCES[0]:g}-{SWEEP_FORCES[-1]:g} N: law at settled q, recovery, saturation",
           "all <0.1% off, return <0.5 mm, 0% sat",
           f"worst {worst_eq*100:.4f}% off, worst return {worst_end*1e3:.3f} mm, peak tau {worst_tau*100:.0f}% of limit "
           f"(up to {np.linalg.norm(big['meas'][:3])*1e3:.0f} mm)",
           worst_eq < 1e-3 and worst_end < 5e-4 and all(m['sat'] == 0.0 for m in sweep))
    if DECOUPLED:
        worst_rot = max(np.linalg.norm(m['meas'][3:]) for m in sweep)
        record(f"Sweep {SWEEP_FORCES[0]:g}-{SWEEP_FORCES[-1]:g} N: orientation held at every force",
               "settled |e_r| < 0.1 mrad", f"worst {worst_rot*1e3:.4f} mrad", worst_rot < 1e-4)
    record("Sweep: q_home (linear) prediction error grows with displacement",
           "small at 10 N, grows with F",
           f"{sweep[0]['err_home']*100:.1f}% at {sweep[0]['F']:g} N -> {big['err_home']*100:.1f}% at {big['F']:g} N", None)
    return sweep


def torque_limits(ra, rb):
    lim = ra['tau_lim']
    for name, r in (("A", ra), ("B", rb)):
        mx = np.abs(r['tau']).max(axis=0)
        record(f"Torque limits, scenario {name}: max |tau_j| / limit",
               "all below limits, 0% saturation",
               f"max {mx.max():.2f} N.m (worst ratio {np.max(mx/lim)*100:.1f}% on joint {np.argmax(mx/lim)+1}), "
               f"sat {r['sat_frac']*100:.1f}%",
               np.all(mx < lim) and r['sat_frac'] == 0.0)


# ---------------------------------------------------------------- report / plot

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


def plot(ra, pred_ss, t_lin, X_lin, rb, delta_pred, rmse_pred, r10, r1, rs, sweep, rf, show):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(4, 3, figsize=(16, 16.5))

    a = ax[0, 0]
    a.plot(ra['t'], (ra['p'] - ra['p_des'])[:, 2]*1e3, label="MuJoCo, Ts=0.01")
    a.plot(t_lin, X_lin[:, 2]*1e3, "--", label="linear sampled-data model")
    a.axhline(pred_ss[2]*1e3, color="k", lw=0.8, ls=":", label="K e = -Lambda^-1 w")
    a.set(title=f"A: -10 N push, D={D_LIGHT:g}", xlabel="t [s]", ylabel="z deflection [mm]")

    a = ax[0, 1]
    pen = rb['p'] @ WALL_N - rb['s_wall']
    a.plot(rb['t'], pen*1e3, label="penetration [mm]")
    a.plot(rb['t'], rb['f_wall'], label="wall force [N]")
    a.axhline(delta_pred*1e3, color="k", lw=0.8, ls=":", label="quasi-static prediction")
    a.set(title=f"B: wall k_e={K_WALL:g} N/m (1 mm = 1 N)", xlabel="t [s]", ylabel="penetration [mm] / force [N]")

    a = ax[0, 2]
    a.plot(rb['t'], np.linalg.norm(rb['p_des'] - rb['p'], axis=1)*1e3, label="|e_p|")
    a.axhline(rmse_pred*1e3, color="k", lw=0.8, ls=":", label="analytic RMSE")
    a.axvspan(9, 13, color="g", alpha=0.1, label="RMSE window")
    a.set(title="B: tracking error", xlabel="t [s]", ylabel="mm", ylim=(0, None))

    a = ax[1, 0]
    a.plot(r10['t'], np.linalg.norm(r10['p'] - r10['p_des'], axis=1)*1e3)
    a.set(title=f"D={D_HIGH:g}, Ts=0.01 (predicted unstable)", xlabel="t [s]", ylabel="|p - p_d| [mm]")

    a = ax[1, 1]
    a.plot(r1['t'], (r1['p'] - r1['p_des'])[:, 2]*1e3)
    a.axhline(pred_ss[2]*1e3, color="k", lw=0.8, ls=":", label="prediction")
    a.set(title=f"D={D_HIGH:g}, Ts=0.001 (predicted stable)", xlabel="t [s]", ylabel="z deflection [mm]")

    a = ax[1, 2]
    lim = ra['tau_lim']
    for off, (lbl, r) in zip((-0.3, -0.1, 0.1, 0.3), (("A", ra), ("B", rb), ("S", rs), ("F", rf))):
        a.bar(np.arange(1, 8) + off, np.abs(r['tau']).max(axis=0)/lim*100, 0.2, label=lbl)
    a.set(title="max |tau_j| as % of limit", xlabel="joint", ylabel="%")

    for a, r, title in ((ax[2, 0], rs, f"S: {np.linalg.norm(F_SIDE):g} N sideways push (+y), then release"),
                        (ax[3, 0], rf, f"F: {np.linalg.norm(F_FRONT):g} N forward pull (+x), then release")):
        dev = r['p'] - r['p_des']
        for i, lbl in enumerate("xyz"):
            a.plot(r['t'], dev[:, i]*1e3, label=f"{lbl}")
        a.plot(r['t'], np.linalg.norm(r['e_r'], axis=1)*1e3, "k--", lw=1, label="|e_r| [mrad]")
        a.axvspan(SIDE_ON, SIDE_OFF, color="r", alpha=0.08, label="push on")
        a.set(title=title, xlabel="t [s]", ylabel="p - p_d [mm] / rotation [mrad]")

    a = ax[3, 1]
    tf = np.abs(rf['tau'])/rf['tau_lim']*100
    for j in range(N_ARM):
        a.plot(rf['t'], tf[:, j], lw=1.2 if j == 5 else 0.8, label=f"joint {j + 1}")
    a.axhline(100, color="r", lw=0.8, ls="--", label="limit")
    a.axvspan(SIDE_ON, SIDE_OFF, color="r", alpha=0.08)
    a.set(title="F: |tau_j| as % of limit (joint 6 limit is 12 N.m)", xlabel="t [s]", ylabel="%")
    a = ax[3, 2]
    for lbl, r in (("A", ra), ("S", rs), ("F", rf)):
        a.plot(r['t'], np.linalg.norm(r['e_r'], axis=1)*1e3, label=lbl)
    a.set(title="End-effector rotation |e_r|", xlabel="t [s]", ylabel="mrad", ylim=(0, None))
    fig.suptitle(f"{TITLE}: Kr = {KR:g}", fontsize=14)

    F = np.array([m['F'] for m in sweep])
    a = ax[2, 1]
    a.plot(F, [np.linalg.norm(m['meas'][:3])*1e3 for m in sweep], "o-", label="MuJoCo (settled)")
    a.plot(F, [np.linalg.norm(m['pred_home'][:3])*1e3 for m in sweep], "s--", label="linear prediction at q_home")
    a.set(title="Sweep: displacement vs sideways force", xlabel="force [N]", ylabel="|p - p_d| [mm]")

    a = ax[2, 2]
    a.semilogy(F, [max(m['err_eq'], 1e-7)*100 for m in sweep], "o-", label="law error at settled q")
    a.semilogy(F, [m['err_home']*100 for m in sweep], "s--", label="q_home prediction error")
    a.semilogy(F, [m['tau_ratio']*100 for m in sweep], "^:", label="peak torque, % of limit")
    a.set(title="Sweep: accuracy and torque headroom", xlabel="force [N]", ylabel="%")

    for a in ax.flat:
        a.grid(True, alpha=0.3)
        if a.get_legend_handles_labels()[0]:
            a.legend(fontsize=8)
    plt.tight_layout()
    path = os.path.join(PROJECT_ROOT, "assets", OUT_NAME)
    plt.savefig(path, dpi=150)
    print(f"plot saved to {path}")
    if show:
        plt.show()


def main(show=False):
    print(f"{TITLE}, Kr = {KR:g}")
    print("1. unit checks")
    unit_checks()
    print("2. closed-loop checks (Ts = 0.01 s ZOH, sim dt = 1 ms)")
    ra, pred_ss, t_lin, X_lin = scenario_a()
    rb, delta_pred, rmse_pred = scenario_b()
    r10, r1 = high_damping(pred_ss)
    torque_limits(ra, rb)
    print("3. large-displacement checks (sideways push, forward pull, sideways force sweep)")
    rs = scenario_push("S", F_SIDE, "sideways (+y)")
    rf = scenario_push("F", F_FRONT, "forward pull (+x, away from the base)")
    sweep = force_sweep()

    n_fail = print_table()
    plot(ra, pred_ss, t_lin, X_lin, rb, delta_pred, rmse_pred, r10, r1, rs, sweep, rf, show)
    return n_fail


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", action="store_true", help="show the plot window")
    sys.exit(1 if main(ap.parse_args().show) else 0)
