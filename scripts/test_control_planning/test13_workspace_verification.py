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

Run:  python scripts/test_control_planning/test13_workspace_verification.py
"""
import os
import sys

PROJECT_ROOT = os.environ.get("PROJECT_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import mujoco

from control.workspace_controller import WorkspaceController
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


def main():
    print("WorkspaceController verification")
    print("1. unit checks")
    unit_checks()
    return print_table()


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
