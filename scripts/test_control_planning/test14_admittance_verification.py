"""
Verification of AdmittanceController (Bonus Task 2, admittance control).

Outer loop (admittance model, semi-implicit Euler at Ts, f held over the sample):

    pdd_c,k   = pdd_d,k + Md^-1 (f_k - Dd (pd_c,k - pd_d,k) - Kd (p_c,k - p_d,k))
    pd_c,k+1  = pd_c,k + Ts pdd_c,k
    p_c,k+1   = p_c,k  + Ts pd_c,k+1

Inner loop: WorkspaceController tracking x_c = (p_c, R_d), xd_c = [pd_c; 0], xdd_c = [pdd_c; 0],
with the measured force cancelled (-J^T [f; 0]) when cancel_force=True.

With Md = I, Dd = 20 I, Kd = 100 I the model is critically damped (omega_n = 10 rad/s). In
xi = p_c - p_d and constant p_d, one Euler step is xi_k+1 = A xi_k with characteristic polynomial
    z^2 - (2 - Ts Dd/Md - Ts^2 Kd/Md) z + (1 - Ts Dd/Md) = 0  ->  z = 0.927, 0.863 at Ts = 0.01.

1. Unit checks (no time stepping of the robot):
   A0  constructor guard (Ts <= 0) and initial_state (copy of p0, zero velocity)
   A1  f = 0 and state on the desired trajectory: next state = input state; inputs not mutated
   A2  constant f, constant p_d: p_c - p_d -> Kd^-1 f = (0, 0, -0.020) m
   A3  the late decay ratio of xi equals the dominant root of the polynomial above
   A4  compute_torque with cancel_force=True equals WorkspaceController.compute_torque called
       directly with (p_c, R_d, [pd_c; 0], [pdd_c; 0], f)          (wiring)
   A5  cancel_force=False differs from A4 by exactly J_P^T f, taken from mj_applyFT

Run:  python scripts/test_control_planning/test14_admittance_verification.py
"""
import os
import sys

PROJECT_ROOT = os.environ.get("PROJECT_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

from control.admittance_controller import AdmittanceController
from control.workspace_controller import WorkspaceController
import test13_workspace_verification as t13     # shared MuJoCo helpers (make_sim, set_state, mj_*)

N_ARM = t13.N_ARM
Q_HOME = t13.Q_HOME

# admittance model (assignment Sec. 6.4)
MD, DD, KD = 1.0, 20.0, 100.0
TS = 0.01
# inner workspace loop: omega_n = 20 rad/s, zeta = 1, faster than the outer model
KP_IN, DP_IN = 400.0, 40.0
KN = 10.0
F_PUSH = np.array([0.0, 0.0, -2.0])     # Scenario A push [N]

TOL_EXACT = 1e-12
TOL_DYN = 1e-10

results = []


def record(test, prediction, result, ok):
    """ok=None marks an informational row that is reported but not judged."""
    results.append((test, prediction, result, "INFO" if ok is None else ("PASS" if ok else "FAIL")))


# ---------------------------------------------------------------- helpers

def make_inner():
    I3 = np.eye(3)
    return WorkspaceController(KP_IN*I3, KP_IN*I3, DP_IN*I3, DP_IN*I3,
                               Kn=KN*np.eye(N_ARM), Dn=2*np.sqrt(KN)*np.eye(N_ARM),
                               q_null=Q_HOME, compensation_passive=True)


def make_admittance(inner=None, Ts=TS):
    I3 = np.eye(3)
    return AdmittanceController(MD*I3, DD*I3, KD*I3, Ts, make_inner() if inner is None else inner)


def predicted_roots(Ts=TS):
    """Roots of the one-step characteristic polynomial of the semi-implicit Euler update."""
    return np.sort(np.abs(np.roots([1.0, -(2 - Ts*DD/MD - Ts**2*KD/MD), 1 - Ts*DD/MD])))[::-1]


def step_response(adm, f, n_steps, p_d=np.zeros(3)):
    """Iterate the outer model from rest at p_d with a constant force; returns xi_k, k = 0..n_steps."""
    state = adm.initial_state(p_d)
    xi = [state[0] - p_d]
    for _ in range(n_steps):
        state, _, _, _ = adm.step(state, p_d, np.zeros(3), np.zeros(3), f)
        xi.append(state[0] - p_d)
    return np.array(xi)


# ================================================================ 1. unit checks

def unit_checks():
    # A0: guard and initial state
    I3 = np.eye(3)
    try:
        AdmittanceController(I3, I3, I3, 0.0, make_inner())
        guard = False
    except ValueError:
        guard = True
    adm = make_admittance()
    p0 = np.array([0.3, 0.0, 0.6])
    pc, vc = adm.initial_state(p0)
    pc[0] += 1.0                                   # must not write back into p0
    ok = guard and p0[0] == 0.3 and np.all(vc == 0.0) and vc.shape == (3,)
    record("A0 Ts=0 -> ValueError; initial_state copies p0, v_c = 0", "True",
           f"guard {guard}, p0 untouched {p0[0] == 0.3}, v_c {vc.tolist()}", ok)

    # A1: on the desired trajectory with f = 0 nothing moves; the reference at k is the input state
    rng = np.random.default_rng(1)
    p_d, v_d, a_d = rng.standard_normal(3), np.zeros(3), np.zeros(3)
    state = (p_d.copy(), v_d.copy())
    snapshot = (state[0].copy(), state[1].copy())
    (p_n, v_n), p_k, v_k, a_k = adm.step(state, p_d, v_d, a_d, None)
    err = max(np.abs(p_n - p_d).max(), np.abs(v_n).max(), np.abs(a_k).max(),
              np.abs(p_k - p_d).max(), np.abs(v_k).max())
    record("A1 f=0, state = (p_d, 0): next state = state, a_c = 0", f"~0 (<{TOL_EXACT:g})", f"{err:.1e}",
           err < TOL_EXACT)
    # moving desired trajectory, nonzero force: the input arrays must survive the call
    state = (rng.standard_normal(3), rng.standard_normal(3))
    snapshot = (state[0].copy(), state[1].copy())
    adm.step(state, rng.standard_normal(3), rng.standard_normal(3), rng.standard_normal(3), F_PUSH)
    untouched = np.array_equal(state[0], snapshot[0]) and np.array_equal(state[1], snapshot[1])
    record("A1b step does not modify the incoming state arrays", "True", f"{untouched}", untouched)

    # A2: constant force, constant p_d -> xi -> Kd^-1 f
    xi = step_response(adm, F_PUSH, 300)
    xi_ss = np.linalg.solve(KD*np.eye(3), F_PUSH)
    err = np.abs(xi[-1] - xi_ss).max()
    record(f"A2 constant f = {F_PUSH.tolist()} N, 3 s: p_c - p_d", f"{np.round(xi_ss, 4).tolist()} m (<1e-6)",
           f"{np.round(xi[-1], 6).tolist()}  (err {err:.1e})", err < 1e-6)

    # A3: late decay ratio = dominant root
    z = predicted_roots()
    k = 150
    ratio = (xi[k+1, 2] - xi_ss[2])/(xi[k, 2] - xi_ss[2])
    record("A3 decay ratio of xi_z at k = 150", f"{z[0]:.6f} (roots {z[0]:.4f}, {z[1]:.4f})",
           f"{ratio:.6f}", abs(ratio - z[0]) < 1e-3)
    # informational: discrete vs continuous critically damped step response
    s = np.array([0.1, 0.3, 0.5])
    cont = xi_ss[2]*(1 - (1 + 10*s)*np.exp(-10*s))
    disc = xi[np.round(s/TS).astype(int), 2]
    record("A3 info: xi_z at 0.1/0.3/0.5 s, continuous", "mm",
           "  ".join(f"{c*1e3:.2f}" for c in cont), None)
    record("A3 info: xi_z at 0.1/0.3/0.5 s, Euler at Ts", "mm (faster start, slower tail)",
           "  ".join(f"{d*1e3:.2f}" for d in disc), None)

    # A4 / A5: wiring into the inner loop, with and without force cancellation
    model, data = t13.make_sim()
    hand = t13.hand_id(model)
    err4 = err5 = 0.0
    for _ in range(t13.N_RANDOM):
        q, dq, p_des, R_des, v6, a6 = t13.random_case(rng)       # v6, a6 are (6,) like the circle's
        t13.set_state(model, data, q, dq)
        state = (p_des + 0.005*rng.standard_normal(3), 0.05*rng.standard_normal(3))
        inner = make_inner()
        adm = make_admittance(inner)

        tau_c, state_next, p_c, _, _ = adm.compute_torque(q, dq, state, p_des, R_des, v6, a6, model, data,
                                                          f_ext=F_PUSH, cancel_force=True)
        # the same reference built by hand from the outer model, then the inner controller directly
        (p_n, v_n), p_k, v_k, a_k = adm.step(state, p_des, v6[:3], a6[:3], F_PUSH)
        tau_ref, _, _ = inner.compute_torque(q, dq, p_k, R_des, np.r_[v_k, np.zeros(3)], np.r_[a_k, np.zeros(3)],
                                             model, data, f_ext=F_PUSH)
        err4 = max(err4, np.abs(tau_c - tau_ref).max(), np.abs(p_c - p_k).max(),
                   np.abs(state_next[0] - p_n).max(), np.abs(state_next[1] - v_n).max())

        tau_nc, _, _, _, _ = adm.compute_torque(q, dq, state, p_des, R_des, v6, a6, model, data,
                                                f_ext=F_PUSH, cancel_force=False)
        err5 = max(err5, np.abs((tau_nc - tau_c) - t13.mj_ext_torque(model, data, hand, F_PUSH)).max())
    record("A4 cancel_force=True: tau, p_c, state_next vs inner called directly", f"~0 (<{TOL_EXACT:g})",
           f"{err4:.1e}", err4 < TOL_EXACT)
    record("A5 tau(cancel=False) - tau(cancel=True) = J_P^T f  (mj_applyFT)", f"~0 (<{TOL_DYN:g})",
           f"{err5:.1e}", err5 < TOL_DYN)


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
    print("AdmittanceController verification")
    print("1. unit checks")
    unit_checks()
    return print_table()


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
