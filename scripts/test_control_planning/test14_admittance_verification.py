"""
Verification of AdmittanceController (Bonus Task 2, admittance control).

Outer loop (admittance model, f held over the sample, integrated exactly with pdd_c held over Ts):

    pdd_c,k   = pdd_d,k + Md^-1 (f_k - Dd (pd_c,k - pd_d,k) - Kd (p_c,k - p_d,k))
    pd_c,k+1  = pd_c,k + Ts pdd_c,k
    p_c,k+1   = p_c,k  + Ts pd_c,k + Ts^2 pdd_c,k / 2

Inner loop: WorkspaceController tracking x_c = (p_c, R_d), xd_c = [pd_c; 0], xdd_c = [pdd_c; 0],
with the measured force cancelled (-J^T [f; 0]) when cancel_force=True.

With Md = I, Dd = 20 I, Kd = 100 I the model is critically damped (omega_n = 10 rad/s). In
xi = p_c - p_d and constant p_d, one step is xi_k+1 = A xi_k with characteristic polynomial
    z^2 - (2 - Ts Dd/Md - Ts^2 Kd/(2 Md)) z + (1 - Ts Dd/Md + Ts^2 Kd/(2 Md)) = 0
                                                   ->  z = 0.920, 0.875 at Ts = 0.01
(semi-implicit Euler, p_c,k+1 = p_c,k + Ts pd_c,k+1, gave 0.927, 0.863; continuous: 0.905 double).

1. Unit checks (no time stepping of the robot):
   A0  constructor guard (Ts <= 0) and initial_state (copy of p0, zero velocity)
   A1  f = 0 and state on the desired trajectory: next state = input state; inputs not mutated
   A2  constant f, constant p_d: p_c - p_d -> Kd^-1 f = (0, 0, -0.020) m
   A3  the late decay ratio of xi equals the dominant root of the polynomial above
   A4  compute_torque with cancel_force=True equals WorkspaceController.compute_torque called
       directly with (p_c, R_d, [pd_c; 0], [pdd_c; 0], f)          (wiring)
   A5  cancel_force=False differs from A4 by exactly J_P^T f, taken from mj_applyFT

2. Closed-loop checks (envs/interaction_scene.run: Ts = 0.01 s zero-order hold, 1 ms physics):
   Scenario A (external push): start at rest at Q_HOME, hold x_d = (p0, R0), push f = (0, 0, -2) N
   over 2 <= t < 6 s, run 10 s; once with force cancellation, once without.
     SA-pc     the outer model never looks at the robot, so the logged p_c must equal an offline
               replay of AdmittanceController.step fed the forces the controller saw (exact)
     SA-ss     settled push, cancellation on: J^T Lambda K_P e = 0 at equilibrium, so e = 0 and
               p - p_d = p_c - p_d = Kd^-1 f = (0, 0, -0.020) m (exact; mean over 4.5-6 s)
     SA-track  max |p(t_k) - p_c,k| at the sample instants, the error the inner loop sees (bound
               0.1 mm). The exact update advances p_c by Ts pd_c + Ts^2 pdd_c / 2, which is exactly
               where the held feedforward (pd_c, pdd_c) takes an ideal plant, so the sampled-data
               model of the ideal inner loop predicts 0 (INFO row); what remains is the plant
               not being a double integrator over the hold (Lambda, Jdot dq change within 10 ms).
               Measured 0.026 mm at 2.06 s. (Semi-implicit Euler moved p_c by Ts pd_c + Ts^2 pdd_c,
               leading its own feedforward by Ts^2 pdd_c / 2, and gave 0.26 mm.)
     SA-leak   cancellation off: e_ss = -K_P^-1 Lambda^-1 [f; 0], with Lambda at the settled q,
               i.e. p - p_c ~ -1.09 mm in z plus a small tilt
     SA-tilt   cancellation on: a pure force must not tilt the hand (bound)
     SA-rel    after release, xi decays with root 0.920 per sample: |p - p_d|(10 s) < 1 um
   Scenario B (wall): the W2 circle (c = p0 - (0.05, 0, 0), r = 0.05 m, 5 s, two laps) as p_d,
   with a one-sided spring wall y = c_y + 0.03, k_e = 1000 N/m, acting on the hand p (the desired
   path goes d = 20 mm in). With delta = y_c - s, u = y_d - s and the hand on p_c, in contact
       Md delta'' + Dd delta' + (Kd + k_e) delta = Md u'' + Dd u' + Kd u
   omega_c = sqrt(1100) = 33.2 rad/s, zeta_c = 0.30 (underdamped; inner loop at 20 rad/s is slower).
   Quasi-steady: delta_qs = (4.921 sin(theta) + 1.257 cos(theta) - 3)/1100, peak 1.890 mm at
   1.05 s; entry where u = 0 (0.51 s), exit where delta_qs = 0 (1.80 s, early because Dd u' < 0
   pulls back). The stiffness-only Kd d/(Kd + k_e) = 1.818 mm misses the Dd u' term.
     SB-start  p_c vs replay with f = 0 up to the first contact (exact)
     SB-pc     p_c vs replay fed the sampled forces, whole run (exact)
     SB lap n  peak penetration and peak |f_y| vs quasi-steady (5%), judged from 0.3 s after
               entry (the entry ringing decays as exp(-zeta_c omega_c t) = exp(-10 t)); the
               ringing peak itself is INFO against the ideal replay; contact interval (+/- 30 ms)
     SB-repeat lap 2 peak = lap 1 peak (1%)
     SB-replay ideal replay with the wall at its own p_c, reported against the measurement (INFO)
     SB-free   RMSE |p_d - p| over 7.5-10 s < 0.2 mm (ideal replay p_c - p_d reported alongside)
     SB-tilt, sigma_min

Run:  python scripts/test_control_planning/test14_admittance_verification.py [--show]
"""
import os
import sys
import argparse

PROJECT_ROOT = os.environ.get("PROJECT_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

from control.admittance_controller import AdmittanceController
from control.workspace_controller import WorkspaceController
from envs.interaction_scene import run, wall_force, rmse
from planning.circle_trajectory import CircleTrajectory
from planning.fk import fk
from planning.ik import geometric_jacobian, log_SO3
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

# closed loop
SIM_DT = 0.001
PUSH_ON, PUSH_OFF = 2.0, 6.0            # Scenario A push interval [s]
SA_T = 10.0
SA_SETTLED = (4.5, 6.0)                 # window where the push has settled
SA_TOL_SS = 1e-6                        # [m] exact equilibrium
SA_TRACK_BOUND = 1e-4                   # [m]
SA_LEAK_TOL = 0.02                      # relative, against Lambda at the settled q
SB_T = 10.0                             # two laps of the circle
SB_R, SB_PERIOD = t13.CIRCLE_R, t13.CIRCLE_PERIOD
SB_KE = 1000.0                          # wall stiffness [N/m]
SB_WALL = 0.03                          # wall plane y = c_y + SB_WALL; desired path goes 20 mm in
SB_PEN_TOL = 0.05                       # relative, peak penetration / force vs quasi-steady
SB_WINDOW_TOL = 0.03                    # [s] contact entry / exit, 3 samples
SB_REPEAT_TOL = 0.01                    # relative, lap 2 vs lap 1
SB_RING_SKIP = 0.3                      # [s] after entry, exp(-10 * 0.3) = 5% ringing left
SB_FREE_WINDOW = (7.5, 10.0)
SB_FREE_BOUND = 2e-4                    # [m]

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
    """Roots of the one-step characteristic polynomial of the exact (pdd_c held over Ts) update."""
    return np.sort(np.abs(np.roots([1.0, -(2 - Ts*DD/MD - 0.5*Ts**2*KD/MD),
                                    1 - Ts*DD/MD + 0.5*Ts**2*KD/MD])))[::-1]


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
    record("A3 info: xi_z at 0.1/0.3/0.5 s, discrete at Ts", "mm (slightly ahead of continuous)",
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


# ================================================================ 2. closed-loop checks

def make_adm_callback(adm, ref_fn, state0, cancel):
    """Harness callback for the admittance controller. The admittance state lives in `holder` and
    is replaced by state_next after every sample. ref_fn(t) -> p_d, v_d (6,), a_d (6,), R_d.
    Logs the reference the inner loop got at the sample: p_c, pd_c, pdd_c."""
    holder = {'state': state0}

    def cb(t, q, dq, f_meas, model, data):
        p_d, v_d, a_d, R_d = ref_fn(t)
        state = holder['state']
        _, _, v_c, a_c = adm.step(state, p_d, v_d[:3], a_d[:3], f_meas)     # pure; for logging only
        tau, state_next, p_c, _, _ = adm.compute_torque(q, dq, state, p_d, R_d, v_d, a_d, model, data,
                                                        f_ext=f_meas, cancel_force=cancel)
        holder['state'] = state_next
        return tau, {'p_des': p_d, 'p_c': p_c, 'v_c': v_c, 'a_c': a_c}
    return cb


def run_ok(tag, log):
    ok = (not log['collapsed']) and log['sat_frac'] == 0.0
    record(f"{tag} run sane: no collapse, no torque saturation", "collapsed False, sat 0%",
           f"collapsed {log['collapsed']}, sat {log['sat_frac']*100:.1f}%", ok)
    return ok


def window(log, t0, t1):
    return (log['t'] >= t0) & (log['t'] < t1)


def inner_sampled_model(log):
    """Sampled-data model of the ideal inner loop (xdd = a_k held over Ts, integrated exactly on the
    1 ms grid) fed the logged outer sequence (p_c,k, pd_c,k, pdd_c,k). Returns x - p_c,k at the
    sample instants, shape (n_samples, 3)."""
    n_hold = int(round(log['Ts']/log['sim_dt']))
    dt = log['sim_dt']
    x, v, a = log['p_c'][0].copy(), np.zeros(3), np.zeros(3)
    err = []
    for k in range(len(log['t'])):
        if k % n_hold == 0:
            a = log['a_c'][k] + DP_IN*(log['v_c'][k] - v) + KP_IN*(log['p_c'][k] - x)
            err.append(x - log['p_c'][k])
        x, v = x + v*dt + 0.5*a*dt**2, v + a*dt
    return np.array(err)


def replay_outer(log, ref_fn, n_samples=None, wall=None):
    """Offline replay of the outer model at the controller's sample instants t_k.
    ref_fn(t) -> p_d, v_d (6,), a_d (6,), R_d.
    wall=None: fed the forces the controller saw (every n_hold-th logged row), which must
    reproduce the logged p_c exactly. wall=dict(n, s, k_e): the force is evaluated from the
    replay's own p_c instead, i.e. the idealized world where the hand sits exactly on p_c.
    Returns p_c,k and the force used, shapes (n_samples, 3)."""
    n_hold = int(round(log['Ts']/log['sim_dt']))
    t_seq = log['t'][::n_hold][:n_samples]
    f_seq = log['f_ext'][::n_hold][:n_samples]
    adm = make_admittance()
    state = adm.initial_state(ref_fn(t_seq[0])[0])
    p_c, f_used = [], []
    for t, f_log in zip(t_seq, f_seq):
        p_d, v_d, a_d, _ = ref_fn(t)
        f = f_log if wall is None else wall_force(state[0], wall['n'], wall['s'], wall['k_e'])
        state, p_k, _, _ = adm.step(state, p_d, v_d[:3], a_d[:3], f)
        p_c.append(p_k)
        f_used.append(f)
    return np.array(p_c), np.array(f_used)


def leak_prediction(q):
    """Cancellation off: e_ss = x_c - x = -K_P^-1 Lambda^-1 [f; 0], Lambda at configuration q.
    Returns (p - p_c, e_r) at steady state."""
    model, data = t13.make_sim()
    t13.set_state(model, data, q, np.zeros(N_ARM))
    M = t13.mj_arm_mass(model, data)
    J = geometric_jacobian(q)
    w = (J @ np.linalg.solve(M, J.T)) @ np.r_[F_PUSH, np.zeros(3)]       # Lambda^-1 [f; 0]
    e_ss = -w/KP_IN
    return -e_ss[:3], e_ss[3:]


def scenario_a(cancel):
    tag = "SA" if cancel else "SA(no cancel)"
    T0 = fk(Q_HOME)
    p0, R0 = T0[:3, 3], T0[:3, :3]
    push = lambda t: F_PUSH if PUSH_ON <= t < PUSH_OFF else np.zeros(3)
    ref = lambda t: (p0, np.zeros(6), np.zeros(6), R0)
    adm = make_admittance()
    log = run(make_adm_callback(adm, ref, adm.initial_state(p0), cancel), TS, SA_T, Q_HOME,
              force_fn=push, sim_dt=SIM_DT)
    log['p0'] = p0
    log['e_r'] = np.array([log_SO3(R0 @ R.T) for R in log['R']])
    if not run_ok(tag, log):
        return log

    settled = window(log, *SA_SETTLED)
    if cancel:
        n_hold = int(round(TS/SIM_DT))
        err = np.abs(replay_outer(log, ref)[0] - log['p_c'][::n_hold]).max()
        record("SA-pc logged p_c vs offline replay of the outer model", f"~0 (<{TOL_EXACT:g} m)",
               f"{err:.1e} m", err < TOL_EXACT)

        dev = (log['p'][settled] - p0).mean(axis=0)
        pred = F_PUSH/KD
        err = np.abs(dev - pred).max()
        record("SA-ss settled p - p_d = Kd^-1 f", f"{np.round(pred*1e3, 3).tolist()} mm +/- {SA_TOL_SS*1e6:.0f} um",
               f"{np.round(dev*1e3, 4).tolist()} mm (err {err*1e6:.2f} um)", err < SA_TOL_SS)

        s = slice(None, None, n_hold)               # sample instants: the error the inner loop sees
        d = np.linalg.norm(log['p'][s] - log['p_c'][s], axis=1)
        i_pk = np.argmax(d)
        record("SA-track max |p(t_k) - p_c,k| at the sample instants", f"< {SA_TRACK_BOUND*1e3:.1f} mm",
               f"{d[i_pk]*1e3:.4f} mm at t = {log['t'][s][i_pk]:.2f} s", d[i_pk] < SA_TRACK_BOUND)
        m = np.linalg.norm(inner_sampled_model(log), axis=1)
        record("SA-track info: sampled-data model of the ideal inner loop",
               "0 (p_c = feedforward path)", f"{m.max()*1e3:.4f} mm at t = {log['t'][s][np.argmax(m)]:.2f} s", None)

        er = np.linalg.norm(log['e_r'], axis=1).max()
        record("SA-tilt max |e_r| (pure force, cancellation on)", "< 1 mrad", f"{er*1e3:.4f} mrad", er < 1e-3)

        rel = np.linalg.norm(log['p'][-1] - p0)
        record("SA-rel |p - p_d| at t = 10 s (4 s after release)", "< 1 um", f"{rel*1e6:.3f} um", rel < 1e-6)
    else:
        q_set = log['q'][settled][-1]
        dp_pred, er_pred = leak_prediction(q_set)
        dp = (log['p'][settled] - log['p_c'][settled]).mean(axis=0)     # p_c is constant once settled
        er = log['e_r'][settled].mean(axis=0)
        err_p = np.linalg.norm(dp - dp_pred)/np.linalg.norm(dp_pred)
        err_r = np.linalg.norm(er - er_pred)/np.linalg.norm(er_pred)
        record("SA-leak p - p_c = K_P^-1 (Lambda^-1 [f;0])_p, Lambda at settled q",
               f"{np.round(dp_pred*1e3, 4).tolist()} mm +/- {SA_LEAK_TOL*100:.0f}%",
               f"{np.round(dp*1e3, 4).tolist()} mm ({err_p*100:.2f}%)", err_p < SA_LEAK_TOL)
        record("SA-leak tilt e_r = -K_P^-1 (Lambda^-1 [f;0])_r",
               f"{np.round(er_pred*1e3, 4).tolist()} mrad +/- {SA_LEAK_TOL*100:.0f}%",
               f"{np.round(er*1e3, 4).tolist()} mrad ({err_r*100:.2f}%)", err_r < SA_LEAK_TOL)
        total = (log['p'][settled] - p0).mean(axis=0)[2]
        record("SA-leak info: settled p_z - p_d,z without cancellation", "Kd^-1 f_z + leak",
               f"{total*1e3:.3f} mm (vs -20.000 with cancellation)", None)

    ratio = np.abs(log['tau']).max(axis=0)/log['tau_lim']
    record(f"{tag} info: max |tau_j| as % of limit", "reported",
           f"{ratio.max()*100:.1f}% on joint {np.argmax(ratio) + 1}", None)
    return log


def wall_predictions():
    """Quasi-steady contact model in the idealized world p = p_c (y axis, delta = y_c - s,
    u = y_d - s = r sin(theta) - SB_WALL, theta = Omega t):
        Md delta'' + Dd delta' + (Kd + k_e) delta = Md u'' + Dd u' + Kd u
    Dropping delta'' and delta':
        delta_qs = [r sin(theta) (Kd - Md Omega^2) + Dd r Omega cos(theta) - SB_WALL Kd] / (Kd + k_e)
    Entry is where u = 0 (before contact y_c ~ y_d); exit is where delta_qs = 0, early because
    the damper pulls back while u' < 0. Returns a dict of the predicted numbers."""
    Om = 2*np.pi/SB_PERIOD
    A, B = SB_R*(KD - MD*Om**2), DD*SB_R*Om
    amp, phi = np.hypot(A, B), np.arctan2(B, A)          # A sin + B cos = amp sin(theta + phi)
    th_pk = np.pi/2 - phi
    th_in = np.arcsin(SB_WALL/SB_R)
    th_out = np.pi - np.arcsin(SB_WALL*KD/amp) - phi
    return dict(delta_max=(amp - SB_WALL*KD)/(KD + SB_KE), t_peak=th_pk/Om,
                t_in=th_in/Om, t_out=th_out/Om,
                delta_naive=KD*(SB_R - SB_WALL)/(KD + SB_KE),
                omega_c=np.sqrt((KD + SB_KE)/MD), zeta_c=DD/(2*np.sqrt(MD*(KD + SB_KE))),
                delta_qs=lambda t: np.maximum(0.0, (A*np.sin(Om*t) + B*np.cos(Om*t) - SB_WALL*KD)/(KD + SB_KE)))


def scenario_b():
    """Scenario B: the circle of W2 driven through the admittance controller, with a one-sided
    spring wall y = c_y + 0.03 (k_e = 1000 N/m) cutting the top of the circle; force cancellation on."""
    T0 = fk(Q_HOME)
    p0, R0 = T0[:3, 3], T0[:3, :3]
    center = p0 - np.array([SB_R, 0.0, 0.0])
    circle = CircleTrajectory(center, SB_R, SB_PERIOD, "counterclockwise", SB_T, R0)
    wall = dict(n=np.array([0.0, 1.0, 0.0]), s=center[1] + SB_WALL, k_e=SB_KE)
    pred = wall_predictions()                     # prediction first

    adm = make_admittance()
    log = run(make_adm_callback(adm, circle.evaluate, adm.initial_state(p0), True), TS, SB_T, Q_HOME,
              wall=wall, sim_dt=SIM_DT)
    log.update(p0=p0, center=center, wall=wall, pred=pred)
    log['p_des'] = np.array([circle.evaluate(ti)[0] for ti in log['t']])   # not the held value
    log['e_r'] = np.array([log_SO3(R0 @ R.T) for R in log['R']])
    log['delta'] = log['p'][:, 1] - wall['s']
    if not run_ok("SB", log):
        return log

    n_hold = int(round(TS/SIM_DT))
    t_k = log['t'][::n_hold]
    pc_log = log['p_c'][::n_hold]

    # exact: the outer model is a pure function of the sampled forces
    contact_k = np.flatnonzero(np.any(log['f_ext'][::n_hold] != 0.0, axis=1))
    n_free = contact_k[0] if len(contact_k) else len(t_k)
    pc_free, _ = replay_outer(log, circle.evaluate, n_samples=n_free)
    err = np.abs(pc_free - pc_log[:n_free]).max()
    record(f"SB-start p_c vs replay with f = 0 before first contact (0-{t_k[n_free - 1]:.2f} s)",
           f"~0 (<{TOL_EXACT:g} m)", f"{err:.1e} m", err < TOL_EXACT)
    pc_rep, _ = replay_outer(log, circle.evaluate)
    err = np.abs(pc_rep - pc_log).max()
    record("SB-pc p_c vs replay fed the sampled forces, whole run", f"~0 (<{TOL_EXACT:g} m)",
           f"{err:.1e} m", err < TOL_EXACT)

    # contact physics, per lap
    record("SB info: contact mode omega_c = sqrt((Kd+k_e)/Md), zeta_c = Dd/(2 sqrt(Md(Kd+k_e)))",
           "underdamped", f"{pred['omega_c']:.1f} rad/s, zeta {pred['zeta_c']:.2f}", None)
    # idealized world p = p_c: how much the inner loop (20 rad/s < omega_c) shifts the contact
    pc_ideal, f_ideal = replay_outer(log, circle.evaluate, wall=wall)
    d_ideal = pc_ideal[:, 1] - wall['s']

    laps = []
    for lap in range(2):
        t_off = lap*SB_PERIOD
        w = window(log, t_off, t_off + SB_PERIOD)
        in_c = np.flatnonzero(w & (log['delta'] > 0))
        t_in, t_out = log['t'][in_c[0]], log['t'][in_c[-1]]
        wq = w & (log['t'] >= t_in + SB_RING_SKIP)          # quasi-steady part of the contact
        d = np.where(wq, log['delta'], -np.inf)
        i_pk = np.argmax(d)
        fy = np.abs(log['f_ext'][wq, 1]).max()
        laps.append(d[i_pk])
        tag = f"SB lap {lap + 1}"
        e = abs(d[i_pk] - pred['delta_max'])/pred['delta_max']
        record(f"{tag} peak penetration y - s from entry + {SB_RING_SKIP:g} s (quasi-steady)",
               f"{pred['delta_max']*1e3:.3f} mm at {pred['t_peak'] + t_off:.2f} s +/- {SB_PEN_TOL*100:.0f}%",
               f"{d[i_pk]*1e3:.3f} mm at {log['t'][i_pk]:.2f} s ({e*100:+.1f}%)", e < SB_PEN_TOL)
        e = abs(fy - SB_KE*pred['delta_max'])/(SB_KE*pred['delta_max'])
        record(f"{tag} peak wall force |f_y| from entry + {SB_RING_SKIP:g} s", f"{SB_KE*pred['delta_max']:.3f} N +/- {SB_PEN_TOL*100:.0f}%",
               f"{fy:.3f} N ({e*100:+.1f}%)", e < SB_PEN_TOL)
        ok = abs(t_in - pred['t_in'] - t_off) <= SB_WINDOW_TOL and abs(t_out - pred['t_out'] - t_off) <= SB_WINDOW_TOL
        record(f"{tag} contact interval (exit early: damper pulls back)",
               f"{pred['t_in'] + t_off:.2f} - {pred['t_out'] + t_off:.2f} s +/- {SB_WINDOW_TOL:g} s",
               f"{t_in:.3f} - {t_out:.3f} s", ok)
        c = in_c[(log['t'][in_c] < t_in + 0.15)]
        dc = log['delta'][c]
        j = np.flatnonzero((dc[1:-1] > dc[:-2]) & (dc[1:-1] >= dc[2:]))
        ring = (t_k >= t_in) & (t_k < t_in + 0.15)
        if len(j):
            record(f"{tag} info: entry ringing peak (excess entry speed excites omega_c)",
                   f"{d_ideal[ring].max()*1e3:.3f} mm at {t_k[ring][np.argmax(d_ideal[ring])]:.2f} s (ideal replay)",
                   f"{dc[j[0] + 1]*1e3:.3f} mm at {log['t'][c][j[0] + 1]:.3f} s", None)
    e = abs(laps[1] - laps[0])/laps[0]
    record("SB-repeat lap 2 peak penetration vs lap 1", f"equal +/- {SB_REPEAT_TOL*100:.0f}%",
           f"{laps[1]*1e3:.3f} vs {laps[0]*1e3:.3f} mm ({e*100:.2f}%)", e < SB_REPEAT_TOL)
    record("SB-naive info: stiffness-only Kd d/(Kd + k_e) (misses Dd u')", "mm",
           f"{pred['delta_naive']*1e3:.3f} mm vs measured {max(laps)*1e3:.3f} mm", None)

    d_meas = log['delta'][::n_hold]
    i_d = np.argmax(np.abs(np.maximum(d_meas, 0) - np.maximum(d_ideal, 0)))
    record("SB-replay info: ideal replay (wall at own p_c): peak penetration", "outer model only",
           f"{d_ideal.max()*1e3:.3f} mm at {t_k[np.argmax(d_ideal)]:.2f} s", None)
    record("SB-replay info: max |delta_meas - delta_ideal| at the sample instants", "inner-loop effect",
           f"{abs(max(d_meas[i_d], 0) - max(d_ideal[i_d], 0))*1e3:.3f} mm at {t_k[i_d]:.2f} s", None)
    log['d_ideal'], log['t_k'] = d_ideal, t_k

    # free motion after the second contact: discretization bias of the outer model + inner tracking
    r = rmse(log['t'], log['p_des'], log['p'], *SB_FREE_WINDOW)
    log['rmse'] = r
    record(f"SB-free RMSE |p_d - p| over {SB_FREE_WINDOW[0]:g}-{SB_FREE_WINDOW[1]:g} s",
           f"< {SB_FREE_BOUND*1e3:.1f} mm", f"{r*1e3:.4f} mm", r < SB_FREE_BOUND)
    wk = (t_k >= SB_FREE_WINDOW[0]) & (t_k <= SB_FREE_WINDOW[1])
    pd_k = np.array([circle.evaluate(ti)[0] for ti in t_k[wk]])
    r_c = np.sqrt(np.mean(np.sum((pc_log[wk] - pd_k)**2, axis=1)))
    r_i = np.sqrt(np.mean(np.sum((log['p'][::n_hold][wk] - pc_log[wk])**2, axis=1)))
    r_ideal = np.sqrt(np.mean(np.sum((pc_ideal[wk] - pd_k)**2, axis=1)))
    record("SB-free info: RMSE split at the sample instants, |p_c - p_d| and |p - p_c|",
           f"ideal replay |p_c - p_d|: {r_ideal*1e3:.4f} mm", f"{r_c*1e3:.4f} mm and {r_i*1e3:.4f} mm", None)
    er = np.linalg.norm(log['e_r'], axis=1).max()
    record("SB-tilt max |e_r|", "< 1 mrad", f"{er*1e3:.4f} mrad", er < 1e-3)
    s_min = log['sigma_min'].min()
    record("SB min sigma_min(J) along the run", "> 0.15", f"{s_min:.4f}", s_min > 0.15)
    ratio = np.abs(log['tau']).max(axis=0)/log['tau_lim']
    record("SB info: max |tau_j| as % of limit", "reported",
           f"{ratio.max()*100:.1f}% on joint {np.argmax(ratio) + 1}", None)
    return log


def closed_loop_checks():
    return dict(sa=scenario_a(cancel=True), sa_nc=scenario_a(cancel=False), sb=scenario_b())


def plot(logs, show):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 3, figsize=(16, 9))

    sa, nc = logs['sa'], logs['sa_nc']
    t, p0 = sa['t'], sa['p0']
    for i, lbl in enumerate("xyz"):                 # Sec. 6.4 result 1: p_d, p_c, p per axis
        a = ax[0, i]
        a.plot(t, np.full_like(t, p0[i])*1e3, color="0.6", lw=7, alpha=0.4, solid_capstyle="butt",
               label="p_d (desired)")
        a.plot(t, sa['p_c'][:, i]*1e3, "--", color="C1", lw=1.5, drawstyle="steps-post",
               label="p_c (admittance model)")
        a.plot(t, sa['p'][:, i]*1e3, color="C0", lw=1.0, label="p, cancellation on")
        a.plot(nc['t'], nc['p'][:, i]*1e3, color="C3", lw=1.0, label="p, cancellation off")
        a.axvspan(PUSH_ON, PUSH_OFF, color="r", alpha=0.06)
        a.set(title=f"SA: p_{lbl}", xlabel="t [s]", ylabel="[mm]")
    ax[0, 2].set_title("SA: p_z (push -2 N in z, 2-6 s)")

    a = ax[1, 0]                                    # Sec. 6.4 result 2
    for i, lbl in enumerate("xyz"):
        a.plot(t, sa['f_ext'][:, i], label=f"f_{lbl}")
    a.set(title="SA: external force", xlabel="t [s]", ylabel="[N]")

    a = ax[1, 1]                                    # Sec. 6.4 result 3 (tilt instead of pitch)
    a.plot(t, np.linalg.norm(sa['e_r'], axis=1)*1e3, color="C0", label="cancellation on")
    a.plot(nc['t'], np.linalg.norm(nc['e_r'], axis=1)*1e3, color="C3", label="cancellation off")
    a.axvspan(PUSH_ON, PUSH_OFF, color="r", alpha=0.06)
    a.set(title="SA: hand tilt |e_r| (R_d constant)", xlabel="t [s]", ylabel="[mrad]")

    a = ax[1, 2]                                    # Sec. 6.4 result 4
    for j in range(N_ARM):
        a.plot(t, sa['tau'][:, j], label=f"tau{j + 1}")
    a.axvspan(PUSH_ON, PUSH_OFF, color="r", alpha=0.06)
    a.set(title="SA: control torques (cancellation on)", xlabel="t [s]", ylabel="[N.m]")

    for a in ax.flat:
        a.grid(True, alpha=0.3)
        if a.get_legend_handles_labels()[0]:
            a.legend(fontsize=8)
    fig.suptitle("AdmittanceController closed loop (Md = 1, Dd = 20, Kd = 100; inner Kp = 400, Kd = 40)")
    plt.tight_layout()
    path = os.path.join(PROJECT_ROOT, "assets", "test14_admittance_verification.png")
    plt.savefig(path, dpi=150)
    print(f"plot saved to {path}")
    if show:
        plt.show()


def plot_b(sb, show):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 3, figsize=(16, 9))
    t, wall, pred = sb['t'], sb['wall'], sb['pred']
    contact = sb['delta'] > 0

    def shade(a):
        edges = np.flatnonzero(np.diff(contact.astype(int)))
        starts = [t[i + 1] for i in edges if not contact[i]]
        ends = [t[i] for i in edges if contact[i]]
        for t0, t1 in zip(starts, ends):
            a.axvspan(t0, t1, color="r", alpha=0.07)

    a = ax[0, 0]                                    # x-y path with the wall
    th = np.linspace(0, 2*np.pi, 400)
    c = sb['center']
    a.plot(c[0] + SB_R*np.cos(th), c[1] + SB_R*np.sin(th), color="0.6", lw=8, alpha=0.4,
           solid_capstyle="butt", label="p_d (desired circle)")
    a.plot(sb['p_c'][:, 0], sb['p_c'][:, 1], "--", color="C1", lw=1.2, label="p_c (admittance model)")
    a.plot(sb['p'][:, 0], sb['p'][:, 1], color="C0", lw=0.9, label="p (hand)")
    a.axhline(wall['s'], color="k", lw=1.5)
    a.axhspan(wall['s'], c[1] + 1.3*SB_R, color="k", alpha=0.08, label="wall (y > s)")
    a.set(title="SB: x-y path", xlabel="x [m]", ylabel="y [m]", aspect="equal",
          ylim=(c[1] - 1.2*SB_R, c[1] + 1.3*SB_R))

    a = ax[0, 1]                                    # y(t)
    s_mm = wall['s']*1e3
    a.plot(t, sb['p_des'][:, 1]*1e3 - s_mm, color="0.6", lw=7, alpha=0.4, solid_capstyle="butt", label="p_d,y")
    a.plot(t, sb['p_c'][:, 1]*1e3 - s_mm, "--", color="C1", lw=1.2, drawstyle="steps-post", label="p_c,y")
    a.plot(t, sb['p'][:, 1]*1e3 - s_mm, color="C0", lw=0.9, label="p_y")
    a.axhline(0, color="k", lw=1.2, label="wall")
    shade(a)
    a.set(title="SB: y relative to the wall (shaded = in contact)", xlabel="t [s]", ylabel="y - s [mm]")

    a = ax[0, 2]                                    # penetration: measured, ideal replay, quasi-steady
    a.plot(t, np.maximum(sb['delta'], 0)*1e3, color="C0", lw=1.2, label="measured y - s")
    a.plot(sb['t_k'], np.maximum(sb['d_ideal'], 0)*1e3, "--", color="C1", lw=1.2,
           drawstyle="steps-post", label="ideal replay (p = p_c)")
    tt = t % SB_PERIOD
    qs = np.where((tt >= pred['t_in']) & (tt <= pred['t_out']), pred['delta_qs'](t), 0.0)
    a.plot(t, qs*1e3, ":", color="k", lw=1.5, label="quasi-steady formula")
    a.axhline(pred['delta_naive']*1e3, color="C3", lw=0.8, alpha=0.7, label="naive Kd d/(Kd+k_e)")
    a.set(title="SB: penetration", xlabel="t [s]", ylabel="[mm]", xlim=(0, SB_T))

    a = ax[1, 0]
    a.plot(t, sb['f_ext'][:, 1], color="C0", label="f_y (wall)")
    a.axhline(-SB_KE*pred['delta_max'], color="k", ls=":", lw=1, label=f"-{SB_KE*pred['delta_max']:.2f} N predicted")
    shade(a)
    a.set(title="SB: wall force", xlabel="t [s]", ylabel="[N]")

    a = ax[1, 1]
    a.plot(t, np.linalg.norm(sb['e_r'], axis=1)*1e3, color="C0")
    shade(a)
    a.set(title="SB: hand tilt |e_r| (R_d constant)", xlabel="t [s]", ylabel="[mrad]")

    a = ax[1, 2]
    for j in range(N_ARM):
        a.plot(t, sb['tau'][:, j], label=f"tau{j + 1}")
    shade(a)
    a.set(title="SB: control torques", xlabel="t [s]", ylabel="[N.m]")

    for a in ax.flat:
        a.grid(True, alpha=0.3)
        if a.get_legend_handles_labels()[0]:
            a.legend(fontsize=8)
    fig.suptitle(f"Admittance + wall (k_e = {SB_KE:g} N/m, wall 20 mm inside the circle; "
                 f"Md = 1, Dd = 20, Kd = 100)")
    plt.tight_layout()
    path = os.path.join(PROJECT_ROOT, "assets", "test14b_admittance_wall.png")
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
    print("AdmittanceController verification")
    print("1. unit checks")
    unit_checks()
    print("2. closed-loop checks (Ts = 0.01 s ZOH, sim dt = 1 ms)")
    logs = closed_loop_checks()
    n_fail = print_table()
    plot(logs, show)
    if not logs['sb']['collapsed']:
        plot_b(logs['sb'], show)
    return n_fail


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", action="store_true", help="show the plot window")
    sys.exit(1 if main(ap.parse_args().show) else 0)
