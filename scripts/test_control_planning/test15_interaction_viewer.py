"""
Live MuJoCo viewer for the workspace (test13) and admittance (test14) scenarios.

Runs the same closed loop as envs/interaction_scene.run (controller sampled every Ts = 10 ms with
its torque held in between, 1 ms physics, torques clipped to the Panda limits, external force on
the hand evaluated every physics step) in real time, with the same controller callbacks the tests
use, and draws:
  green sphere + trail  : desired position p_d
  orange sphere + trail : admittance reference p_c (admittance scenarios only)
  blue trail            : actual hand position p
  purple trail          : elbow (link4) position (scenario NS)
  red arrow             : external force (push or wall reaction) at the point it acts, pointing where it pushes
  grey slab             : the wall (scenario SB)

Scenarios:
  W1     workspace controller, step of --step metres along +x (test13 uses 1 cm; default 5 cm here)
  W2     workspace controller, the 5 cm circle (period 5 s), two laps
  NS     workspace controller holding the hand still while a link (default: the elbow, link4) is
         disturbed. Two ways to disturb it (--mode):
           force  (default) a force you enter, applied from 1 s to 5 s, then released:
                  --elbow-force 10        -> 10 N along +y
                  --elbow-force 0 15 -5   -> the vector (0, 15, -5) N
                  --body link6            -> push a different link instead of link4
           mouse  no scripted force; runs until the window is closed. Double-click a link to select
                  it, then Ctrl + right-drag pulls it with a spring (Ctrl + left-drag twists it).
         The 7-DOF arm has one redundant degree of freedom (the elbow swinging about the
         shoulder-wrist line); the 6-D task does not see it, and only the weak posture term
         N^T [Kn (q_null - q) - Dn dq] (Kn = 10) resists it, so the elbow swings (27 mm at 10 N).
         The push is not purely in the null space: with tau_d = J_b^T f the task closed loop is
         e'' + K_D e' + K_P e = -J M^-1 tau_d (the N^T term drops out because J M^-1 N^T = 0), so
         the hand settles at x - x_d = K_P^-1 J M^-1 tau_d, printed at the start of a force run:
         2.6 mm and 30 mrad at 10 N on link4, mostly a yaw about z, because the real task stiffness
         is Lambda K_P and Lambda is small for rotations of the light wrist. Neither the entered
         force nor the mouse force is measured by the controller.
  SA     admittance, hold the start pose, push (0, 0, -F) N from 2 s to 6 s, force cancellation on
  SA-nc  the same with force cancellation off (the hand sinks a little further and tilts)
  SB     admittance, the circle of W2 with a 1000 N/m wall at y = c_y + 0.03 (20 mm into the path)

--force sets the SA push magnitude (default 2 N, as in test14; Kd = 100 N/m gives 1 cm per N, so
--force 10 shows a 10 cm sag).

Run:  python scripts/test_control_planning/test15_interaction_viewer.py --scenario SB [--speed 0.5] [--loop]
"""
import os
import sys
import time
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test13_workspace_verification as t13     # also puts the project root on sys.path
import test14_admittance_verification as t14

import numpy as np
import mujoco
import mujoco.viewer

from envs.interaction_scene import make_sim, ext_torque, wall_force
from planning.circle_trajectory import CircleTrajectory
from planning.fk import fk
from planning.ik import geometric_jacobian, log_SO3

N_ARM = t13.N_ARM
Q_HOME = t13.Q_HOME
SIM_DT = 0.001
TS = 0.01

SYNC_EVERY = 16          # physics steps per viewer frame (~60 fps at 1 ms)
TRAIL_EVERY = 20         # physics steps per trail point
TRAIL_LEN = 500
FORCE_SCALE = 0.03       # arrow length [m] per newton
FORCE_MAX_LEN = 0.3

RGBA_DES = np.array([0.1, 0.8, 0.2, 0.9], dtype=np.float32)
RGBA_PC = np.array([1.0, 0.55, 0.0, 0.9], dtype=np.float32)
RGBA_ACT = np.array([0.1, 0.4, 1.0, 0.9], dtype=np.float32)
RGBA_FORCE = np.array([0.9, 0.1, 0.1, 1.0], dtype=np.float32)
RGBA_WALL = np.array([0.6, 0.6, 0.6, 0.35], dtype=np.float32)
RGBA_ELBOW = np.array([0.6, 0.2, 0.8, 0.9], dtype=np.float32)


# ---------------------------------------------------------------- scenarios

def build(name, args):
    """Returns dict(cb, T, push(t), wall, slab) for one scenario; cb is the harness-style callback
    cb(t, q, dq, f, model, data) -> (tau, info) with info['p_des'] and, for admittance, info['p_c']."""
    T0 = fk(Q_HOME)
    p0, R0 = T0[:3, 3], T0[:3, :3]
    center = p0 - np.array([t13.CIRCLE_R, 0.0, 0.0])
    no_push = lambda t: np.zeros(3)

    if name == "W1":
        p_d = p0 + np.array([args.step, 0.0, 0.0])
        ref = lambda t: (p_d, np.zeros(6), np.zeros(6), R0)
        return dict(cb=t13.make_ws_callback(t13.make_controller(), ref), T=3.0, push=no_push, wall=None,
                    info=f"workspace step {args.step*100:g} cm along +x (Kp = 100, critically damped)")
    if name == "W2":
        circle = CircleTrajectory(center, t13.CIRCLE_R, t13.CIRCLE_PERIOD, "counterclockwise", 10.0, R0)
        return dict(cb=t13.make_ws_callback(t13.make_controller(), circle.evaluate), T=10.0, push=no_push,
                    wall=None, info="workspace circle r = 5 cm, period 5 s, two laps")
    if name == "NS":
        ref = lambda t: (p0, np.zeros(6), np.zeros(6), R0)
        cb = t13.make_ws_callback(t13.make_controller(), ref)
        if args.mode == "mouse":
            return dict(cb=cb, T=1e9, push=no_push, wall=None, push_body=args.body,
                        info=f"workspace hold, disturb the arm with the mouse (double-click a link, "
                             f"Ctrl + right-drag); tracking {args.body}; close the window to stop")
        ef = np.atleast_1d(np.asarray(args.elbow_force, dtype=float))
        f_vec = np.array([0.0, ef[0], 0.0]) if ef.size == 1 else ef
        if f_vec.shape != (3,):
            raise ValueError("--elbow-force takes 1 number (along +y) or 3 numbers (fx fy fz)")
        push = lambda t: f_vec if NS_ON <= t < NS_OFF else np.zeros(3)
        return dict(cb=cb, T=NS_T, push=push, wall=None, push_body=args.body,
                    info=f"workspace hold, {args.body} pushed with f = {np.round(f_vec, 2).tolist()} N from "
                         f"{NS_ON:g} to {NS_OFF:g} s (posture stiffness Kn = {t13.KN:g})")
    if name in ("SA", "SA-nc"):
        f_push = np.array([0.0, 0.0, -args.force])
        push = lambda t: f_push if t14.PUSH_ON <= t < t14.PUSH_OFF else np.zeros(3)
        ref = lambda t: (p0, np.zeros(6), np.zeros(6), R0)
        adm = t14.make_admittance()
        cancel = name == "SA"
        return dict(cb=t14.make_adm_callback(adm, ref, adm.initial_state(p0), cancel), T=10.0, push=push,
                    wall=None, info=f"admittance, push {args.force:g} N down from {t14.PUSH_ON:g} to "
                                    f"{t14.PUSH_OFF:g} s, predicted sag {args.force/t14.KD*1e3:.0f} mm, "
                                    f"cancellation {'on' if cancel else 'off'}")
    if name == "SB":
        circle = CircleTrajectory(center, t14.SB_R, t14.SB_PERIOD, "counterclockwise", t14.SB_T, R0)
        wall = dict(n=np.array([0.0, 1.0, 0.0]), s=center[1] + t14.SB_WALL, k_e=t14.SB_KE)
        adm = t14.make_admittance()
        return dict(cb=t14.make_adm_callback(adm, circle.evaluate, adm.initial_state(p0), True), T=t14.SB_T,
                    push=no_push, wall=wall,
                    slab=(np.array([center[0], wall['s'] + 0.002, p0[2]]), [0.09, 0.002, 0.08]),
                    info=f"admittance circle into a {t14.SB_KE:g} N/m wall, predicted peak penetration "
                         f"{t14.wall_predictions()['delta_max']*1e3:.2f} mm")
    raise ValueError(name)


SCENARIOS = ["W1", "W2", "NS", "SA", "SA-nc", "SB"]
NS_ON, NS_OFF, NS_T = 1.0, 5.0, 9.0


# ---------------------------------------------------------------- drawing

def add_geom(scn, gtype, size, pos, rgba, mat=np.eye(3)):
    if scn.ngeom >= scn.maxgeom:
        return
    mujoco.mjv_initGeom(scn.geoms[scn.ngeom], gtype, np.asarray(size, float), np.asarray(pos, float),
                        np.asarray(mat, float).flatten(), rgba)
    scn.ngeom += 1


def add_arrow(scn, start, end, rgba):
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.eye(3).flatten(), rgba)
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, 0.006, np.asarray(start, float), np.asarray(end, float))
    scn.ngeom += 1


def draw(scn, info, trails, p_push, f, slab):
    scn.ngeom = 0
    add_geom(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [0.012, 0, 0], info['p_des'], RGBA_DES)
    if 'p_c' in info:
        add_geom(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [0.010, 0, 0], info['p_c'], RGBA_PC)
    for key, rgba in (('des', RGBA_DES), ('pc', RGBA_PC), ('act', RGBA_ACT), ('elbow', RGBA_ELBOW)):
        for p in trails[key]:
            add_geom(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [0.0025, 0, 0], p, rgba)
    fn = np.linalg.norm(f)
    if fn > 1e-6:
        length = min(FORCE_SCALE*fn, FORCE_MAX_LEN)
        add_arrow(scn, p_push - length*f/fn, p_push, RGBA_FORCE)
    if slab is not None:
        add_geom(scn, mujoco.mjtGeom.mjGEOM_BOX, slab[1], slab[0], RGBA_WALL)


# ---------------------------------------------------------------- loop (same as interaction_scene.run)

def run_episode(viewer, model, data, name, args):
    sc = build(name, args)
    hand = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'hand')
    pushed = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, sc.get('push_body', 'hand'))
    on_hand = pushed == hand
    tau_lim = model.actuator_forcerange[:N_ARM, 1]
    n_hold = int(round(TS/SIM_DT))
    R0 = fk(Q_HOME)[:3, :3]

    mujoco.mj_resetData(model, data)
    data.qpos[:N_ARM] = Q_HOME
    mujoco.mj_forward(model, data)

    trails = dict(des=[], pc=[], act=[], elbow=[])
    tau, info = np.zeros(N_ARM), None
    n_samples = n_sat = 0
    max_pen = 0.0
    p_body0 = data.xpos[pushed].copy()
    max_hand = max_body = 0.0
    dur = "until closed" if sc['T'] > 1e8 else f"{sc['T']:g} s"
    print(f"\n[{name}] {sc['info']}, {dur} at {args.speed:g}x real time")
    f_on = np.asarray(sc['push'](NS_ON), dtype=float)
    if not on_hand and np.any(f_on):
        M = t13.mj_arm_mass(model, data)
        w = geometric_jacobian(Q_HOME) @ np.linalg.solve(M, ext_torque(model, data, pushed, f_on))/t13.KP
        print(f"  predicted settled hand error K_P^-1 J M^-1 J_b^T f: {np.linalg.norm(w[:3])*1e3:.2f} mm, "
              f"{np.linalg.norm(w[3:])*1e3:.1f} mrad (at q_home)")
    clock0 = time.perf_counter()

    for k in range(int(round(sc['T']/SIM_DT))):
        if not viewer.is_running():
            return False
        t = k*SIM_DT
        mujoco.mj_step1(model, data)
        q, dq = data.qpos[:N_ARM].copy(), data.qvel[:N_ARM].copy()
        p = data.xpos[hand].copy()

        f_push = np.asarray(sc['push'](t), dtype=float)
        f = f_push if on_hand else np.zeros(3)            # force at the hand, what the sensor reads
        if sc['wall'] is not None:
            f = f + wall_force(p, sc['wall']['n'], sc['wall']['s'], sc['wall']['k_e'])
            max_pen = max(max_pen, sc['wall']['n'] @ p - sc['wall']['s'])

        if k % n_hold == 0:
            tau, info = sc['cb'](t, q, dq, f.copy(), model, data)
            n_samples += 1
            n_sat += np.any(np.abs(tau) >= tau_lim)
            tau = np.clip(tau, -tau_lim, tau_lim)

        data.qfrc_applied[:N_ARM] = tau + (ext_torque(model, data, hand, f) if np.any(f) else 0.0)
        if not on_hand and np.any(f_push):
            data.qfrc_applied[:N_ARM] += ext_torque(model, data, pushed, f_push)
        if not on_hand:
            max_hand = max(max_hand, np.linalg.norm(p - info['p_des']))
            max_body = max(max_body, np.linalg.norm(data.xpos[pushed] - p_body0))
        mujoco.mj_step2(model, data)
        if not np.all(np.isfinite(data.qpos)):
            print(f"  t={t:5.2f}s  simulation diverged, stopping")
            return True

        if k % TRAIL_EVERY == 0:
            trails['des'].append(np.array(info['p_des']))
            if 'p_c' in info:
                trails['pc'].append(np.array(info['p_c']))
            trails['act'].append(p)
            if not on_hand:
                trails['elbow'].append(data.xpos[pushed].copy())
            for v in trails.values():
                del v[:-TRAIL_LEN]

        if k % 500 == 0:
            e_r = log_SO3(R0 @ data.xmat[hand].reshape(3, 3).T)
            line = f"  t={t:5.2f}s  |p_d - p|={np.linalg.norm(info['p_des'] - p)*1e3:7.2f} mm"
            if 'p_c' in info:
                line += f"  |p_c - p|={np.linalg.norm(info['p_c'] - p)*1e3:6.3f} mm"
            if not on_hand:
                line += f"  {sc['push_body']} moved {np.linalg.norm(data.xpos[pushed] - p_body0)*1e3:6.1f} mm"
            f_mouse = np.linalg.norm(data.xfrc_applied[:, :3].sum(axis=0))
            if f_mouse > 1e-6:
                line += f"  mouse {f_mouse:5.1f} N"
            line += f"  |f|={np.linalg.norm(f_push if not on_hand else f):5.2f} N  |e_r|={np.linalg.norm(e_r)*1e3:5.2f} mrad"
            print(line + f"  max|tau|={np.abs(tau).max():5.1f} N.m")

        if k % SYNC_EVERY == 0:
            draw(viewer.user_scn, info, trails, data.xpos[pushed].copy(), f_push if not on_hand else f,
                 sc.get('slab'))
            viewer.sync()
            lag = t/args.speed - (time.perf_counter() - clock0)
            if lag > 0:
                time.sleep(lag)

    tail = f", max wall penetration {max_pen*1e3:.3f} mm" if sc['wall'] is not None else ""
    if not on_hand:
        tail += f", max hand error {max_hand*1e3:.3f} mm, max {sc['push_body']} motion {max_body*1e3:.1f} mm"
    print(f"  done: torque saturated in {n_sat/max(n_samples, 1)*100:.1f}% of samples{tail}")
    return True


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", choices=SCENARIOS + ["all"], default="SB")
    ap.add_argument("--speed", type=float, default=1.0, help="real-time factor (0.5 = half speed)")
    ap.add_argument("--loop", action="store_true", help="repeat until the viewer is closed")
    ap.add_argument("--step", type=float, default=0.05, help="W1 step size [m] (test13 uses 0.01)")
    ap.add_argument("--mode", choices=["force", "mouse"], default="force",
                    help="NS: scripted force you enter (force) or push it yourself (mouse)")
    ap.add_argument("--elbow-force", type=float, nargs="+", default=[10.0],
                    help="NS force mode: one number = N along +y, three numbers = fx fy fz [N]")
    ap.add_argument("--body", default="link4", help="NS: link that is pushed / tracked (default link4)")
    ap.add_argument("--force", type=float, default=float(-t14.F_PUSH[2]), help="SA push magnitude [N]")
    args = ap.parse_args()

    if args.scenario == "all":
        args.mode = "force"                      # mouse mode never ends on its own
    names = SCENARIOS if args.scenario == "all" else [args.scenario]
    model, data = make_sim(Q_HOME, SIM_DT)
    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.distance = 1.4
        viewer.cam.azimuth = 135
        viewer.cam.elevation = -25
        viewer.cam.lookat[:] = fk(Q_HOME)[:3, 3]
        try:
            running = True
            while running:
                for name in names:
                    running = run_episode(viewer, model, data, name, args)
                    if not running:
                        break
                    time.sleep(1.0)
                if not args.loop:
                    break
            while running and viewer.is_running():   # keep the final pose on screen until closed
                viewer.sync()
                time.sleep(0.05)
        except KeyboardInterrupt:
            print("\ninterrupted, closing viewer")
