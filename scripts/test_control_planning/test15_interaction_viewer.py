"""
Live MuJoCo viewer for the workspace (test13) and admittance (test14) scenarios.

Runs the same closed loop as envs/interaction_scene.run (controller sampled every Ts = 10 ms with
its torque held in between, 1 ms physics, torques clipped to the Panda limits, external force on
the hand evaluated every physics step) in real time, with the same controller callbacks the tests
use, and draws:
  green sphere + trail  : desired position p_d
  orange sphere + trail : admittance reference p_c (admittance scenarios only)
  blue trail            : actual hand position p
  red arrow             : external force on the hand (push or wall reaction), pointing where it pushes
  grey slab             : the wall (scenario SB)

Scenarios:
  W1     workspace controller, step of --step metres along +x (test13 uses 1 cm; default 5 cm here)
  W2     workspace controller, the 5 cm circle (period 5 s), two laps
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
from planning.ik import log_SO3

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


SCENARIOS = ["W1", "W2", "SA", "SA-nc", "SB"]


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


def draw(scn, info, trails, p_hand, f, slab):
    scn.ngeom = 0
    add_geom(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [0.012, 0, 0], info['p_des'], RGBA_DES)
    if 'p_c' in info:
        add_geom(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [0.010, 0, 0], info['p_c'], RGBA_PC)
    for key, rgba in (('des', RGBA_DES), ('pc', RGBA_PC), ('act', RGBA_ACT)):
        for p in trails[key]:
            add_geom(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [0.0025, 0, 0], p, rgba)
    fn = np.linalg.norm(f)
    if fn > 1e-6:
        length = min(FORCE_SCALE*fn, FORCE_MAX_LEN)
        add_arrow(scn, p_hand - length*f/fn, p_hand, RGBA_FORCE)
    if slab is not None:
        add_geom(scn, mujoco.mjtGeom.mjGEOM_BOX, slab[1], slab[0], RGBA_WALL)


# ---------------------------------------------------------------- loop (same as interaction_scene.run)

def run_episode(viewer, model, data, name, args):
    sc = build(name, args)
    hand = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'hand')
    tau_lim = model.actuator_forcerange[:N_ARM, 1]
    n_hold = int(round(TS/SIM_DT))
    R0 = fk(Q_HOME)[:3, :3]

    mujoco.mj_resetData(model, data)
    data.qpos[:N_ARM] = Q_HOME
    mujoco.mj_forward(model, data)

    trails = dict(des=[], pc=[], act=[])
    tau, info = np.zeros(N_ARM), None
    n_samples = n_sat = 0
    max_pen = 0.0
    print(f"\n[{name}] {sc['info']}, {sc['T']:g} s at {args.speed:g}x real time")
    clock0 = time.perf_counter()

    for k in range(int(round(sc['T']/SIM_DT))):
        if not viewer.is_running():
            return False
        t = k*SIM_DT
        mujoco.mj_step1(model, data)
        q, dq = data.qpos[:N_ARM].copy(), data.qvel[:N_ARM].copy()
        p = data.xpos[hand].copy()

        f = np.asarray(sc['push'](t), dtype=float)
        if sc['wall'] is not None:
            f = f + wall_force(p, sc['wall']['n'], sc['wall']['s'], sc['wall']['k_e'])
            max_pen = max(max_pen, sc['wall']['n'] @ p - sc['wall']['s'])

        if k % n_hold == 0:
            tau, info = sc['cb'](t, q, dq, f.copy(), model, data)
            n_samples += 1
            n_sat += np.any(np.abs(tau) >= tau_lim)
            tau = np.clip(tau, -tau_lim, tau_lim)

        data.qfrc_applied[:N_ARM] = tau + (ext_torque(model, data, hand, f) if np.any(f) else 0.0)
        mujoco.mj_step2(model, data)
        if not np.all(np.isfinite(data.qpos)):
            print(f"  t={t:5.2f}s  simulation diverged, stopping")
            return True

        if k % TRAIL_EVERY == 0:
            trails['des'].append(np.array(info['p_des']))
            if 'p_c' in info:
                trails['pc'].append(np.array(info['p_c']))
            trails['act'].append(p)
            for v in trails.values():
                del v[:-TRAIL_LEN]

        if k % 500 == 0:
            e_r = log_SO3(R0 @ data.xmat[hand].reshape(3, 3).T)
            line = f"  t={t:5.2f}s  |p_d - p|={np.linalg.norm(info['p_des'] - p)*1e3:7.2f} mm"
            if 'p_c' in info:
                line += f"  |p_c - p|={np.linalg.norm(info['p_c'] - p)*1e3:6.3f} mm"
            line += f"  |f|={np.linalg.norm(f):5.2f} N  |e_r|={np.linalg.norm(e_r)*1e3:5.2f} mrad"
            print(line + f"  max|tau|={np.abs(tau).max():5.1f} N.m")

        if k % SYNC_EVERY == 0:
            draw(viewer.user_scn, info, trails, p, f, sc.get('slab'))
            viewer.sync()
            lag = t/args.speed - (time.perf_counter() - clock0)
            if lag > 0:
                time.sleep(lag)

    tail = f", max wall penetration {max_pen*1e3:.3f} mm" if sc['wall'] is not None else ""
    print(f"  done: torque saturated in {n_sat/max(n_samples, 1)*100:.1f}% of samples{tail}")
    return True


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", choices=SCENARIOS + ["all"], default="SB")
    ap.add_argument("--speed", type=float, default=1.0, help="real-time factor (0.5 = half speed)")
    ap.add_argument("--loop", action="store_true", help="repeat until the viewer is closed")
    ap.add_argument("--step", type=float, default=0.05, help="W1 step size [m] (test13 uses 0.01)")
    ap.add_argument("--force", type=float, default=float(-t14.F_PUSH[2]), help="SA push magnitude [N]")
    args = ap.parse_args()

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
