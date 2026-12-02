"""
Live MuJoCo viewer for the test11 impedance scenarios.

Runs the same closed loop as test11_impedance_verification.py (zero-order-hold
controller, torques clipped to the Panda limits) in real time, and draws:
  green sphere + trail : commanded flange position p_des
  blue trail           : actual flange position
  red arrow            : external force on the flange (push or wall reaction)
  grey slab            : the virtual wall (scenario B)

Scenarios:
  A          -10 N push at t = 1 s, lightly damped (D = 5), Ts = 0.01
  B          into a 1000 N/m wall, hold, retract, then a free-space circle (D = 20)
  D300-10ms  scenario A with D = 300 at Ts = 0.01  -> predicted unstable
  D300-1ms   scenario A with D = 300 at Ts = 0.001 -> predicted stable
  S          40 N sideways (+y) push from 1 s to 5 s, then released (D = 20);
             --force sets the magnitude (up to ~120 N stays within the torque limits)
  F          40 N forward pull on the hand, away from the base (+x), 1 s to 5 s, then
             released (D = 20); --force sets the magnitude (torque saturates above ~160 N).

--decoupled runs the decoupled controller of test12 (block-diagonal Lambda, Kr = 1000),
which keeps the end-effector orientation fixed under pure forces.

Run:  python scripts/test_control_planning/test11_viewer.py --scenario F [--force 80] [--decoupled] [--speed 0.5] [--loop]
"""
import os
import sys
import time
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test11_impedance_verification as tv   # also puts the project root on sys.path

import numpy as np
import mujoco
import mujoco.viewer

# force: world-frame push on the flange [N], applied over [on, off) seconds
SCENARIOS = {
    "A":         dict(Dp=tv.D_LIGHT, Ts=0.01,  T=6.0,  force=tv.F_EXT, on=1.0, off=np.inf, wall=False),
    "B":         dict(Dp=tv.D_SPEC,  Ts=0.01,  T=13.0, force=None,     on=0.0, off=0.0,    wall=True),
    "D300-10ms": dict(Dp=tv.D_HIGH,  Ts=0.01,  T=6.0,  force=tv.F_EXT, on=1.0, off=np.inf, wall=False),
    "D300-1ms":  dict(Dp=tv.D_HIGH,  Ts=0.001, T=20.0, force=tv.F_EXT, on=1.0, off=np.inf, wall=False),
    "S":         dict(Dp=tv.D_SPEC,  Ts=0.01,  T=tv.SIDE_OFF + 4.0, force=tv.F_SIDE,
                      on=tv.SIDE_ON, off=tv.SIDE_OFF, wall=False),
    "F":         dict(Dp=tv.D_SPEC,  Ts=0.01,  T=tv.SIDE_OFF + 4.0, force=tv.F_FRONT,
                      on=tv.SIDE_ON, off=tv.SIDE_OFF, wall=False),
}
SYNC_EVERY = 16          # physics steps per viewer frame (~60 fps at 1 ms)
TRAIL_EVERY = 20         # physics steps per trail point
TRAIL_LEN = 400
FORCE_SCALE = 0.01       # arrow length [m] per newton
FORCE_MAX_LEN = 0.3      # arrow length cap [m], so large pushes stay on screen

RGBA_DES = np.array([0.1, 0.8, 0.2, 0.9], dtype=np.float32)
RGBA_ACT = np.array([0.1, 0.4, 1.0, 0.9], dtype=np.float32)
RGBA_FORCE = np.array([0.9, 0.1, 0.1, 1.0], dtype=np.float32)
RGBA_WALL = np.array([0.6, 0.6, 0.6, 0.35], dtype=np.float32)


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


def draw(scn, p_des, trail_des, trail_act, p_hand, f_ext, wall_centre):
    scn.ngeom = 0
    add_geom(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [0.012, 0, 0], p_des, RGBA_DES)
    for p in trail_des:
        add_geom(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [0.003, 0, 0], p, RGBA_DES)
    for p in trail_act:
        add_geom(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [0.003, 0, 0], p, RGBA_ACT)
    if np.linalg.norm(f_ext) > 1e-6:
        length = min(FORCE_SCALE*np.linalg.norm(f_ext), FORCE_MAX_LEN)
        add_arrow(scn, p_hand - length*f_ext/np.linalg.norm(f_ext), p_hand, RGBA_FORCE)   # points where it pushes
    if wall_centre is not None:
        add_geom(scn, mujoco.mjtGeom.mjGEOM_BOX, [0.25, 0.002, 0.25], wall_centre, RGBA_WALL)


def run_episode(viewer, model, data, name, cfg, speed):
    g = tv.make_gains(Dp=cfg['Dp'])
    ctrl = tv.make_controller(g)
    hand = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'hand')
    tau_lim = model.actuator_forcerange[:tv.N_ARM, 1]
    n_hold = int(round(cfg['Ts']/tv.SIM_DT))

    mujoco.mj_resetData(model, data)
    data.qpos[:tv.N_ARM] = tv.Q_HOME
    mujoco.mj_forward(model, data)
    T0 = tv.fk(tv.Q_HOME)
    p0, R0 = T0[:3, 3], T0[:3, :3]
    s_wall = tv.WALL_N @ p0 + tv.WALL_GAP
    wall_centre = p0 + (tv.WALL_GAP + 0.002)*tv.WALL_N if cfg['wall'] else None   # slab face on the wall plane
    traj = tv.wall_trajectory if cfg['wall'] else None

    trail_des, trail_act = [], []
    tau = np.zeros(tv.N_ARM)
    n_samples = n_sat = 0
    push = "" if cfg['force'] is None else (f", push {np.linalg.norm(cfg['force']):g} N"
                                            + (f" from {cfg['on']:g} s to {cfg['off']:g} s" if np.isfinite(cfg['off'])
                                               else f" from {cfg['on']:g} s"))
    print(f"\n[{name}] D={cfg['Dp']:g}, Ts={cfg['Ts']*1e3:g} ms{push}, {cfg['T']:g} s at {speed:g}x real time")
    wall_clock0 = time.perf_counter()

    for k in range(int(round(cfg['T']/tv.SIM_DT))):
        if not viewer.is_running():
            return False
        t = k*tv.SIM_DT
        mujoco.mj_step1(model, data)
        p = data.xpos[hand].copy()
        R = data.xmat[hand].reshape(3, 3)
        p_des, v_des = traj(t, p0) if traj else (p0, np.zeros(3))

        if k % n_hold == 0:
            q, dq = data.qpos[:tv.N_ARM].copy(), data.qvel[:tv.N_ARM].copy()
            tau, _, _ = ctrl.compute_Torque(q, dq, p_des, R0, model, data, v_des=np.r_[v_des, np.zeros(3)])
            n_samples += 1
            n_sat += np.any(np.abs(tau) >= tau_lim)
            tau = np.clip(tau, -tau_lim, tau_lim)

        f = cfg['force'].copy() if (cfg['force'] is not None and cfg['on'] <= t < cfg['off']) else np.zeros(3)
        f_wall = 0.0
        if cfg['wall']:
            pen = tv.WALL_N @ p - s_wall
            if pen > 0:
                f_wall = tv.K_WALL*pen
                f = f - f_wall*tv.WALL_N
        data.qfrc_applied[:tv.N_ARM] = tau + (tv.ext_torque(model, data, hand, f) if np.any(f) else 0.0)
        mujoco.mj_step2(model, data)

        if not np.all(np.isfinite(data.qpos)):
            print(f"  t={t:5.2f}s  simulation diverged, stopping")
            return True

        if k % TRAIL_EVERY == 0:
            trail_des.append(p_des.copy())
            trail_act.append(p)
            del trail_des[:-TRAIL_LEN], trail_act[:-TRAIL_LEN]

        if k % 500 == 0:
            e_r = tv.log_SO3(R0 @ R.T)
            print(f"  t={t:5.2f}s  |e_p|={np.linalg.norm(p_des - p)*1e3:7.2f} mm  "
                  + (f"push={np.linalg.norm(f):5.1f} N  " if cfg['force'] is not None else "") +
                  f"|e_r|={np.linalg.norm(e_r)*1e3:6.1f} mrad  max|tau|={np.abs(tau).max():5.1f} N.m"
                  + (f"  wall force={f_wall:5.2f} N" if cfg['wall'] else "")
                  + f"  sat={n_sat/max(n_samples, 1)*100:4.1f}%")

        if k % SYNC_EVERY == 0:
            draw(viewer.user_scn, p_des, trail_des, trail_act, p, f, wall_centre)
            viewer.sync()
            lag = (t/speed) - (time.perf_counter() - wall_clock0)
            if lag > 0:
                time.sleep(lag)

    print(f"  done: torque saturated in {n_sat/max(n_samples, 1)*100:.1f}% of controller samples")
    return True


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", choices=list(SCENARIOS) + ["all"], default="B")
    ap.add_argument("--speed", type=float, default=1.0, help="real-time factor (0.5 = half speed)")
    ap.add_argument("--loop", action="store_true", help="repeat until the viewer is closed")
    ap.add_argument("--force", type=float, default=None,
                    help="push magnitude [N] for scenarios S and F (default %g)" % np.linalg.norm(tv.F_SIDE))
    ap.add_argument("--decoupled", action="store_true",
                    help="use the decoupled controller of test12 (orientation held, Kr = 1000)")
    args = ap.parse_args()
    if args.decoupled:
        tv.DECOUPLED, tv.KR = True, 1000.0
        print("decoupled controller (block-diagonal Lambda), Kr = 1000")
    if args.force is not None:
        for key in ("S", "F"):
            d = SCENARIOS[key]["force"]
            SCENARIOS[key]["force"] = args.force*d/np.linalg.norm(d)

    names = list(SCENARIOS) if args.scenario == "all" else [args.scenario]
    model, data = tv.make_sim()
    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.distance = 1.6
        viewer.cam.azimuth = 135
        viewer.cam.elevation = -20
        viewer.cam.lookat[:] = tv.fk(tv.Q_HOME)[:3, 3]
        try:
            running = True
            while running:
                for name in names:
                    running = run_episode(viewer, model, data, name, SCENARIOS[name], args.speed)
                    if not running:
                        break
                    time.sleep(1.0)
                if not args.loop:
                    break
            while running and viewer.is_running():   # keep the final pose on screen until closed
                viewer.sync()
                time.sleep(0.05)
        except KeyboardInterrupt:                  # let the viewer close normally instead of crashing
            print("\ninterrupted, closing viewer")
