"""Regenerate every media file in docs/media/workspace_admittance/.

Usage (from anywhere):
    MUJOCO_GL=egl python docs/media/workspace_admittance/make_media.py <repo_root>

How it works
------------
The scenarios are the ones of the live viewer, scripts/test_control_planning/test15_interaction_viewer.py,
which builds them from the verified test13 (WorkspaceController) and test14 (AdmittanceController)
setups: test15.build() is called unmodified and returns the same controller callback the tests use.
The closed loop below is the one of envs/interaction_scene.run and test15.run_episode (controller
sampled every Ts = 10 ms with its torque held, 1 ms physics, torques clipped to the Panda limits,
external force evaluated every physics step), with every step logged instead of drawn.
Forces are larger than the test defaults so the motion is visible on screen:
  * SA / SA-nc: 10 N push (test14 uses 2 N); Kd = 100 N/m, so the predicted sag is 100 mm;
  * NS: 30 N on the elbow (the viewer default is 10 N);
  * W1: 5 cm step (test13 uses 1 cm).
Frames are rendered afterwards from the logged qpos (50 Hz) on a separate model with an enlarged
offscreen buffer, so rendering never touches the simulation. Caption, video-encoding and strip-chart
helpers are reused from ../impedance_pick_place/make_media.py and ../impedance_verification/make_media.py.
"""
import argparse
import importlib.util
import os
import sys
import time

import numpy as np

OUT = os.path.dirname(os.path.abspath(__file__))
FPS = 50
VID_W, VID_H = 1280, 720
SIM_DT, TS = 0.001, 0.01
# off = where the hand overlays are drawn relative to the flange (so the hand does not hide them)
VIEW = dict(lookat=(0.25, 0.0, 0.45), azimuth=135.0, elevation=-20.0, distance=1.0, off=(0, 0, -0.12))
TOP = dict(lookat=(0.26, 0.0, 0.40), azimuth=180.0, elevation=-50.0, distance=0.75, off=(0, 0, -0.22))
SIDE = dict(lookat=(0.20, 0.0, 0.47), azimuth=90.0, elevation=-12.0, distance=1.05, off=(0, 0, -0.12))
WALLV = dict(lookat=(0.26, 0.0, 0.40), azimuth=235.0, elevation=-42.0, distance=0.8, off=(0, 0, -0.22))
FRONT = dict(lookat=(0.05, 0.0, 0.52), azimuth=180.0, elevation=-25.0, distance=1.25, off=(0, 0, -0.12))
F_SA, F_NS, W1_STEP = 10.0, 30.0, 0.05
GREEN, ORANGE_RGBA, BLUE_RGBA = (0.10, 0.80, 0.25, 0.9), (1.0, 0.55, 0.0, 0.95), (0.15, 0.45, 1.0, 0.9)
RED, PURPLE_RGBA, WALL = (0.95, 0.15, 0.1, 1.0), (0.6, 0.2, 0.85, 0.9), (0.6, 0.6, 0.6, 0.35)
FORCE_SCALE, FORCE_MAX = 0.02, 0.25          # arrow length per newton [m/N], cap [m]


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(OUT, "..", rel, "make_media.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pp = _load("pick_place_media", "impedance_pick_place")      # Video, make_gif, label, tag, inset
iv = _load("impedance_media", "impedance_verification")     # Strip, add_geom, add_arrow
BLUE, ORANGE, GREY = pp.BLUE, pp.ORANGE, pp.GREY
PURPLE = "#7b4fd6"

WS = "workspace Kp = 100, ζ = 1, Kn = 10 · Ts = 10 ms"
ADM = "Md = 1, Dd = 20, Kd = 100 · inner Kp = 400 · Ts = 10 ms"
SCEN = {   # key -> (title, subtitle, view, trail seconds)
    'W1': ("Workspace control: 5 cm step along x", f"critically damped, no overshoot · {WS}", VIEW, 3.0),
    'W2': ("Workspace control: circle tracking", f"r = 5 cm, period 5 s, two laps · {WS}", TOP, 5.0),
    'NS': ("Workspace control: elbow pushed, hand held", f"{F_NS:g} N on the elbow (+y), 1–5 s · only the posture term resists it · {WS}", FRONT, 9.0),
    'SA': ("Admittance: 10 N push down, force cancelled", f"push 2–6 s · predicted sag F/Kd = 100 mm · {ADM}",
           SIDE, 10.0),
    'SA-nc': ("Admittance: same push, no force cancellation", f"the inner loop leaks the force · {ADM}", SIDE, 10.0),
    'SB': ("Admittance: circle into a 1000 N/m wall", f"desired path 20 mm inside the wall · {ADM}", WALLV, 5.0),
}


# ----------------------------------------------------------------------------- simulation
def simulate(t15, key):
    """Closed loop of test15.run_episode, logging every physics step."""
    import mujoco
    args = argparse.Namespace(step=W1_STEP, force=F_SA, elbow_force=[F_NS], mode="force", body="link4", speed=1.0)
    sc = t15.build(key, args)
    model, data = t15.make_sim(t15.Q_HOME, SIM_DT)
    hand = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'hand')
    pushed = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, sc.get('push_body', 'hand'))
    on_hand = pushed == hand
    tau_lim = model.actuator_forcerange[:t15.N_ARM, 1]
    n_hold = int(round(TS/SIM_DT))
    R0 = t15.fk(t15.Q_HOME)[:3, :3]
    L = {k: [] for k in ('t', 'qpos', 'p', 'p_des', 'p_c', 'f', 'f_push', 'body', 'tilt', 'tau')}
    tau, info, n_sat, n_samp = np.zeros(t15.N_ARM), None, 0, 0
    for k in range(int(round(sc['T']/SIM_DT))):
        t = k*SIM_DT
        mujoco.mj_step1(model, data)
        q, dq = data.qpos[:t15.N_ARM].copy(), data.qvel[:t15.N_ARM].copy()
        p = data.xpos[hand].copy()
        f_push = np.asarray(sc['push'](t), dtype=float)
        f = f_push if on_hand else np.zeros(3)
        if sc['wall'] is not None:
            f = f + t15.wall_force(p, sc['wall']['n'], sc['wall']['s'], sc['wall']['k_e'])
        if k % n_hold == 0:
            tau, info = sc['cb'](t, q, dq, f.copy(), model, data)
            n_samp += 1
            n_sat += np.any(np.abs(tau) >= tau_lim)
            tau = np.clip(tau, -tau_lim, tau_lim)
        data.qfrc_applied[:t15.N_ARM] = tau + (t15.ext_torque(model, data, hand, f) if np.any(f) else 0.0)
        if not on_hand and np.any(f_push):
            data.qfrc_applied[:t15.N_ARM] += t15.ext_torque(model, data, pushed, f_push)
        L['t'].append(t)
        L['qpos'].append(data.qpos.copy())
        L['p'].append(p)
        L['p_des'].append(np.array(info['p_des']))
        L['p_c'].append(np.array(info['p_c']) if 'p_c' in info else np.full(3, np.nan))
        L['f'].append(f if on_hand else f_push)
        L['f_push'].append(f_push)
        L['body'].append(data.xpos[pushed].copy())
        L['tilt'].append(np.linalg.norm(t15.log_SO3(R0 @ data.xmat[hand].reshape(3, 3).T)))
        L['tau'].append(tau.copy())
        mujoco.mj_step2(model, data)
    log = {k: np.array(v) for k, v in L.items()}
    log.update(key=key, sc=sc, on_hand=on_hand, sat=n_sat/max(n_samp, 1), tau_lim=tau_lim,
               idx=np.arange(0, len(log['t']), int(round(1/(FPS*SIM_DT)))))
    # the reference re-evaluated at every step (the logged p_des is held from the last sample)
    T0 = t15.fk(t15.Q_HOME)
    p0, R0 = T0[:3, 3], T0[:3, :3]
    if key in ('W2', 'SB'):
        from planning.circle_trajectory import CircleTrajectory
        circ = CircleTrajectory(p0 - np.array([0.05, 0, 0]), 0.05, 5.0, "counterclockwise", 10.0, R0)
        log['ref'] = np.array([circ.evaluate(t)[0] for t in log['t']])
    else:
        log['ref'] = log['p_des']                     # constant targets: held = exact
    log['dev'] = np.linalg.norm(log['ref'] - log['p'], axis=1)
    if sc['wall'] is not None:
        log['pen'] = np.maximum(log['p'] @ sc['wall']['n'] - sc['wall']['s'], 0.0)
    log['body_move'] = np.linalg.norm(log['body'] - log['body'][0], axis=1)
    return log


# ----------------------------------------------------------------------------- rendering
class Renderer:
    def __init__(self, t15):
        import mujoco
        self.mj = mujoco
        self.m, _ = t15.make_sim(t15.Q_HOME, SIM_DT)
        self.m.vis.global_.offwidth, self.m.vis.global_.offheight = 1920, 1080     # rendering only
        self.d = mujoco.MjData(self.m)
        self._r = {}

    def camera(self, view):
        cam = self.mj.MjvCamera()
        cam.lookat[:] = view['lookat']
        cam.azimuth, cam.elevation, cam.distance = view['azimuth'], view['elevation'], view['distance']
        return cam

    def overlay(self, scn, log, k, trail_s, off):
        G = self.mj.mjtGeom
        add_geom, add_arrow = iv.add_geom, iv.add_arrow
        o = np.asarray(off, float)
        add_geom(scn, G.mjGEOM_SPHERE, [0.011, 0, 0], log['ref'][k] + o, GREEN)
        has_pc = not np.isnan(log['p_c'][k, 0])
        if has_pc:
            add_geom(scn, G.mjGEOM_SPHERE, [0.009, 0, 0], log['p_c'][k] + o, ORANGE_RGBA)
        add_geom(scn, G.mjGEOM_SPHERE, [0.008, 0, 0], log['p'][k] + o, BLUE_RGBA)
        add_arrow(scn, log['p'][k], log['p'][k] + o, (1, 1, 1, 0.5), width=0.0015, gtype=G.mjGEOM_CAPSULE)
        step = int(round(1/(FPS*SIM_DT)))*2
        lo = max(0, k - int(trail_s/SIM_DT))
        for j in range(lo, k + 1, step):
            add_geom(scn, G.mjGEOM_SPHERE, [0.0035, 0, 0], log['ref'][j] + o, GREEN)
            if has_pc:
                add_geom(scn, G.mjGEOM_SPHERE, [0.0030, 0, 0], log['p_c'][j] + o, ORANGE_RGBA)
            add_geom(scn, G.mjGEOM_SPHERE, [0.0030, 0, 0], log['p'][j] + o, BLUE_RGBA)
            if not log['on_hand']:
                add_geom(scn, G.mjGEOM_SPHERE, [0.0060, 0, 0], log['body'][j], PURPLE_RGBA)
        f = log['f'][k]
        fn = np.linalg.norm(f)
        if fn > 1e-6:
            at = log['body'][k] if not log['on_hand'] else log['p'][k] + o
            Lf = max(min(FORCE_SCALE*fn, FORCE_MAX), 0.06)          # keep small wall forces visible
            add_arrow(scn, at - Lf*f/fn, at, RED, width=0.008)
        if log['sc']['wall'] is not None:              # tall slab: covers the flange and the offset overlays
            c = np.array([log['ref'][0, 0] - 0.05, log['sc']['wall']['s'] + 0.002, log['p'][0, 2] + o[2]/2])
            add_geom(scn, G.mjGEOM_BOX, [0.09, 0.002, abs(o[2])/2 + 0.04], c, WALL)

    def render(self, log, k, w, h, view, trail_s):
        mj = self.mj
        if (w, h) not in self._r:
            self._r[(w, h)] = mj.Renderer(self.m, height=h, width=w)
        rr = self._r[(w, h)]
        self.d.qpos[:] = log['qpos'][k]
        mj.mj_forward(self.m, self.d)
        rr.update_scene(self.d, camera=self.camera(view))
        self.overlay(rr.scene, log, k, trail_s, view['off'])
        return rr.render().copy()

    def close(self):
        for rr in self._r.values():
            rr.close()


def corner(log, k):
    key, t = log['key'], log['t'][k]
    s = f"t = {t:5.2f} s · "
    on = np.linalg.norm(log['f_push'][k]) > 0
    t_on = 1.0 if key == 'NS' else 2.0
    when = "push on" if on else ("no force yet" if t < t_on else "released")
    if key in ('W1', 'W2'):
        s += f"|p − p_d| {log['dev'][k]*1e3:6.2f} mm"
    elif key == 'NS':
        s += f"{when} · elbow {log['body_move'][k]*1e3:5.1f} mm · hand {log['dev'][k]*1e3:5.2f} mm"
    elif key in ('SA', 'SA-nc'):
        s += (f"{when} · sag {(log['ref'][k, 2] - log['p'][k, 2])*1e3:5.1f} mm · "
              f"|p − p_c| {np.linalg.norm(log['p'][k] - log['p_c'][k])*1e3:5.2f} mm")
    else:
        fw = np.linalg.norm(log['f'][k])
        s += f"in contact · {fw:.2f} N · {log['pen'][k]*1e3:.2f} mm in" if fw > 0 else "free motion"
    return s + f" · tilt {log['tilt'][k]*1e3:4.1f} mrad"


def strip_for(log):
    t, key = log['t'], log['key']
    if key == 'NS':
        return iv.Strip(t, [(log['body_move']*1e3, PURPLE, "elbow motion"), (log['dev']*1e3, BLUE, "hand error")],
                        "(mm)", t_marks=(1.0, 5.0))
    if key in ('SA', 'SA-nc'):
        pc = (log['ref'][:, 2] - log['p_c'][:, 2])*1e3
        return iv.Strip(t, [(pc, ORANGE, "p_c below p_d"), ((log['ref'][:, 2] - log['p'][:, 2])*1e3, BLUE,
                                                            "hand below p_d")], "sag (mm)", t_marks=(2.0, 6.0))
    if key == 'SB':
        return iv.Strip(t, [(log['pen']*1e3, BLUE, "")], "wall penetration (mm)")
    return iv.Strip(t, [(log['dev']*1e3, BLUE, "")], "|p − p_d| (mm)")


def render_video(rend, log, path):
    title, sub, view, trail_s = SCEN[log['key']]
    strip = strip_for(log)
    vid = pp.Video(path, VID_W, VID_H)
    for k in log['idx']:
        f = rend.render(log, k, VID_W, VID_H, view, trail_s)
        f = pp.inset(f, strip.at(log['t'][k]), 20, VID_H - strip.base.shape[0] - 20)
        f = pp.label(f, title, sub, corner=corner(log, k))
        vid.add(f)
    vid.close()


def k_at(log, t):
    return min(int(np.searchsorted(log['t'], t - 1e-9)), len(log['t']) - 1)


def make_hero(rend, log, path, t):
    from PIL import Image
    title, sub, view, trail_s = SCEN[log['key']]
    k = k_at(log, t)
    img = rend.render(log, k, 1920, 1080, view, trail_s)
    Image.fromarray(pp.label(img, title, sub, corner=corner(log, k))).save(path, optimize=True)


def make_filmstrip(rend, logs, shots, path, subtitle):
    from PIL import Image, ImageDraw, ImageFont
    tw, th, gap, head, cols = 600, 400, 12, 100, 3
    rows = int(np.ceil(len(shots)/cols))
    W, H = cols*tw + (cols + 1)*gap, head + rows*(th + gap) + gap
    canvas = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(canvas)
    d.text((gap, 18), "Workspace and admittance control: scenarios at their key moments",
           font=ImageFont.truetype(pp.FONT_B, 30), fill="black")
    d.text((gap, 60), subtitle, font=ImageFont.truetype(pp.FONT, 18), fill=(80, 80, 80))
    for i, (key, t, note) in enumerate(shots):
        log = logs[key]
        _, _, view, trail_s = SCEN[key]
        k = k_at(log, t)
        img = rend.render(log, k, tw, th, view, trail_s)
        img = pp.tag(img, f"{key} · {note}", (10, 10), size=17)
        x, y = gap + (i % cols)*(tw + gap), head + (i//cols)*(th + gap)
        canvas.paste(Image.fromarray(img), (x, y))
    canvas.save(path, optimize=True)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('root')
    args = ap.parse_args()
    root = os.path.abspath(args.root)
    os.chdir(root)
    os.environ.setdefault('MUJOCO_GL', 'egl')
    sys.path.insert(0, os.path.join(root, 'scripts', 'test_control_planning'))
    import mujoco
    import test15_interaction_viewer as t15        # also puts the repo root on sys.path
    T0 = time.time()

    for f in os.listdir(OUT):                       # regenerate from scratch
        if f.endswith(('.mp4', '.gif', '.png')):
            os.remove(os.path.join(OUT, f))

    logs = {}
    for key in SCEN:
        print(f'simulating {key} ...', flush=True)
        logs[key] = simulate(t15, key)

    rend = Renderer(t15)
    for key in SCEN:
        print(f'rendering {key} ...', flush=True)
        render_video(rend, logs[key], os.path.join(OUT, f'{key}.mp4'))

    print('making GIFs ...', flush=True)
    for src, start, length in (('W2', 0.0, 5.0), ('NS', 0.5, 6.5), ('SA', 1.5, 6.5), ('SB', 0.0, 5.0)):
        pp.make_gif(os.path.join(OUT, f'{src}.mp4'), os.path.join(OUT, f'{src}.gif'), start=start, length=length)

    print('rendering stills ...', flush=True)
    make_hero(rend, logs['SB'], os.path.join(OUT, 'hero_wall.png'), 1.2)
    make_filmstrip(rend, logs, [('W1', 0.25, 'mid-step'), ('W2', 2.5, 'half a lap'),
                                ('NS', 4.5, 'elbow pushed 30 N'), ('SA', 4.5, 'pushed 10 N, sag 100 mm'),
                                ('SA-nc', 4.5, 'same push, no cancellation'), ('SB', 1.2, 'sliding along the wall')],
                   os.path.join(OUT, 'filmstrip_scenarios.png'),
                   "green = desired p_d · orange = admittance reference p_c · blue = hand · purple = elbow · "
                   "red = applied force · grey = wall · hand overlays drawn 12–22 cm below the flange")
    rend.close()

    print('\nSUMMARY')
    print(f"MuJoCo {mujoco.__version__}")
    for key, L in logs.items():
        tr = np.abs(L['tau']).max(axis=0)/L['tau_lim']
        line = (f"  {key}: T {L['t'][-1] + SIM_DT:.1f}s | max |p-p_d| {L['dev'].max()*1e3:.2f} mm | "
                f"end {L['dev'][-1]*1e3:.3f} mm | max tilt {L['tilt'].max()*1e3:.1f} mrad | "
                f"worst tau {tr.max()*100:.0f}% (j{tr.argmax() + 1}) | sat {L['sat']*100:.1f}%")
        if key in ('SA', 'SA-nc'):
            w = (L['t'] >= 4.5) & (L['t'] < 6.0)
            line += (f" | settled sag {np.mean(L['ref'][w, 2] - L['p'][w, 2])*1e3:.2f} mm, "
                     f"tilt {np.mean(L['tilt'][w])*1e3:.2f} mrad")
        if key == 'NS':
            line += f" | max elbow motion {L['body_move'].max()*1e3:.1f} mm"
        if key == 'SB':
            line += f" | max penetration {L['pen'].max()*1e3:.3f} mm, max wall force {np.abs(L['f'][:, 1]).max():.3f} N"
        if key == 'W2':
            w = L['t'] >= 5.0
            line += f" | RMSE 5-10 s {np.sqrt(np.mean(L['dev'][w]**2))*1e3:.4f} mm"
        print(line)
    for f in sorted(os.listdir(OUT)):
        if f.endswith(('.mp4', '.gif', '.png')):
            print(f"  {f}: {os.path.getsize(os.path.join(OUT, f))/1e6:.2f} MB")
    print(f'total wall time {time.time() - T0:.0f} s')


if __name__ == '__main__':
    main()
