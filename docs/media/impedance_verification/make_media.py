"""Regenerate every media file in docs/media/impedance_verification/.

Usage (from anywhere):
    MUJOCO_GL=egl python docs/media/impedance_verification/make_media.py <repo_root>

How it works
------------
The scenarios are the ones verified by scripts/test_control_planning/test11_impedance_verification.py
(full-Lambda controller, Kr = 200) and test12_decoupled_verification.py (decoupled controller,
Kr = 1000). Their suite functions (scenario_a, scenario_b, high_damping, scenario_push, ...)
are called unmodified. Only the following is changed, in memory:
  * the applied force magnitudes F_EXT, F_SIDE, F_FRONT are set to F_MAG = 50 N;
  * mujoco.mj_step1 is wrapped to record qpos every physics step (it still runs unchanged);
  * DECOUPLED / KR are switched for the decoupled runs, exactly as test12 does.
Frames and stills are rendered afterwards from the recorded qpos (50 Hz) on a separate model
whose offscreen framebuffer is enlarged, so rendering never touches the simulation. Numbers in
captions, plots and the README come from the suite's own run logs and prediction rows.
Helpers for captions, encoding and plot style are reused from ../impedance_pick_place/make_media.py.
"""
import argparse
import contextlib
import importlib.util
import io
import os
import sys
import time

import numpy as np

OUT = os.path.dirname(os.path.abspath(__file__))
F_MAG = 50.0                      # applied force for every push scenario [N]
FPS = 50
VID_W, VID_H = 1280, 720
VIEW = dict(lookat=(0.20, 0.03, 0.33), azimuth=122.0, elevation=-17.0, distance=1.45)
CLOSE = dict(azimuth=150.0, elevation=-45.0, distance=0.62)   # lookat set to the flange at runtime
ORIENT_VIEW = dict(lookat=(0.31, 0.04, 0.55), azimuth=150.0, elevation=-40.0, distance=0.85)  # comparison videos
AXIS_LEN = 0.2                    # length of the drawn hand axes [m]
TRAIL_S = 3.0                     # seconds of trail drawn behind the flange
GREEN, BLUE_RGBA, YELLOW = (0.10, 0.80, 0.25, 0.9), (0.15, 0.45, 1.0, 0.9), (1.0, 0.78, 0.0, 1.0)

_pp_spec = importlib.util.spec_from_file_location(
    "pick_place_media", os.path.join(OUT, "..", "impedance_pick_place", "make_media.py"))
pp = importlib.util.module_from_spec(_pp_spec)
_pp_spec.loader.exec_module(pp)
BLUE, ORANGE, AQUA, GREY = pp.BLUE, pp.ORANGE, pp.AQUA, pp.GREY
PURPLE = "#7b4fd6"

SCEN = {   # key -> (title, one-line description)
    'A': ("Scenario A: 50 N downward push, light damping", "push held from 1 s · ζ = 0.25"),
    'B': ("Scenario B: virtual wall, then free-space circle", "wall k_e = 1000 N/m · target 2 cm past the wall"),
    'S': ("Scenario S: 50 N sideways push (+y), then release", "push from 1 s to 5 s"),
    'F': ("Scenario F: 50 N forward pull (+x), then release", "pull from 1 s to 5 s"),
    'D300-10ms': ("D = 300 at Ts = 10 ms: predicted unstable", "50 N downward push from 1 s · Ts·D ≈ 3 > 2"),
    'D300-1ms': ("D = 300 at Ts = 1 ms: predicted stable", "50 N downward push from 1 s · Ts·D ≈ 0.3 < 2"),
}


# ----------------------------------------------------------------------------- running the suite
@contextlib.contextmanager
def record_qpos():
    """Wrap mujoco.mj_step1 so every physics step's qpos is kept (the step itself is unchanged)."""
    import mujoco
    orig = mujoco.mj_step1
    buf = []

    def mj_step1(m, d):
        orig(m, d)
        buf.append(d.qpos.copy())
    mujoco.mj_step1 = mj_step1
    try:
        yield buf
    finally:
        mujoco.mj_step1 = orig


def pack(tv, r, qbuf, key, Dp, Ts, force=None, on=1.0, off=np.inf, wall=False):
    n = len(r['t'])
    assert len(qbuf) >= n
    t = r['t']
    if wall:
        F = -r['f_wall'][:, None]*tv.WALL_N
    elif force is not None:
        F = np.where(((t >= on) & (t < off))[:, None], force, 0.0)
    else:
        F = np.zeros((n, 3))
    step = int(round(1/(FPS*tv.SIM_DT)))
    return dict(key=key, r=r, q=np.array(qbuf[:n]), F=F, idx=np.arange(0, n, step), Dp=Dp, Ts=Ts,
                force=force, on=on, off=off, wall=wall, decoupled=tv.DECOUPLED, Kr=tv.KR,
                dev=np.linalg.norm(r['p'] - r['p_des'], axis=1), tilt=np.linalg.norm(r['e_r'], axis=1))


def run_suite(tv, decoupled):
    tv.DECOUPLED, tv.KR = decoupled, (1000.0 if decoupled else 200.0)
    tv.F_EXT = np.array([0.0, 0.0, -F_MAG])
    tv.F_SIDE = np.array([0.0, F_MAG, 0.0])
    tv.F_FRONT = np.array([F_MAG, 0.0, 0.0])
    tv.results.clear()
    logs, extra = {}, {}
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        print(f"{'decoupled (block-diagonal Lambda)' if decoupled else 'full Lambda'}, Kr = {tv.KR:g}, "
              f"applied force {F_MAG:g} N")
        tv.unit_checks()
        with record_qpos() as q:
            ra, pred_ss, t_lin, X_lin = tv.scenario_a()
        logs['A'] = pack(tv, ra, q, 'A', tv.D_LIGHT, 0.01, force=tv.F_EXT)
        extra.update(pred_ss=pred_ss, t_lin=t_lin, X_lin=X_lin)
        with record_qpos() as q:
            rs = tv.scenario_push("S", tv.F_SIDE, "sideways (+y)")
        logs['S'] = pack(tv, rs, q, 'S', tv.D_SPEC, 0.01, force=tv.F_SIDE, off=tv.SIDE_OFF)
        with record_qpos() as q:
            rf = tv.scenario_push("F", tv.F_FRONT, "forward pull (+x, away from the base)")
        logs['F'] = pack(tv, rf, q, 'F', tv.D_SPEC, 0.01, force=tv.F_FRONT, off=tv.SIDE_OFF)
        if not decoupled:
            with record_qpos() as q:
                rb, delta_pred, rmse_pred = tv.scenario_b()        # wall run first, then the no-wall baseline
            logs['B'] = pack(tv, rb, q, 'B', tv.D_SPEC, 0.01, wall=True)
            extra.update(delta_pred=delta_pred, rmse_pred=rmse_pred)
            with record_qpos() as q:
                r10, r1 = tv.high_damping(pred_ss)                 # 10 ms run first, then the 1 ms run
            logs['D300-10ms'] = pack(tv, r10, q, 'D300-10ms', tv.D_HIGH, 0.01, force=tv.F_EXT)
            logs['D300-1ms'] = pack(tv, r1, q[len(r10['t']):], 'D300-1ms', tv.D_HIGH, 0.001, force=tv.F_EXT)
            tv.torque_limits(ra, rb)
        n_fail = tv.print_table()
    extra['rows'] = list(tv.results)
    extra['n_fail'] = n_fail
    return logs, extra, out.getvalue()


# ----------------------------------------------------------------------------- rendering
def add_geom(scn, gtype, size, pos, rgba, mat=None):
    import mujoco
    if scn.ngeom >= scn.maxgeom:
        return
    mujoco.mjv_initGeom(scn.geoms[scn.ngeom], gtype, np.asarray(size, float), np.asarray(pos, float),
                        (np.eye(3) if mat is None else np.asarray(mat, float)).flatten(),
                        np.asarray(rgba, np.float32))
    scn.ngeom += 1


def add_arrow(scn, start, end, rgba, width=0.006, gtype=None):
    import mujoco
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    gtype = mujoco.mjtGeom.mjGEOM_ARROW if gtype is None else gtype
    mujoco.mjv_initGeom(g, gtype, np.zeros(3), np.zeros(3), np.eye(3).flatten(), np.asarray(rgba, np.float32))
    mujoco.mjv_connector(g, gtype, width, np.asarray(start, float), np.asarray(end, float))
    scn.ngeom += 1


class Renderer:
    """Renders recorded qpos (kinematics only) with the test overlays drawn into the scene."""

    def __init__(self, tv):
        import mujoco
        self.mj, self.tv = mujoco, tv
        self.m, _ = tv.make_sim()
        self.m.vis.global_.offwidth, self.m.vis.global_.offheight = 1920, 1080   # rendering only
        self.d = mujoco.MjData(self.m)
        self.hand = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, 'hand')
        T0 = tv.fk(tv.Q_HOME)
        self.p0, self.R0 = T0[:3, 3], T0[:3, :3]
        self._r = {}

    def camera(self, view):
        cam = self.mj.MjvCamera()
        cam.lookat[:] = view.get('lookat', self.p0)
        cam.azimuth, cam.elevation, cam.distance = view['azimuth'], view['elevation'], view['distance']
        return cam

    def overlay(self, scn, log, k):
        mj, r = self.mj, log['r']
        G = mj.mjtGeom
        p_des, p = r['p_des'][k], self.d.xpos[self.hand].copy()
        add_geom(scn, G.mjGEOM_SPHERE, [0.013, 0, 0], p_des, GREEN)
        n_tr = int(TRAIL_S*FPS)
        trail = log['idx'][log['idx'] <= k][-n_tr:]
        for j in trail:
            add_geom(scn, G.mjGEOM_SPHERE, [0.005, 0, 0], r['p_des'][j], GREEN)
            add_geom(scn, G.mjGEOM_SPHERE, [0.005, 0, 0], r['p'][j], BLUE_RGBA)
        f = log['F'][k]
        if np.linalg.norm(f) > 1e-6:
            L = min(0.006*np.linalg.norm(f), 0.3)
            add_arrow(scn, p - L*f/np.linalg.norm(f), p, YELLOW, width=0.008)
        if log['wall']:
            centre = self.p0 + (self.tv.WALL_GAP + 0.002)*self.tv.WALL_N
            add_geom(scn, G.mjGEOM_BOX, [0.25, 0.002, 0.25], centre, (0.6, 0.6, 0.6, 0.35))
        # orientation, both drawn at the flange so the tilt shows as the angle between them:
        # commanded frame (thin, white) and actual hand frame (bold, RGB = x, y, z)
        R = self.d.xmat[self.hand].reshape(3, 3)
        cols = [(0.9, 0.15, 0.15), (0.15, 0.75, 0.2), (0.2, 0.35, 0.95)]
        for a in range(3):
            add_arrow(scn, p, p + AXIS_LEN*self.R0[:, a], (1.0, 1.0, 1.0, 0.9), width=0.003, gtype=G.mjGEOM_CAPSULE)
            add_arrow(scn, p, p + AXIS_LEN*R[:, a], (*cols[a], 1.0), width=0.006, gtype=G.mjGEOM_CAPSULE)

    def render(self, log, k, w, h, view=VIEW, overlay=True):
        mj = self.mj
        if (w, h) not in self._r:
            self._r[(w, h)] = mj.Renderer(self.m, height=h, width=w)
        rr = self._r[(w, h)]
        self.d.qpos[:] = log['q'][k]
        mj.mj_forward(self.m, self.d)
        if view is CLOSE:
            view = dict(CLOSE, lookat=self.d.xpos[self.hand].copy() + np.array([0, 0, -0.03]))
        rr.update_scene(self.d, camera=self.camera(view))
        if overlay:
            self.overlay(rr.scene, log, k)
        return rr.render().copy()

    def close(self):
        for rr in self._r.values():
            rr.close()


class Strip:
    """Small time-series chart pasted into video frames, with a moving time cursor."""

    def __init__(self, t, series, ylabel, w=460, h=215, t_marks=()):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig = plt.figure(figsize=(w/100, h/100), dpi=100)
        ax = fig.add_axes([0.14, 0.22, 0.83, 0.62 if len(series) > 1 else 0.68])
        ymax = 0
        for y, c, lab in series:
            ax.plot(t, y, color=c, lw=1.6, label=lab)
            ymax = max(ymax, np.nanmax(y))
        for tm in t_marks:
            ax.axvline(tm, color=GREY, lw=0.8, ls='--')
        ax.set_xlim(t[0], t[-1])
        ax.set_ylim(0, ymax*1.15 if ymax > 0 else 1)
        ax.set_xlabel("time (s)", fontsize=8)
        ax.set_ylabel(ylabel, fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(color='#e6e6e6', lw=0.6)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        if len(series) > 1 or series[0][2]:
            ax.legend(fontsize=7.5, frameon=False, loc='lower left', bbox_to_anchor=(0, 1.0), ncol=len(series),
                      borderaxespad=0.2)
        fig.canvas.draw()
        self.base = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
        bb = ax.get_window_extent()
        self.y0, self.y1 = int(h - bb.y1), int(h - bb.y0)
        self.tx = lambda tt: int(round(ax.transData.transform((tt, 0))[0]))
        plt.close(fig)

    def at(self, t):
        img = self.base.copy()
        x = self.tx(t)
        img[self.y0:self.y1, max(x - 1, 0):x + 1] = (40, 40, 40)
        return img


def status(log, k):
    t, f = log['r']['t'][k], log['F'][k]
    if log['wall']:
        fw = log['r']['f_wall'][k]
        return f"in contact, wall force {fw:.1f} N" if fw > 0 else "free motion"
    if np.linalg.norm(f) > 0:
        return f"{'pull' if log['key'] == 'F' else 'push'} {np.linalg.norm(f):g} N on"
    return "released" if t >= log['on'] else "no force yet"


def ctrl_line(log):
    lam = "decoupled Λ" if log['decoupled'] else "full Λ"
    return (f"Panda · CS impedance ({lam}) · Kp = 100, Kr = {log['Kr']:g}, Dp = {log['Dp']:g} · "
            f"Ts = {log['Ts']*1e3:g} ms")


def render_video(rend, log, path, title, subtitle):
    r = log['r']
    strip = Strip(r['t'], [(log['dev']*1e3, BLUE, "")], "|p − p_d| (mm)",
                  t_marks=[x for x in (log['on'], log['off']) if np.isfinite(x) and not log['wall']])
    vid = pp.Video(path, VID_W, VID_H)
    for k in log['idx']:
        f = rend.render(log, k, VID_W, VID_H)
        f = pp.inset(f, strip.at(r['t'][k]), 20, VID_H - strip.base.shape[0] - 20)
        f = pp.label(f, title, subtitle,
                     corner=f"t = {r['t'][k]:5.2f} s · {status(log, k)} · |p−p_d| {log['dev'][k]*1e3:5.1f} mm · "
                            f"tilt {log['tilt'][k]*1e3:5.1f} mrad")
        vid.add(f)
    vid.close()


def render_compare(rend, left, right, names, path, title, subtitle, quantity, T=None, view=VIEW):
    """Two runs side by side; quantity = 'tilt' or 'dev' for the strip chart and the live tags."""
    from PIL import Image
    T = T or min(left['r']['t'][-1], right['r']['t'][-1])
    half = VID_W//2
    unit, scale = ("mrad", 1e3) if quantity == 'tilt' else ("mm", 1e3)
    lab = "tilt |e_r|" if quantity == 'tilt' else "|p − p_d|"
    tl = left['r']['t']
    nL = int(np.searchsorted(tl, T))
    strip = Strip(tl[:nL], [(left[quantity][:nL]*scale, ORANGE, names[0]),
                            (np.interp(tl[:nL], right['r']['t'], right[quantity])*scale, BLUE, names[1])],
                  f"{lab} ({unit})", w=430, h=200)
    vid = pp.Video(path, VID_W, VID_H)
    for t in np.arange(0, T, 1/FPS):
        frame = np.zeros((VID_H, VID_W, 3), np.uint8)
        for side, (log, name) in enumerate(((left, names[0]), (right, names[1]))):
            k = min(int(np.searchsorted(log['r']['t'], t)), len(log['r']['t']) - 1)
            img = rend.render(log, k, half, VID_H, view=view)
            img = pp.tag(img, f"{name} · {lab} {log[quantity][k]*scale:5.1f} {unit}", (12, 112), size=17)
            frame[:, side*half:(side + 1)*half] = img
        frame[:, half - 1:half + 1] = 255
        frame = pp.inset(frame, strip.at(t), VID_W - strip.base.shape[1] - 18, VID_H - strip.base.shape[0] - 18)
        frame = pp.label(frame, title, subtitle, corner=None)
        frame = pp.tag(frame, f"t = {t:5.2f} s", (18, VID_H - 52), size=18)
        vid.add(frame)
    vid.close()


def k_at(log, t):
    return min(int(np.searchsorted(log['r']['t'], t)), len(log['r']['t']) - 1)


def make_hero(rend, log, path, title, subtitle, t):
    from PIL import Image
    k = k_at(log, t)
    img = rend.render(log, k, 1920, 1080, view=dict(VIEW, distance=VIEW['distance']*0.9))
    img = pp.label(img, title, subtitle,
                   corner=f"t = {log['r']['t'][k]:.2f} s · {status(log, k)} · |p−p_d| {log['dev'][k]*1e3:.1f} mm")
    Image.fromarray(img).save(path, optimize=True)


def make_filmstrip(rend, logs, shots, path, subtitle):
    from PIL import Image
    tw, th, gap, head = 600, 450, 12, 100
    tiles = []
    for key, t, lab in shots:
        log = logs[key]
        k = k_at(log, t)
        img = rend.render(log, k, tw, th, view=dict(VIEW, distance=VIEW['distance']*1.02))
        img = pp.tag(img, key, (10, 10), size=20)
        img = pp.tag(img, f"t = {log['r']['t'][k]:.2f} s · {lab}", (10, th - 44), size=15)
        tiles.append(img)
    cols = 3
    rows = int(np.ceil(len(tiles)/cols))
    canvas = np.full((head + rows*(th + gap) + gap, cols*tw + (cols + 1)*gap, 3), 245, np.uint8)
    for i, img in enumerate(tiles):
        x = gap + (i % cols)*(tw + gap)
        y = head + gap + (i//cols)*(th + gap)
        canvas[y:y + th, x:x + tw] = img
    canvas = pp.label(canvas, "Impedance-controller scenarios at their key moments", subtitle, scale=1.0)
    Image.fromarray(canvas).save(path, optimize=True)


def make_orientation_still(rend, full, dec, path, t, subtitle):
    from PIL import Image
    W, H, gap, head = 900, 700, 16, 104
    imgs = []
    for log, name in ((full, f"full Λ, Kr = {full['Kr']:g}"), (dec, f"decoupled Λ, Kr = {dec['Kr']:g}")):
        k = k_at(log, t)
        img = rend.render(log, k, W, H, view=CLOSE)
        img = pp.tag(img, f"{name} · tilt {log['tilt'][k]*1e3:.1f} mrad · |p−p_d| {log['dev'][k]*1e3:.1f} mm",
                     (12, H - 46), size=17)
        imgs.append(img)
    canvas = np.full((H + head + gap, 2*W + 3*gap, 3), 245, np.uint8)
    canvas[head:head + H, gap:gap + W] = imgs[0]
    canvas[head:head + H, 2*gap + W:2*gap + 2*W] = imgs[1]
    canvas = pp.label(canvas, f"Same {F_MAG:g} N sideways push, t = {t:g} s: white axes = commanded orientation, "
                      "coloured axes = actual hand", subtitle, scale=1.0)
    Image.fromarray(canvas).save(path, optimize=True)


# ----------------------------------------------------------------------------- plots
def _bands(ax, log):
    if log['force'] is not None:
        ax.axvspan(log['on'], min(log['off'], log['r']['t'][-1]), color='#fbe9e3', zorder=0, lw=0)


def _two(title, footer, path, fig, axes):
    import matplotlib.pyplot as plt
    axes[0].set_title(title, loc='left', fontweight='bold', fontsize=13, pad=12)
    fig.text(0.01, 0.01, footer, color=GREY, fontsize=8.5, ha='left', va='bottom')
    fig.tight_layout(rect=(0, 0.04 + 0.03*footer.count("\n"), 1, 1))
    fig.savefig(path)
    plt.close(fig)


def make_plots(tv, full, dec, ex, footer):
    import matplotlib.pyplot as plt
    pp.plot_style()
    A = full['A']
    rA = A['r']

    # A: z deflection vs linear model and both predictions
    fig, ax = plt.subplots(figsize=(10, 4.6))
    _bands(ax, A)
    z = (rA['p'] - rA['p_des'])[:, 2]*1e3
    ax.plot(rA['t'], z, color=BLUE, label='MuJoCo')
    ax.plot(ex['t_lin'], ex['X_lin'][:, 2]*1e3, color=ORANGE, ls=(0, (4, 3)), label='linear model at q_home')
    ax.axhline(ex['pred_ss'][2]*1e3, color=GREY, lw=1, ls=':', label=f"steady state predicted at q_home "
               f"({ex['pred_ss'][2]*1e3:.1f} mm)")
    ss = z[tv.window(rA, 5.0, 6.0)].mean()
    ax.annotate(f"settles at {ss:.1f} mm", (rA['t'][-1], ss), xytext=(-110, 14), textcoords='offset points',
                color=BLUE, fontsize=9)
    i = np.argmin(z)
    ax.annotate(f"peak {z[i]:.1f} mm at {rA['t'][i]:.2f} s", (rA['t'][i], z[i]), xytext=(12, -4),
                textcoords='offset points', color=BLUE, fontsize=9)
    ax.set(xlabel='time (s)', ylabel='z deflection p_z − p_d,z (mm)', xlim=(0, rA['t'][-1]))
    ax.legend(loc='upper right')
    pp._finish(fig, ax, f"A: {F_MAG:g} N downward push, Dp = 5 — sags {abs(ss):.0f} mm with a "
               f"{(abs(z[i]) - abs(ss))/abs(ss)*100:.0f}% overshoot", footer + " · red band = push on",
               os.path.join(OUT, 'plot_A_push_down.png'))

    # B: wall contact + tracking
    B = full['B']
    rB = B['r']
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    pen = (rB['p'] @ tv.WALL_N - rB['s_wall'])*1e3
    axes[0].plot(rB['t'], pen, color=BLUE, label='penetration into the wall (mm)')
    axes[0].plot(rB['t'], rB['f_wall'], color=ORANGE, ls=(0, (4, 3)), label='wall force (N)')
    axes[0].axhline(ex['delta_pred']*1e3, color=GREY, lw=1, ls=':', label=f"predicted {ex['delta_pred']*1e3:.2f} mm")
    axes[0].set_ylabel('mm  /  N (1 mm = 1 N)')
    axes[0].legend(loc='lower right')
    e = np.linalg.norm(rB['p_des'] - rB['p'], axis=1)*1e3
    axes[1].plot(rB['t'], e, color=BLUE, label='|p_d − p|')
    axes[1].axhline(ex['rmse_pred']*1e3, color=GREY, lw=1, ls=':', label=f"predicted circle RMSE "
                    f"{ex['rmse_pred']*1e3:.2f} mm")
    axes[1].axvspan(9, 13, color='#e7f3ec', zorder=0, lw=0, label='RMSE window')
    axes[1].set(xlabel='time (s)', ylabel='tracking error (mm)', xlim=(0, rB['t'][-1]))
    axes[1].legend(loc='upper left')
    hold = tv.window(rB, 4, 5)
    rmse = np.sqrt(np.mean(e[tv.window(rB, 9, 13)]**2))
    _two(f"B: pushes {pen[hold].mean():.2f} mm into the wall at {rB['f_wall'][hold].mean():.2f} N, then tracks "
         f"the circle at {rmse:.2f} mm RMSE", footer, os.path.join(OUT, 'plot_B_wall_contact.png'), fig, axes)

    # S and F: displacement components + tilt for both controllers
    for key, name, fname in (('S', 'sideways push (+y)', 'plot_S_sideways_push.png'),
                             ('F', 'forward pull (+x)', 'plot_F_forward_pull.png')):
        L, Ld = full[key], dec[key]
        r = L['r']
        fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
        for a in axes:
            _bands(a, L)
        dev = (r['p'] - r['p_des'])*1e3
        for i, (c, lab) in enumerate(((ORANGE, 'x'), (AQUA, 'y'), (PURPLE, 'z'))):
            axes[0].plot(r['t'], dev[:, i], color=c, label=lab)
        axes[0].set_ylabel('p − p_d (mm)')
        axes[0].legend(loc='upper right', ncol=3)
        axes[1].plot(r['t'], L['tilt']*1e3, color=ORANGE, label=f"full Λ, Kr = {L['Kr']:g}")
        axes[1].plot(Ld['r']['t'], Ld['tilt']*1e3, color=BLUE, label=f"decoupled Λ, Kr = {Ld['Kr']:g}")
        axes[1].set(xlabel='time (s)', ylabel='hand tilt |e_r| (mrad)', xlim=(0, r['t'][-1]))
        axes[1].legend(loc='upper right')
        hold = tv.window(r, 4, 5)
        mag = np.linalg.norm(dev[hold].mean(axis=0))
        _two(f"{key}: {F_MAG:g} N {name} — {mag:.0f} mm while held, back on target after release",
             footer + " · red band = force on", os.path.join(OUT, fname), fig, axes)

    # D300: sample rate decides stability
    a, b = full['D300-10ms'], full['D300-1ms']
    fig, ax = plt.subplots(figsize=(10, 4.6))
    _bands(ax, b)
    ax.plot(a['r']['t'], a['dev']*1e3, color=ORANGE, label=f"Ts = 10 ms: torque saturated {a['r']['sat_frac']*100:.0f}% "
            "of samples")
    ax.plot(b['r']['t'], b['dev']*1e3, color=BLUE, label=f"Ts = 1 ms: saturated {b['r']['sat_frac']*100:.0f}%")
    ax.axhline(np.linalg.norm(ex['pred_ss'][:3])*1e3, color=GREY, lw=1, ls=':',
               label=f"steady state predicted at q_home ({np.linalg.norm(ex['pred_ss'][:3])*1e3:.0f} mm)")
    ax.set(xlabel='time (s)', ylabel='|p − p_d| (mm)', xlim=(0, b['r']['t'][-1]))
    ax.legend(loc='lower right')
    pp._finish(fig, ax, "Same gains (Dp = 300), different controller period: 10 ms is unstable, 1 ms is stable",
               footer + " · red band = push on", os.path.join(OUT, 'plot_D300_sample_rate.png'))

    # orientation: full vs decoupled, all push scenarios
    fig, ax = plt.subplots(figsize=(10, 4.6))
    for key, c in (('A', PURPLE), ('S', AQUA), ('F', ORANGE)):
        ax.plot(full[key]['r']['t'], full[key]['tilt']*1e3, color=c, label=f"{key}, full Λ")
        ax.plot(dec[key]['r']['t'], dec[key]['tilt']*1e3, color=c, ls=(0, (3, 2)), lw=1.6, label=f"{key}, decoupled Λ")
    ax.set(xlabel='time (s)', ylabel='hand tilt |e_r| (mrad)', xlim=(0, 9), ylim=(0, None))
    ax.legend(loc='upper right', ncol=3)
    pk = max(dec[k]['tilt'].max() for k in ('A', 'S', 'F'))*1e3
    pp._finish(fig, ax, f"Hand tilt under {F_MAG:g} N: full Λ stays tilted, decoupled Λ returns to ≈0",
               footer.replace("Kr = 200", "Kr = 200 (full) / 1000 (decoupled)") +
               f"\ndecoupled peak {pk:.0f} mrad, only while the force is changing · dashed = decoupled Λ",
               os.path.join(OUT, 'plot_orientation_full_vs_decoupled.png'))

    # torque headroom
    fig, ax = plt.subplots(figsize=(10, 4.6))
    keys = ['A', 'B', 'S', 'F', 'D300-1ms']
    cols = [PURPLE, GREY, AQUA, ORANGE, BLUE]
    bw = 0.16
    lim = full['A']['r']['tau_lim']
    for n, (key, c) in enumerate(zip(keys, cols)):
        vals = np.abs(full[key]['r']['tau']).max(axis=0)/lim*100
        ax.bar(np.arange(1, 8) + (n - 2)*bw, vals, bw, color=c, label=key)
    ax.axhline(100, color='#c0392b', lw=1, ls='--')
    ax.text(7.45, 101, 'limit', color='#c0392b', fontsize=9, ha='right', va='bottom')
    ax.set(xlabel='joint', ylabel='peak |τ_j| as % of its limit', xticks=range(1, 8), ylim=(0, 110))
    ax.grid(axis='x', visible=False)
    ax.legend(loc='upper left', ncol=5)
    worst = max(np.max(np.abs(full[k]['r']['tau']).max(axis=0)/lim) for k in keys)*100
    pp._finish(fig, ax, f"Torque headroom: worst joint at {worst:.0f}% of its limit across the stable scenarios",
               footer + f"\nlimits 87 N·m (joints 1-4), 12 N·m (5-7) · D300 at 10 ms saturates "
               f"{full['D300-10ms']['r']['sat_frac']*100:.0f}% of samples and is left out",
               os.path.join(OUT, 'plot_torque_headroom.png'))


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
    import test11_impedance_verification as tv          # also puts the repo root on sys.path
    T0 = time.time()

    for f in os.listdir(OUT):           # regenerate from scratch
        if f.endswith(('.mp4', '.gif', '.png')) or f.startswith('.run_log_'):
            os.remove(os.path.join(OUT, f))

    print(f'running the full-Lambda suite at {F_MAG:g} N ...', flush=True)
    full, ex, log_full = run_suite(tv, decoupled=False)
    print(f'running the decoupled suite at {F_MAG:g} N ...', flush=True)
    dec, ex_dec, log_dec = run_suite(tv, decoupled=True)
    tv.DECOUPLED, tv.KR = False, 200.0
    for name, text in (('full_lambda', log_full), ('decoupled', log_dec)):
        with open(os.path.join(OUT, f'.run_log_{name}.txt'), 'w') as fh:   # kept for the README numbers
            fh.write(text)

    footer = (f"MuJoCo {mujoco.__version__} · sim dt {tv.SIM_DT*1e3:g} ms, controller Ts 10 ms · "
              f"Kp = {tv.K_POS:g}, Kr = 200, Kn = 10 · source: test11_impedance_verification.py")

    rend = Renderer(tv)
    print('rendering scenario videos ...', flush=True)
    for key in ('A', 'B', 'S', 'F', 'D300-10ms', 'D300-1ms'):
        title, desc = SCEN[key]
        render_video(rend, full[key], os.path.join(OUT, f'scenario_{key}.mp4'), title,
                     f"{desc} · {ctrl_line(full[key])}")
    print('rendering comparison videos ...', flush=True)
    for key in ('A', 'S', 'F'):
        render_compare(rend, full[key], dec[key], (f"full Λ, Kr = {full[key]['Kr']:g}",
                                                   f"decoupled Λ, Kr = {dec[key]['Kr']:g}"),
                       os.path.join(OUT, f'compare_orientation_{key}.mp4'),
                       f"{SCEN[key][0].split(':')[0]}: full Λ vs decoupled Λ",
                       "white axes = commanded orientation · coloured axes = actual hand (x red, y green, z blue)", 'tilt',
                       view=ORIENT_VIEW)
    render_compare(rend, full['D300-10ms'], full['D300-1ms'], ("Ts = 10 ms", "Ts = 1 ms"),
                   os.path.join(OUT, 'compare_sample_rate_D300.mp4'),
                   "Dp = 300: controller period decides stability",
                   f"{F_MAG:g} N downward push from 1 s · same gains on both sides", 'dev', T=6.0)

    print('making GIFs ...', flush=True)
    for src, gif, start, length in (('scenario_A.mp4', 'scenario_A.gif', 0.6, 3.4),
                                    ('scenario_B.mp4', 'scenario_B.gif', 1.0, 9.0),
                                    ('scenario_S.mp4', 'scenario_S.gif', 0.6, 6.0),
                                    ('scenario_F.mp4', 'scenario_F.gif', 0.6, 6.0),
                                    ('compare_sample_rate_D300.mp4', 'compare_sample_rate_D300.gif', 0.0, 6.0),
                                    ('compare_orientation_S.mp4', 'compare_orientation_S.gif', 0.6, 6.0)):
        pp.make_gif(os.path.join(OUT, src), os.path.join(OUT, gif), start=start, length=length)

    print('rendering stills ...', flush=True)
    make_hero(rend, full['S'], os.path.join(OUT, 'hero_sideways_push.png'), SCEN['S'][0],
              f"{SCEN['S'][1]} · {ctrl_line(full['S'])}", t=4.0)
    iA = int(np.argmax(full['A']['dev']))
    make_filmstrip(rend, full, [('A', full['A']['r']['t'][iA], 'peak of the bounce'),
                                ('B', 4.0, 'pressed into the wall'),
                                ('S', 4.0, 'push held'),
                                ('F', 4.0, 'pull held'),
                                ('D300-10ms', full['D300-10ms']['r']['t'][-1], 'unstable, torque saturated'),
                                ('D300-1ms', full['D300-1ms']['r']['t'][-1], 'settled')],
                   os.path.join(OUT, 'filmstrip_scenarios.png'),
                   f"{F_MAG:g} N applied force · full Λ, Kp = 100, Kr = 200 · green = target, blue = flange path, "
                   "yellow = applied force")
    make_orientation_still(rend, full['S'], dec['S'], os.path.join(OUT, 'orientation_full_vs_decoupled.png'), 4.0,
                           "Kp = 100, Dp = 20, Ts = 10 ms · tilt = |e_r|, rotation away from the commanded orientation")
    rend.close()

    print('plotting ...', flush=True)
    make_plots(tv, full, dec, ex, footer)

    # summary for the README
    print('\nSUMMARY')
    for name, logs, e in (('full', full, ex), ('decoupled', dec, ex_dec)):
        print(f"[{name}] suite at {F_MAG:g} N: {e['n_fail']} failed rows")
        for row in e['rows']:
            print('   ', ' | '.join(str(x) for x in row))
        for key, L in logs.items():
            r = L['r']
            tr = np.abs(r['tau']).max(axis=0)/r['tau_lim']
            i = int(np.argmax(L['dev']))
            print(f"  {key}: T {r['t'][-1]:.2f}s | peak |dp| {L['dev'].max()*1e3:.1f} mm at {r['t'][i]:.2f}s | "
                  f"end |dp| {L['dev'][-1]*1e3:.2f} mm | peak tilt {L['tilt'].max()*1e3:.1f} mrad | "
                  f"end tilt {L['tilt'][-1]*1e3:.3f} mrad | worst tau {tr.max()*100:.0f}% (j{tr.argmax() + 1}) | "
                  f"sat {r['sat_frac']*100:.1f}% | collapsed {r['collapsed']}")
    for f in sorted(os.listdir(OUT)):
        if f.endswith(('.mp4', '.gif', '.png')):
            print(f"  {f}: {os.path.getsize(os.path.join(OUT, f))/1e6:.2f} MB")
    print(f'total wall time {time.time() - T0:.0f} s')


if __name__ == '__main__':
    main()
