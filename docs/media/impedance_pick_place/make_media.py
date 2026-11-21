"""Regenerate every media file in docs/media/impedance_pick_place/.

Usage (from anywhere):
    MUJOCO_GL=egl python docs/media/impedance_pick_place/make_media.py <repo_root>

How it works
------------
The real pipelines (scripts/run_impedance.py and scripts/run_pick_place.py) are executed
unmodified with runpy. Only I/O is swapped out:
  * mujoco.viewer.launch_passive -> a headless stub that records the sim state every step;
  * perception.camera_stream start/push/stop -> no-ops (they open cv2 windows);
  * CS_Impedance_Controller.compute_Torque is wrapped to log its inputs/outputs (unchanged result);
  * the compiled model's offscreen framebuffer is enlarged (rendering only) so frames can be
    rendered at 1280x720 / 1920x1080. For the yaw-30 run the cube's initial yaw is set in
    memory (model.qpos0), the same kind of start pose as the error-budget study.
Video frames and stills are rendered afterwards from the logged qpos (50 Hz), so rendering
never touches the simulation that produced them. Gains, durations and printed results in
captions are read from the live controller, the script globals and the script's own log.
"""
import argparse
import contextlib
import io
import os
import re
import runpy
import shutil
import subprocess
import sys
import time

import numpy as np

OUT = os.path.dirname(os.path.abspath(__file__))
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
BLUE, ORANGE, AQUA, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#8a8a8a"
FPS = 50
VID_W, VID_H = 1280, 720
YAW_DEG = 30.0
# 3/4 view from the front-right of the table: base, cube and patch all in frame
VIEW = dict(lookat=(0.40, 0.0, 0.52), azimuth=212.0, elevation=-24.0, distance=1.32)

PHASE_NAMES = {
    'pregrasp': 'move to pre-grasp', 'hold': 'hold above cube', 'wrist_detect': 'wrist-camera detection',
    'descend': 'descend to grasp', 'grasp_settle': 'settle at grasp', 'closing': 'close gripper',
    'lift': 'lift', 'move_to_place': 'carry to patch', 'descend_place': 'descend to place',
    'release': 'open gripper', 'retreat': 'retreat', 'done': 'done', 'failed': 'FAILED',
}


# ----------------------------------------------------------------------------- running the pipelines
class _Tee(io.TextIOBase):
    def __init__(self):
        self.buf = io.StringIO()

    def write(self, s):
        self.buf.write(s)
        return len(s)


def run_pipeline(root, script, cube_yaw_deg=None, tail=1.0, t_max=40.0):
    """Run a pipeline script headless; return a dict of logs. tail = seconds recorded after 'done'."""
    import mujoco
    import mujoco.viewer
    import envs.pick_scene as pick_scene
    import perception.camera_stream as cs
    import control.CS_impedance_controller as csic
    from planning.fk import fk

    log = dict(t=[], phase=[], qpos=[], ee=[], cube=[], ctrl_t=[], p_ref=[], e_p=[], e_r=[],
               events=[], snap={}, globals=None, controller=None, model=None)

    # I/O stubs ------------------------------------------------------------------------------
    cs.start_stream = lambda *a, **k: None
    cs.push_frames = lambda *a, **k: None
    cs.stop_stream = lambda *a, **k: None

    orig_load = pick_scene.__dict__.setdefault('_orig_load_pick_scene', pick_scene.load_pick_scene)

    def load_pick_scene():
        m = orig_load()
        m.vis.global_.offwidth, m.vis.global_.offheight = 1920, 1080   # rendering only
        if cube_yaw_deg is not None:
            bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'cube')
            adr = m.jnt_qposadr[m.body_jntadr[bid]]
            h = np.deg2rad(cube_yaw_deg) / 2
            m.qpos0[adr + 3:adr + 7] = [np.cos(h), 0, 0, np.sin(h)]
            m.body_quat[bid] = [np.cos(h), 0, 0, np.sin(h)]
        log['model'] = m
        return m
    pick_scene.load_pick_scene = load_pick_scene

    orig_ct = csic.CS_Impedance_Controller.__dict__.get('_orig_compute_Torque',
                                                         csic.CS_Impedance_Controller.compute_Torque)
    csic.CS_Impedance_Controller._orig_compute_Torque = orig_ct

    def compute_Torque(self, q, dq, p_des, R_des, model, data, v_des=None):
        tau, e_p, e_r = orig_ct(self, q, dq, p_des, R_des, model, data, v_des=v_des)
        log['controller'] = self
        log['ctrl_t'].append(data.time)
        log['p_ref'].append(np.array(p_des, dtype=float))
        log['e_p'].append(np.array(e_p, dtype=float))
        log['e_r'].append(np.array(e_r, dtype=float))
        return tau, e_p, e_r
    csic.CS_Impedance_Controller.compute_Torque = compute_Torque

    state = dict(done_t=None, last_phase=None, n=0)

    class Viewer:
        def __init__(self, m, d):
            self.m, self.d = m, d
            self.cam = mujoco.MjvCamera()

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def is_running(self):
            if self.d.time > t_max:
                return False
            return state['done_t'] is None or self.d.time < state['done_t'] + tail

        def sync(self):
            g = sys._getframe(1).f_globals          # the script's module globals
            log['globals'] = g
            d, phase = self.d, g.get('phase')
            if phase != state['last_phase']:
                log['events'].append((d.time, phase))
                # the state the script sees when it acts on the new phase
                log['snap'][phase] = (d.time, d.qpos.copy())
                if phase in ('done', 'failed'):
                    state['done_t'] = d.time
                state['last_phase'] = phase
            if state['n'] % int(round(1 / (FPS * self.m.opt.timestep))) == 0:
                log['t'].append(d.time)
                log['phase'].append(phase)
                log['qpos'].append(d.qpos.copy())
                log['ee'].append(fk(d.qpos[:7])[:3, 3].copy())
                adr = self.m.jnt_qposadr[self.m.body_jntadr[
                    mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, 'cube')]]
                log['cube'].append(d.qpos[adr:adr + 3].copy())
            state['n'] += 1

    mujoco.viewer.launch_passive = lambda m, d, **k: Viewer(m, d)

    out = _Tee()
    t0 = time.time()
    with contextlib.redirect_stdout(out):
        runpy.run_path(os.path.join(root, script), run_name='__main__')
    log['stdout'] = out.buf.getvalue()
    log['wall'] = time.time() - t0
    for k in ('t', 'qpos', 'ee', 'cube', 'ctrl_t', 'p_ref', 'e_p', 'e_r'):
        log[k] = np.array(log[k])
    # sag of the position-servo pipeline, measured the same way the impedance script prints it
    g = log['globals']
    for ph, key in (('grasp', 'p_grasp'), ('place', 'p_place_down')):
        if ph in log['snap'] and key in g and 'p_ref' not in g:
            z = fk(log['snap'][ph][1][:7])[2, 3]
            log.setdefault('servo_sag', {})[ph] = (g[key][2], z, (g[key][2] - z) * 1000)
    return log


def parse_impedance_stdout(s):
    r = {}
    m = re.findall(r"commanded z ([\d.]+) \| actual z ([\d.]+) \| sag ([-\d.]+) mm", s)
    r['grasp_sag'], r['place_sag'] = [tuple(map(float, x)) for x in m[:2]]
    r['place_err'] = float(re.search(r"place x-y error: ([\d.]+) mm", s).group(1))
    r['tilt'] = float(re.search(r"cube final tilt: ([\d.]+) deg", s).group(1))
    r['yaw_est'] = float(re.search(r"estimated yaw: ([-\d.]+) deg", s).group(1))
    r['wrist_err'] = float(re.search(r"x-y err ([\d.]+) mm", s).group(1))
    r['patch_err'] = float(re.search(r"Green patch x-y error: ([\d.]+) mm", s).group(1))
    r['grasp_ok'] = 'grasp SUCCEEDED' in s
    return r


# ----------------------------------------------------------------------------- image helpers
class Video:
    def __init__(self, path, w, h, fps=FPS):
        self.p = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "slow",
             "-pix_fmt", "yuv420p", "-crf", "22", "-movflags", "+faststart", str(path)],
            stdin=subprocess.PIPE)

    def add(self, frame):
        self.p.stdin.write(np.ascontiguousarray(frame).tobytes())

    def close(self):
        self.p.stdin.close()
        self.p.wait()


def make_gif(mp4, gif, width=600, fps=12, start=None, length=None):
    trim = (["-ss", str(start)] if start is not None else []) + (["-t", str(length)] if length else [])
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *trim, "-i", str(mp4), "-vf",
                    f"fps={fps},scale={width}:-1:flags=lanczos,split[a][b];"
                    "[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4",
                    str(gif)], check=True)


def label(img, title, subtitle=None, corner=None, scale=None):
    from PIL import Image, ImageDraw, ImageFont
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im, "RGBA")
    s = scale or im.width / 1280
    f1, f2 = ImageFont.truetype(FONT_B, int(26 * s)), ImageFont.truetype(FONT, int(19 * s))
    pad = int(16 * s)
    lines = [(title, f1)] + ([(subtitle, f2)] if subtitle else [])
    h = sum(f.getbbox(t)[3] + int(6 * s) for t, f in lines)
    w = max(f.getlength(t) for t, f in lines)
    d.rounded_rectangle([pad, pad, 3 * pad + w, 2 * pad + h], radius=int(8 * s), fill=(15, 15, 15, 170))
    y = pad + pad // 2
    for t, f in lines:
        d.text((2 * pad, y), t, font=f, fill="white")
        y += f.getbbox(t)[3] + int(6 * s)
    if corner:
        fc = ImageFont.truetype(FONT, int(22 * s))
        x0 = im.width - fc.getlength(corner) - 3 * pad
        y0 = im.height - int(50 * s) - pad
        d.rounded_rectangle([x0, y0, im.width - pad, im.height - pad], radius=int(8 * s), fill=(15, 15, 15, 170))
        d.text((x0 + pad, y0 + int(11 * s)), corner, font=fc, fill="white")
    return np.asarray(im)


def tag(img, text, xy, size=18, anchor_right=False):
    """small label box at xy (top-left, or top-right if anchor_right)"""
    from PIL import Image, ImageDraw, ImageFont
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im, "RGBA")
    f = ImageFont.truetype(FONT_B, size)
    w, h = f.getlength(text), f.getbbox(text)[3]
    x, y = xy
    if anchor_right:
        x -= w + 16
    d.rounded_rectangle([x, y, x + w + 16, y + h + 12], radius=6, fill=(15, 15, 15, 170))
    d.text((x + 8, y + 5), text, font=f, fill="white")
    return np.asarray(im)


def inset(frame, small, x, y, border=3):
    out = frame.copy()
    h, w = small.shape[:2]
    out[y - border:y + h + border, x - border:x + w + border] = 255
    out[y:y + h, x:x + w] = small
    return out


class SceneRenderer:
    """Renders logged qpos (kinematics only) from a free camera or a named camera."""

    def __init__(self, model):
        import mujoco
        self.mj, self.m = mujoco, model
        self.d = mujoco.MjData(model)
        self._r = {}

    def render(self, qpos, w, h, camera=None, view=VIEW):
        mj = self.mj
        if (w, h) not in self._r:
            self._r[(w, h)] = mj.Renderer(self.m, height=h, width=w)
        r = self._r[(w, h)]
        self.d.qpos[:] = qpos
        mj.mj_forward(self.m, self.d)
        if camera is None:
            camera = mj.MjvCamera()
            camera.lookat[:] = view['lookat']
            camera.azimuth, camera.elevation, camera.distance = view['azimuth'], view['elevation'], view['distance']
        r.update_scene(self.d, camera=camera)
        return r.render().copy()

    def close(self):
        for r in self._r.values():
            r.close()


# ----------------------------------------------------------------------------- media builders
def settings_line(ctrl):
    kp, kr, kn = ctrl.Kp[0, 0], ctrl.Kr[0, 0], ctrl.Kn[0, 0]
    zeta = ctrl.Dp[0, 0] / (2 * np.sqrt(kp))
    return (f"Franka Panda · CS impedance Kp={kp:g} N/m, Kr={kr:g} N·m/rad, ζ={zeta:g} · "
            f"null-space Kn={kn:g}")


def phase_at(log, t):
    i = np.searchsorted(log['t'], t, side='right') - 1
    return log['phase'][max(i, 0)]


def render_video(log, path, title, subtitle):
    sr = SceneRenderer(log['model'])
    vid = Video(path, VID_W, VID_H)
    for t, ph, q in zip(log['t'], log['phase'], log['qpos']):
        f = sr.render(q, VID_W, VID_H)
        wr = sr.render(q, 320, 240, camera='wrist_cam')
        f = inset(f, wr, 20, VID_H - 240 - 20)
        f = tag(f, "wrist_cam", (28, VID_H - 240 - 12), size=15)
        f = label(f, title, subtitle, corner=f"t = {t:5.2f} s  ·  {PHASE_NAMES.get(ph, ph)}")
        vid.add(f)
    vid.close()
    sr.close()


def project_points(model, qpos, cam_view, W, H, extra=()):
    """pixel coords (in a WxH free-camera render) of every body origin plus extra 3-D points"""
    import mujoco
    d = mujoco.MjData(model)
    d.qpos[:] = qpos
    mujoco.mj_forward(model, d)
    opt, scn = mujoco.MjvOption(), mujoco.MjvScene(model, maxgeom=2000)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = cam_view['lookat']
    cam.azimuth, cam.elevation, cam.distance = cam_view['azimuth'], cam_view['elevation'], cam_view['distance']
    mujoco.mjv_updateScene(model, d, opt, None, cam, mujoco.mjtCatBit.mjCAT_ALL, scn)
    gl = scn.camera[0]
    pos, fwd, up = np.array(gl.pos), np.array(gl.forward), np.array(gl.up)
    right = np.cross(fwd, up)
    fy = 0.5 * H / np.tan(np.deg2rad(model.vis.global_.fovy) / 2)
    pts = [d.xpos[i] for i in range(1, model.nbody)] + list(extra)
    uv = []
    for p in pts:
        v = np.asarray(p) - pos
        z = v @ fwd
        uv.append((W / 2 + fy * (v @ right) / z, H / 2 - fy * (v @ up) / z))
    return np.array(uv)


def make_filmstrip(log, res, path, subtitle):
    from PIL import Image
    import mujoco
    m = log['model']
    sr = SceneRenderer(m)
    ev = dict((p, t) for t, p in reversed(log['events']))   # first time each phase starts
    shots = [  # (time, label) — taken from the run's own phase events
        (ev['hold'], 'pre-grasp'),
        (ev['closing'] + 0.9, 'grasp'),
        (ev['move_to_place'], 'lifted'),
        (ev['descend_place'] + 1.0, 'descend to place'),
        (ev['retreat'] + 1.2, 'released'),
    ]
    W, H = 1920, 1080
    tw, th, gap = 560, 480, 12
    idx = [int(np.argmin(np.abs(log['t'] - t))) for t, _ in shots]
    # one shared crop for all tiles: encloses every body (arm, cube, table) in every shot
    uv = np.vstack([project_points(m, log['qpos'][i], VIEW, W, H,
                                   extra=[log['ee'][i] + [0, 0, 0.15]]) for i in idx])
    uv = uv[(uv[:, 0] > -W) & (uv[:, 0] < 2 * W)]
    x0, x1 = np.percentile(uv[:, 0], 0) - 40, np.percentile(uv[:, 0], 100) + 40
    y0, y1 = np.min(uv[:, 1]) - 60, np.max(uv[:, 1]) + 40
    cw = max(x1 - x0, (y1 - y0) * tw / th)
    ch = cw * th / tw
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    bx = int(np.clip(cx - cw / 2, 0, W - cw))
    by = int(np.clip(cy - ch / 2, 0, H - ch))
    tiles = []
    for (t, lab), i in zip(shots, idx):
        full = sr.render(log['qpos'][i], W, H)
        tile = np.asarray(Image.fromarray(full[by:by + int(ch), bx:bx + int(cw)]).resize((tw, th), Image.LANCZOS))
        tiles.append(tag(tile, f"t = {log['t'][i]:.2f} s · {lab}", (10, th - 44), size=17))
    sr.close()
    Wc = len(tiles) * tw + (len(tiles) + 1) * gap
    head = 100
    canvas = np.full((th + 2 * gap + head, Wc, 3), 245, np.uint8)
    for k, tile in enumerate(tiles):
        x = gap + k * (tw + gap)
        canvas[head + gap:head + gap + th, x:x + tw] = tile
    canvas = label(canvas, "Pick-and-place phases (run_impedance.py, default scene)", subtitle, scale=1.0)
    Image.fromarray(canvas).save(path, optimize=True)


def make_perception_still(log, res, path):
    """fixed-cam startup frame with the script's detections + wrist-cam frame at its detection step"""
    import cv2
    from PIL import Image
    from perception.detector import segment_red, segment_green
    import mujoco
    m, g = log['model'], log['globals']
    H, W = g['H'], g['W']
    sr = SceneRenderer(m)
    q0 = log['qpos'][0]
    fixed = sr.render(q0, W, H, camera=g['CAM_NAME'])
    _, c_red, _ = segment_red(fixed)
    mask_g, c_grn, _ = segment_green(fixed)
    t_w, q_w = log['snap']['wrist_detect']
    wrist = sr.render(q_w, W, H, camera='wrist_cam')
    mask_w, c_w, _ = segment_red(wrist)
    sr.close()

    f = fixed.copy()
    cv2.drawMarker(f, (int(c_red[0]), int(c_red[1])), (255, 255, 0), cv2.MARKER_CROSS, 26, 2)
    cv2.drawMarker(f, (int(round(c_grn[0])), int(round(c_grn[1]))), (255, 255, 0), cv2.MARKER_CROSS, 26, 2)
    cv2.putText(f, "cube", (int(c_red[0]) + 16, int(c_red[1]) + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    cv2.putText(f, "patch", (int(c_grn[0]) + 16, int(c_grn[1]) - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

    w = wrist.copy()
    cnts, _ = cv2.findContours(mask_w, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rect = cv2.minAreaRect(max(cnts, key=cv2.contourArea))
    cv2.drawContours(w, [np.int32(cv2.boxPoints(rect))], 0, (255, 255, 0), 2)
    cv2.drawMarker(w, (int(c_w[0]), int(c_w[1])), (255, 255, 0), cv2.MARKER_CROSS, 26, 2)

    f = tag(f, f"{g['CAM_NAME']} at t = 0 s: cube centroid + depth, patch ray ∩ plane", (12, H - 44), size=15)
    w = tag(w, f"wrist_cam at t = {t_w:.2f} s: mask, min-area rect → yaw", (12, H - 44), size=15)
    gap, head = 16, 104
    canvas = np.full((H + head + gap, 2 * W + 3 * gap, 3), 245, np.uint8)
    canvas[head:head + H, gap:gap + W] = f
    canvas[head:head + H, 2 * gap + W:2 * gap + 2 * W] = w
    canvas = label(canvas, "Perception: what the pipeline sees",
                   f"patch error {res['patch_err']:.2f} mm · wrist cube error {res['wrist_err']:.2f} mm · "
                   f"estimated yaw {res['yaw_est'] + 0.0:.1f}°", scale=1.0)
    Image.fromarray(canvas).save(path, optimize=True)


def make_hero(log, path, title, subtitle):
    from PIL import Image
    sr = SceneRenderer(log['model'])
    ev = dict((p, t) for t, p in reversed(log['events']))
    t = ev['move_to_place'] + 1.4      # mid-carry
    i = int(np.argmin(np.abs(log['t'] - t)))
    img = sr.render(log['qpos'][i], 1920, 1080, view=dict(VIEW, distance=VIEW['distance'] * 0.92))
    sr.close()
    img = label(img, title, subtitle, corner=f"t = {log['t'][i]:.2f} s  ·  carry to patch")
    Image.fromarray(img).save(path, optimize=True)


# ----------------------------------------------------------------------------- plots
def plot_style():
    import matplotlib as mpl
    mpl.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False,
        'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.8, 'axes.axisbelow': True,
        'axes.edgecolor': '#555555', 'lines.linewidth': 2, 'legend.frameon': False,
        'savefig.dpi': 150, 'figure.dpi': 150,
    })


def _finish(fig, ax, title, footer, path):
    ax.set_title(title, loc='left', fontweight='bold', fontsize=13, pad=12)
    fig.text(0.01, 0.01, footer, color=GREY, fontsize=8.5, ha='left', va='bottom')
    fig.tight_layout(rect=(0, 0.04 + 0.03 * footer.count(chr(10)), 1, 1))
    fig.savefig(path)
    import matplotlib.pyplot as plt
    plt.close(fig)


def _phase_bands(ax, log, ymax_frac=1.0, names=True):
    ev = log['events']
    shade = {'descend', 'lift', 'descend_place', 'move_to_place', 'pregrasp', 'retreat'}
    for k, (t0, p) in enumerate(ev):
        t1 = ev[k + 1][0] if k + 1 < len(ev) else log['t'][-1]
        if p in shade:
            ax.axvspan(t0, t1, color='#f2f2f2', zorder=0, lw=0)


def make_plots(logs, res, footer):
    import matplotlib.pyplot as plt
    plot_style()
    d, y = logs['default'], logs['yaw30']

    # 1. tracking error (linear mm; the two runs overlap almost exactly, so default is drawn dashed on top)
    fig, ax = plt.subplots(figsize=(10, 4.6))
    _phase_bands(ax, d)
    pk = {}
    for lg, c, name, ls, z in ((y, ORANGE, f'cube yaw {YAW_DEG:g}°', '-', 2), (d, BLUE, 'default scene (yaw 0°)', (0, (4, 3)), 3)):
        e = np.linalg.norm(lg['e_p'], axis=1) * 1000
        ax.plot(lg['ctrl_t'], e, color=c, label=name, ls=ls, zorder=z)
        pk[name] = (lg['ctrl_t'][e.argmax()], e.max())
    tp, ep = pk['default scene (yaw 0°)']
    ax.annotate(f"peak {ep:.2f} mm (t = {tp:.2f} s, {PHASE_NAMES[phase_at(d, tp)]})", (tp, ep), xytext=(14, 4),
                textcoords='offset points', color=BLUE, fontsize=9, va='bottom')
    ax.set_xlabel('time (s)')
    ax.set_ylabel('‖e_p‖ end-effector position error (mm)')
    ax.set_xlim(0, d['ctrl_t'][-1])
    ax.set_ylim(0, ep * 1.3)
    ev = dict((p, t) for t, p in reversed(d['events']))
    for p, txt in (('closing', 'gripper closes'), ('release', 'gripper opens')):
        ax.axvline(ev[p], color=GREY, lw=1, ls='--')
        ax.text(ev[p] + 0.08, ep * 1.27, txt, color=GREY, fontsize=8.5, va='top')
    ax.legend(loc='upper left', bbox_to_anchor=(0, 0.93))
    _finish(fig, ax, f"End-effector position error stays below {np.ceil(ep * 10) / 10:.1f} mm through the whole task",
            footer + " · grey bands = trajectory moves", os.path.join(OUT, 'plot_ee_tracking_error.png'))

    # 2. height commanded vs actual (default run)
    fig, ax = plt.subplots(figsize=(10, 4.6))
    _phase_bands(ax, d)
    ee_z = d['p_ref'][:, 2] - d['e_p'][:, 2]
    ax.plot(d['ctrl_t'], ee_z, color=ORANGE, label='actual EE height', lw=3.2)
    ax.plot(d['ctrl_t'], d['p_ref'][:, 2], color=BLUE, label='commanded EE height', ls=(0, (4, 3)))
    ax.plot(d['t'], d['cube'][:, 2], color=AQUA, label='cube centre height')
    for arr, c, tt in ((ee_z, ORANGE, d['ctrl_t']), (d['cube'][:, 2], AQUA, d['t'])):
        ax.annotate(f"{arr[-1]:.3f} m", (tt[-1], arr[-1]), xytext=(6, 0), textcoords='offset points',
                    color=c, fontsize=9, va='center')
    ax.set_xlim(0, d['t'][-1] * 1.08)
    ax.set_xlabel('time (s)')
    ax.set_ylabel('height above floor (m)')
    ax.legend(loc='upper right', ncol=3)
    ax.set_ylim(0.38, 0.85)
    _finish(fig, ax, f"Commanded vs actual height (default scene): sag {res['default']['grasp_sag'][2]:.2f} mm at grasp, "
            f"{res['default']['place_sag'][2]:.2f} mm at place", footer + " · grey bands = trajectory moves",
            os.path.join(OUT, 'plot_ee_height_commanded_vs_actual.png'))

    # 3. sag impedance vs position servo
    s = logs['servo']['servo_sag']
    imp = [res['default']['grasp_sag'][2], res['default']['place_sag'][2]]
    srv = [s['grasp'][2], s['place'][2]]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    x = np.arange(2)
    bw = 0.36
    for off, vals, c, name in ((-bw / 2, imp, BLUE, 'CS impedance (run_impedance.py)'),
                               (bw / 2, srv, AQUA, 'joint position servo (run_pick_place.py)')):
        b = ax.bar(x + off, vals, bw, color=c, label=name)
        for rect, v in zip(b, vals):
            ax.text(rect.get_x() + rect.get_width() / 2, v + 0.08, f"{v:.2f} mm", ha='center', fontsize=10, color=c)
    ax.set_xticks(x, ['at grasp pose', 'at place-down pose'])
    ax.set_ylabel('sag: commanded − reached EE z (mm)')
    ax.grid(axis='x', visible=False)
    ax.set_ylim(0, max(srv + imp) * 1.25)
    ax.legend(loc='upper left')
    _finish(fig, ax, "End-effector sag at contact poses: impedance vs position servo",
            footer.replace(' · source: scripts/run_impedance.py', '') + "\n"
            f"Measured on the default scene at the step each pipeline reaches the pose · place error: impedance "
            f"{res['default']['place_err']:.2f} mm, servo {logs['servo']['place_err']:.2f} mm",
            os.path.join(OUT, 'plot_sag_impedance_vs_position_servo.png'))

    # 4. phase timeline (phase durations are fixed in the script; the yaw-30 run is identical)
    fig, ax = plt.subplots(figsize=(11, 2.6))
    short = {'pregrasp': 'to pre-grasp', 'hold': '', 'wrist_detect': '', 'descend': 'descend', 'grasp_settle': '',
             'closing': 'close', 'lift': 'lift', 'move_to_place': 'carry', 'descend_place': 'descend',
             'release': 'open', 'retreat': 'retreat', 'done': 'hold'}
    cmap = {'pregrasp': BLUE, 'descend': BLUE, 'lift': BLUE, 'move_to_place': BLUE, 'descend_place': BLUE,
            'retreat': BLUE, 'hold': '#b9b9b9', 'grasp_settle': '#b9b9b9', 'wrist_detect': '#b9b9b9',
            'closing': ORANGE, 'release': ORANGE, 'done': '#dddddd'}
    same = [(round(t, 3), p) for t, p in d['events']] == [(round(t, 3), p) for t, p in y['events']]
    ev = d['events']
    for k, (t0, p) in enumerate(ev):
        t1 = ev[k + 1][0] if k + 1 < len(ev) else d['t'][-1]
        ax.barh(0, t1 - t0, left=t0, color=cmap.get(p, GREY), edgecolor='white', height=0.6)
        if short[p]:
            ax.text((t0 + t1) / 2, 0, short[p], ha='center', va='center', fontsize=9,
                    color='white' if p != 'done' else '#555555')
        if p in ('hold', 'wrist_detect', 'grasp_settle'):
            pass
    th = dict((p, t) for t, p in reversed(ev))
    ax.annotate('wrist-camera\ndetection', (th['wrist_detect'], 0.3), xytext=(th['wrist_detect'], 0.75),
                ha='center', fontsize=8.5, color='#555555', arrowprops=dict(arrowstyle='-', color='#999999'))
    ax.set_yticks([])
    ax.set_ylim(-0.5, 1.15)
    ax.set_xlim(0, d['t'][-1])
    ax.set_xlabel('time (s)')
    ax.grid(axis='y', visible=False)
    ax.spines['left'].set_visible(False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=BLUE, label='trajectory move'), Patch(color='#b9b9b9', label='hold / detect'),
                       Patch(color=ORANGE, label='gripper close / open')], loc='upper right', ncol=3, fontsize=9)
    td = dict((p, t) for t, p in d['events'])['done']
    _finish(fig, ax, f"Phase timeline of run_impedance.py: task complete at {td:.2f} s",
            footer.replace(' · source: scripts/run_impedance.py', '') +
            (f" · yaw {YAW_DEG:g}° run has identical phase times" if same else f" · yaw {YAW_DEG:g}° run differs"),
            os.path.join(OUT, 'plot_phase_timeline.png'))


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('root')
    args = ap.parse_args()
    root = os.path.abspath(args.root)
    sys.path.insert(0, root)
    os.chdir(root)
    os.environ.setdefault('MUJOCO_GL', 'egl')
    T0 = time.time()

    for f in os.listdir(OUT):           # regenerate from scratch
        if f.endswith(('.mp4', '.gif', '.png')):
            os.remove(os.path.join(OUT, f))

    logs = {}
    print('running run_impedance.py (default scene) ...', flush=True)
    logs['default'] = run_pipeline(root, 'scripts/run_impedance.py')
    print(f'running run_impedance.py (cube yaw {YAW_DEG:g}°) ...', flush=True)
    logs['yaw30'] = run_pipeline(root, 'scripts/run_impedance.py', cube_yaw_deg=YAW_DEG)
    print('running run_pick_place.py (position servo) ...', flush=True)
    logs['servo'] = run_pipeline(root, 'scripts/run_pick_place.py')
    logs['servo']['place_err'] = float(re.search(r"Place x-y error: ([\d.]+) mm", logs['servo']['stdout']).group(1))

    res = {k: parse_impedance_stdout(logs[k]['stdout']) for k in ('default', 'yaw30')}
    for k in ('default', 'yaw30', 'servo'):
        with open(os.path.join(OUT, f'.run_log_{k}.txt'), 'w') as fh:   # kept for the README numbers
            fh.write(logs[k]['stdout'])

    ctrl = logs['default']['controller']
    sub = settings_line(ctrl)
    footer = (f"MuJoCo {__import__('mujoco').__version__}, dt = {logs['default']['model'].opt.timestep*1000:g} ms · "
              f"Kp={ctrl.Kp[0,0]:g} N/m, Kr={ctrl.Kr[0,0]:g} N·m/rad, critical damping, Kn={ctrl.Kn[0,0]:g} · "
              f"source: scripts/run_impedance.py")

    print('rendering videos ...', flush=True)
    r = res['default']
    render_video(logs['default'], os.path.join(OUT, 'impedance_pick_place_full.mp4'),
                 "Camera-guided pick-and-place, Cartesian impedance control",
                 sub + f" · place error {r['place_err']:.2f} mm")
    r = res['yaw30']
    render_video(logs['yaw30'], os.path.join(OUT, 'impedance_pick_place_yaw30.mp4'),
                 f"Cube turned {YAW_DEG:g}°: wrist camera estimates yaw {r['yaw_est']:.1f}°",
                 sub + f" · place error {r['place_err']:.2f} mm")

    ev = dict((p, t) for t, p in reversed(logs['default']['events']))
    g0 = ev['closing'] - 0.3
    make_gif(os.path.join(OUT, 'impedance_pick_place_full.mp4'),
             os.path.join(OUT, 'impedance_pick_place_grasp_carry.gif'), start=round(g0, 2),
             length=round(ev['descend_place'] - g0, 2))
    ev = dict((p, t) for t, p in reversed(logs['yaw30']['events']))
    g0 = ev['wrist_detect'] - 0.3
    make_gif(os.path.join(OUT, 'impedance_pick_place_yaw30.mp4'),
             os.path.join(OUT, 'impedance_pick_place_yaw30_grasp.gif'), start=round(g0, 2),
             length=round(ev['lift'] + 0.8 - g0, 2))

    print('rendering stills ...', flush=True)
    make_hero(logs['default'], os.path.join(OUT, 'hero_impedance_pick_place.png'),
              "Camera-guided pick-and-place, Cartesian impedance control", sub)
    make_filmstrip(logs['default'], res['default'], os.path.join(OUT, 'filmstrip_pick_place_phases.png'), sub)
    make_perception_still(logs['default'], res['default'], os.path.join(OUT, 'perception_fixed_and_wrist_cam.png'))
    make_perception_still(logs['yaw30'], res['yaw30'], os.path.join(OUT, 'perception_wrist_cam_yaw30.png'))

    print('plotting ...', flush=True)
    make_plots(logs, res, footer)

    # summary for the README
    print('\nSUMMARY')
    for k in ('default', 'yaw30'):
        lg, r = logs[k], res[k]
        e = np.linalg.norm(lg['e_p'], axis=1) * 1000
        er = np.linalg.norm(lg['e_r'], axis=1) * 1000
        done = dict((p, t) for t, p in lg['events']).get('done')
        print(f"{k}: done {done:.2f}s | peak e_p {e.max():.3f} mm at {lg['ctrl_t'][e.argmax()]:.2f}s | "
              f"peak e_r {er.max():.2f} mrad at {lg['ctrl_t'][er.argmax()]:.2f}s | {r}")
    print('servo:', logs['servo']['servo_sag'], 'place err', logs['servo']['place_err'])
    print(f'total wall time {time.time() - T0:.0f} s')


if __name__ == '__main__':
    main()
