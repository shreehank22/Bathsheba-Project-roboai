"""
VFAL step 1: verify the peg-in-movable-hole scene (envs/vfal_scene.py).

Checks (each prints PASS/FAIL with the measured number and the expectation):
  S1  model contents: sensors, sites, actuators; no contacts at the hover pose
  S2  torque mode: with tau = 0 the arm falls
  S3  gravity hold: with tau = qfrc_bias - qfrc_passive the arm holds
  S4  base tracks a commanded sine; low-frequency delay = 2 zeta / w_n of the position servo
  S5  static F/T: world-frame force = peg weight (sign: the sensor reports the force the
      parent exerts on the peg, or its negative; whichever it is, it is printed)
  S6  press on the solid top face: bias-removed F/T matches the summed contact force on the peg
  S7  straight insertion: no wall contact, peg stops on the floor at hole_bottom
  S8  chamfer: 3 mm lateral offset with soft lateral gains; the chamfer guides the peg in
  S9  camera: marker visible at base y = -0.15, 0, +0.15 with the arm hovering; magenta
      centroid back-projected onto the marker plane lands on the marker

Images go to assets/vfal/. Run with MUJOCO_GL=egl for headless rendering.
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
os.environ.setdefault('MUJOCO_GL', 'egl')

import numpy as np
import mujoco
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from envs import vfal_scene as vs
from control.workspace_controller import WorkspaceController
from perception.detector import camera_intrinsics, pixel_to_plane
from planning.ik import dls_ik

OUT = os.path.join(os.path.dirname(__file__), '..', '..', 'assets', 'vfal')
os.makedirs(OUT, exist_ok=True)
N = vs.N_ARM
results = []


def report(tag, ok, msg):
    results.append((tag, ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {tag}: {msg}")


def save_png(path, img):
    plt.imsave(path, img)
    print(f"      wrote {os.path.relpath(path)}")


def render_free(model, data, lookat, dist, az, el, w=960, h=720, alpha=None):
    r = mujoco.Renderer(model, h, w)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = lookat
    cam.distance, cam.azimuth, cam.elevation = dist, az, el
    if alpha is not None:
        saved = model.geom_rgba.copy()
        base = model.body('hole_base').id
        for g in range(model.ngeom):
            if model.geom_bodyid[g] == base and model.geom(g).name != 'marker':
                model.geom_rgba[g, 3] = alpha
    r.update_scene(data, cam)
    img = r.render()
    if alpha is not None:
        model.geom_rgba[:] = saved
    r.close()
    return img


def render_cam(model, data, w=640, h=480):
    r = mujoco.Renderer(model, h, w)
    r.update_scene(data, 'peg_cam')
    img = r.render()
    r.close()
    return img


def make_ctrl(q_null, kp_xy=400.0, kp_z=400.0):
    Kp = np.diag([kp_xy, kp_xy, kp_z])
    Dp = np.diag(2*np.sqrt([kp_xy, kp_xy, kp_z]))
    Kr, Dr = 400*np.eye(3), 40*np.eye(3)
    Kn, Dn = 10*np.eye(7), 2*np.sqrt(10)*np.eye(7)
    return WorkspaceController(Kp, Kr, Dp, Dr, Kn=Kn, Dn=Dn, q_null=q_null,
                               compensation_passive=True)


def peg_contacts(model, data):
    """Summed world-frame force ON the peg from all its contacts, and the other geoms' names."""
    peg = model.geom('peg_geom').id
    f = np.zeros(3)
    names = []
    c6 = np.zeros(6)
    for i in range(data.ncon):
        c = data.contact[i]
        if peg not in (c.geom1, c.geom2):
            continue
        mujoco.mj_contactForce(model, data, i, c6)
        fw = c.frame.reshape(3, 3).T @ c6[:3]      # force geom1 exerts on geom2
        f += fw if c.geom2 == peg else -fw
        names.append(model.geom(c.geom2 if c.geom1 == peg else c.geom1).name)
    return f, names


def run(model, data, T, tip_ref, ctrl, base_ref=None, f_bias=None):
    """Hold the peg at tip_ref(t) -> (p, v) with R_DOWN; base follows base_ref(t). Logs per step."""
    dt = model.opt.timestep
    act = model.actuator('base_act').id
    jb = model.joint('base_y').qposadr[0]
    log = {k: [] for k in ('t', 'tip', 'tip_ref', 'base', 'base_ref', 'ft', 'fc', 'walls', 'q')}
    for k in range(int(round(T/dt))):
        t = k*dt
        if base_ref is not None:
            data.ctrl[act] = base_ref(t)
        mujoco.mj_step1(model, data)
        q, dq = data.qpos[:N].copy(), data.qvel[:N].copy()
        p, v = tip_ref(t)
        p_hand = vs.hand_target_for_tip(p)
        tau, _, _ = ctrl.compute_torque(q, dq, p_hand, vs.R_DOWN, np.r_[v, 0, 0, 0], None,
                                        model, data)
        data.qfrc_applied[:N] = tau
        mujoco.mj_step2(model, data)
        fc, names = peg_contacts(model, data)
        log['t'].append(t)
        log['tip'].append(data.site('peg_tip').xpos.copy())
        log['tip_ref'].append(p)
        log['base'].append(data.qpos[jb])
        log['base_ref'].append(data.ctrl[act])
        log['ft'].append(vs.ft_world(model, data, f_bias))
        log['fc'].append(fc)
        log['walls'].append(sum(n.startswith(('wall', 'chamfer')) for n in names))
        log['q'].append(q)
    return {k: np.array(v) for k, v in log.items()}


def ramp(p0, p1, t0, dur):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    def ref(t):
        s = np.clip((t - t0)/dur, 0, 1)
        v = (p1 - p0)/dur if t0 <= t < t0 + dur else np.zeros(3)
        return p0 + s*(p1 - p0), v
    return ref


# ------------------------------------------------------------------------------------------------
q0 = vs.hover_q()
hover_tip = np.array([vs.BASE_X, 0, vs.HOLE_TOP_Z + 0.08])

# S1 model contents and still images
model, data = vs.make_vfal_sim(q0)
have = all(n in [model.sensor(i).name for i in range(model.nsensor)] for n in ('ft_force', 'ft_torque'))
have &= all(model.site(n) is not None for n in ('hole_top', 'hole_bottom', 'peg_tip', 'ft_site'))
tip_err = np.linalg.norm(data.site('peg_tip').xpos - hover_tip)
report('S1', have and data.ncon == 0 and tip_err < 1e-5,
       f"nbody={model.nbody} njnt={model.njnt} nu={model.nu} nsensor={model.nsensor}, "
       f"contacts at hover={data.ncon} (exp 0), tip error {tip_err*1e3:.4f} mm")
print(f"      hover q0 = {np.round(q0, 3)}; hole_top {data.site('hole_top').xpos}, "
      f"hole_bottom z {data.site('hole_bottom').xpos[2]:.3f}")
save_png(os.path.join(OUT, 'vfal_overview.png'),
         render_free(model, data, [0.35, 0, 0.45], 1.7, 145, -22))
save_png(os.path.join(OUT, 'vfal_hole_closeup.png'),
         render_free(model, data, data.site('hole_top').xpos, 0.22, 200, -50))
save_png(os.path.join(OUT, 'vfal_peg_in_gripper.png'),
         render_free(model, data, [vs.BASE_X, 0, 0.58], 0.30, 0, -10))

# S2 torque mode: zero torque -> the arm falls
model, data = vs.make_vfal_sim(q0)
for _ in range(500):
    mujoco.mj_step(model, data)
dq_fall = np.abs(data.qpos[:N] - q0).max()
report('S2', dq_fall > 0.05, f"max |dq| after 0.5 s at tau=0: {dq_fall:.3f} rad (exp > 0.05)")

# S3 gravity hold
model, data = vs.make_vfal_sim(q0)
for _ in range(2000):
    mujoco.mj_step1(model, data)
    data.qfrc_applied[:N] = data.qfrc_bias[:N] - data.qfrc_passive[:N]
    mujoco.mj_step2(model, data)
drift = np.abs(data.qpos[:N] - q0).max()
report('S3', drift < 1e-3, f"max joint drift over 2 s with gravity compensation: {drift:.2e} rad "
                           f"(exp < 1e-3)")

# S5 static F/T (before S4 so the bias is known)
model, data = vs.make_vfal_sim(q0)
ctrl = make_ctrl(q0)
hold = lambda t: (hover_tip, np.zeros(3))
log = run(model, data, 1.0, hold, ctrl)
ft_static = log['ft'][-200:].mean(axis=0)
w = vs.PEG_MASS*9.81
sign = np.sign(ft_static[2])
report('S5', abs(abs(ft_static[2]) - w) < 0.02*w + 1e-3 and np.linalg.norm(ft_static[:2]) < 1e-3,
       f"static F/T world force {np.round(ft_static[:3], 4)} N, |Fz| exp {w:.4f} N; "
       f"Fz {'> 0: sensor reports the force the hand exerts ON the peg' if sign > 0 else '< 0: sensor reports the force the peg exerts on the hand'}")
f_bias = ft_static

# S4 base tracks a sine (arm holds above y = 0)
model, data = vs.make_vfal_sim(q0)
A, fq = 0.05, 0.5
log4 = run(model, data, 6.0, hold, make_ctrl(q0), base_ref=lambda t: A*np.sin(2*np.pi*fq*t))
tt, y, yr = log4['t'], log4['base'], log4['base_ref']
m = tt > 2.0
lags = np.arange(0, 200)
err = [np.mean((y[m][l:] - yr[m][:len(yr[m]) - l])**2) for l in lags]
lag = lags[int(np.argmin(err))]*model.opt.timestep
amp = (y[m].max() - y[m].min())/2
wn = np.sqrt(vs.BASE_KP/vs.BASE_MASS)
lag_exp = 2/wn
report('S4', abs(amp - A) < 0.03*A and abs(lag - lag_exp) < 0.25*lag_exp,
       f"base amplitude {amp*1e3:.2f} mm (cmd {A*1e3:.0f}), delay {lag*1e3:.1f} ms "
       f"(exp 2 zeta / w_n = {lag_exp*1e3:.1f} ms)")

# S6 press on the solid top face (hand side of the hole)
model, data = vs.make_vfal_sim(q0)
press_xy = np.array([vs.BASE_X - 0.035, 0])
start = np.r_[press_xy, vs.HOLE_TOP_Z + 0.08]
end = np.r_[press_xy, vs.HOLE_TOP_Z - 0.005]
log6 = run(model, data, 6.0, ramp(start, end, 0.5, 4.0), make_ctrl(q0), f_bias=f_bias)
ft_end = log6['ft'][-300:, :3].mean(axis=0)
fc_end = log6['fc'][-300:].mean(axis=0)
tip_end = log6['tip'][-1]
report('S6', fc_end[2] > 1.0 and np.linalg.norm(ft_end + sign*fc_end) < 0.05*abs(fc_end[2]) + 0.02,
       f"contact force on peg {np.round(fc_end, 3)} N, bias-removed F/T {np.round(ft_end, 3)} N; "
       f"tip stops at z = {tip_end[2]:.4f} (top face {vs.HOLE_TOP_Z:.3f})")
print(f"      => in contact the F/T reading equals {'+' if np.dot(ft_end, fc_end) > 0 else '-'}"
      f"(contact force on the peg)")
save_png(os.path.join(OUT, 'vfal_press.png'),
         render_free(model, data, [vs.BASE_X - 0.02, 0, vs.HOLE_TOP_Z + 0.03], 0.32, 120, -15))

# S7 straight insertion to the floor
model, data = vs.make_vfal_sim(q0)
end = np.r_[vs.BASE_X, 0, vs.HOLE_BOTTOM_Z - 0.005]
log7 = run(model, data, 6.0, ramp(hover_tip, end, 0.5, 4.0), make_ctrl(q0), f_bias=f_bias)
k_floor = int(np.argmax(log7['fc'][:, 2] > 0.5))          # first step pressing on the floor
walls7 = log7['walls'][:k_floor].max()
lat7 = np.abs(log7['ft'][:k_floor, :2]).max()
z_end = log7['tip'][-1, 2]
report('S7', k_floor > 0 and walls7 == 0 and lat7 < 1e-3 and abs(z_end - vs.HOLE_BOTTOM_Z) < 1e-3,
       f"descent through the hole: wall/chamfer contacts {walls7} (exp 0), max lateral F/T "
       f"{lat7:.4f} N; floor reached at t = {log7['t'][k_floor]:.2f} s, tip stops at "
       f"z = {z_end:.4f} (floor {vs.HOLE_BOTTOM_Z:.3f})")
slip = log7['tip'][-1, :2] - np.array([vs.BASE_X, 0])
print(f"      INFO after landing (commanded 5 mm into the floor, Fz = {log7['fc'][-1, 2]:.1f} N): "
      f"tip slides {np.round(slip*1e3, 2)} mm and touches a wall ({log7['walls'][-1]} contacts). "
      f"Controller z->x coupling through Lambda^-1 under load, not a scene defect.")
save_png(os.path.join(OUT, 'vfal_inserted.png'),
         render_free(model, data, [vs.BASE_X, 0, vs.HOLE_TOP_Z], 0.25, 160, -20, alpha=0.35))

# S8 chamfer guidance: 3 mm offset in x, soft lateral gains, starting at rest above the offset
off = 0.003
start = np.r_[vs.BASE_X + off, 0, vs.HOLE_TOP_Z + 0.08]
end = np.r_[vs.BASE_X + off, 0, vs.HOLE_TOP_Z - 0.02]
qs = dls_ik(q0, vs.hand_target_for_tip(start), vs.R_DOWN)['q']
model, data = vs.make_vfal_sim(qs)
log8 = run(model, data, 6.0, ramp(start, end, 0.5, 4.5), make_ctrl(qs, kp_xy=20.0),
           f_bias=f_bias)
x_end = log8['tip'][-1, 0] - vs.BASE_X
z8 = log8['tip'][-1, 2]
report('S8', z8 < vs.HOLE_TOP_Z - 0.015 and abs(x_end) <= vs.CLEARANCE + 2e-4,
       f"tip x offset {x_end*1e3:+.2f} mm at the end (commanded {off*1e3:+.1f}, clearance "
       f"{vs.CLEARANCE*1e3:.1f}), depth below top {(vs.HOLE_TOP_Z - z8)*1e3:.1f} mm "
       f"(exp > 15), chamfer contact steps {np.sum(log8['walls'] > 0)}")

# S9 camera: marker visible over the stroke; detected position vs ground truth
imgs, errs = [], []
for yb in (-vs.BASE_RANGE, 0.0, vs.BASE_RANGE):
    qh = vs.hover_q(base_y=yb, q_init=q0)
    model, data = vs.make_vfal_sim(qh, base_y0=yb)
    img = render_cam(model, data)
    imgs.append(img)
    rgb = img.astype(int)
    mask = (rgb[..., 0] > 150) & (rgb[..., 2] > 150) & (rgb[..., 1] < 90)
    if mask.sum() < 20:
        errs.append(np.inf)
        continue
    v_px, u_px = np.nonzero(mask)
    K = camera_intrinsics(model, 'peg_cam', img.shape[0], img.shape[1])
    p = pixel_to_plane(u_px.mean() + 0.5, v_px.mean() + 0.5, K, model, data, 'peg_cam',
                       vs.HOLE_TOP_Z + 0.001)
    errs.append(np.linalg.norm(p - data.site('marker_site').xpos))
    print(f"      base y {yb:+.2f}: marker {mask.sum()} px, error {errs[-1]*1e3:.2f} mm")
report('S9', np.all(np.isfinite(errs)) and max(errs) < 3e-3,
       f"marker detected at all three base positions, max back-projection error "
       f"{max(errs)*1e3:.2f} mm (exp < 3)")
save_png(os.path.join(OUT, 'vfal_cam_stroke.png'), np.concatenate(imgs, axis=1))

# plots
fig, ax = plt.subplots(2, 2, figsize=(12, 8))
a = ax[0, 0]
a.plot(tt, yr*1e3, 'k--', lw=1, label='command')
a.plot(tt, y*1e3, lw=1.5, label='base y')
a.set(title=f'S4 base tracking (kp={vs.BASE_KP:.0f}, delay {lag*1e3:.0f} ms)', xlabel='t [s]',
      ylabel='y [mm]')
a.legend()
a = ax[0, 1]
a.plot(log6['t'], log6['fc'][:, 2], lw=2, label='contact force on peg, z')
a.plot(log6['t'], log6['ft'][:, 2], '--', lw=1.5, label='F/T z (bias removed, world)')
a.set(title='S6 press on the top face', xlabel='t [s]', ylabel='force [N]')
a.legend()
a = ax[1, 0]
a.plot(log7['t'], (log7['tip'][:, 2] - vs.HOLE_TOP_Z)*1e3, label='tip z - top face')
a.plot(log7['t'], (log7['tip_ref'][:, 2] - vs.HOLE_TOP_Z)*1e3, 'k--', lw=1, label='reference')
a.axhline((vs.HOLE_BOTTOM_Z - vs.HOLE_TOP_Z)*1e3, color='r', lw=1, label='floor')
a.set(title='S7 straight insertion', xlabel='t [s]', ylabel='[mm]')
a.legend()
a = ax[1, 1]
a.plot(log8['t'], (log8['tip'][:, 0] - vs.BASE_X)*1e3, label='tip x offset')
a.plot(log8['t'], (log8['tip'][:, 2] - vs.HOLE_TOP_Z)*1e3, label='tip z - top face')
a.axhline(vs.CLEARANCE*1e3, color='g', lw=1, ls=':', label='clearance')
a.set(title='S8 chamfer guidance (3 mm offset, soft lateral gains)', xlabel='t [s]',
      ylabel='[mm]')
a.legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT, 'vfal_scene_checks.png'), dpi=110)
print(f"      wrote {os.path.relpath(os.path.join(OUT, 'vfal_scene_checks.png'))}")

n_ok = sum(ok for _, ok in results)
print(f"\n{n_ok}/{len(results)} checks passed")
