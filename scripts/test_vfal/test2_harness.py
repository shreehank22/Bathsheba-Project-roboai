"""
VFAL step 1f: verify the closed-loop harness (envs/vfal_harness.py).

  H1  clocks: outer_fn called at 125 Hz, camera at 20 Hz, every vision message released exactly
      `latency` after capture and never earlier
  H2  base trajectories: each profile commanded and followed (servo delay ~44 ms)
  H3  F/T compensation: at rest the contact wrench reads ~0 (peg weight removed)
  H4  vision, base still: hole estimate error ~2 mm
  H5  vision, base moving: estimate accurate w.r.t. the true pose at capture time t0, but lags the
      pose at release time by ~ v * latency (this is what the Kalman filter must undo)
  H6  cheat run (true hole pose + velocity): peg tip follows the moving hole closely
  H7  naive vision run (latest estimate, zero velocity): error ~ v * (latency + cam_dt/2 + ...)
      INFO, the baseline the approach stage has to beat
  H8  cost: wall time per simulated second

Images and plots go to assets/vfal/.
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
os.environ.setdefault('MUJOCO_GL', 'egl')

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from envs import vfal_scene as vs
from envs import vfal_harness as vh

OUT = os.path.join(os.path.dirname(__file__), '..', '..', 'assets', 'vfal')
os.makedirs(OUT, exist_ok=True)
results = []
HOVER = 0.08
LAT = 0.10
SPEED = 0.05                       # m/s base speed for the moving tests


def report(tag, ok, msg):
    ok = None if ok is None else bool(ok)
    results.append((tag, ok))
    print(f"[{'PASS' if ok else ('INFO' if ok is None else 'FAIL')}] {tag}: {msg}")


def hold_outer(p):
    return lambda obs: (p, np.zeros(3), {})


def cheat_outer(obs):
    tr = obs['truth']
    return tr['hole'] + [0, 0, HOVER], tr['hole_vel'], {}


class NaiveVision:
    """Hover over the latest released estimate, zero velocity."""
    def __init__(self, p0):
        self.p = np.array(p0, dtype=float)

    def __call__(self, obs):
        for m in obs['vision']:
            if m['p'] is not None:
                self.p = m['p'].copy()
        return self.p + [0, 0, HOVER], np.zeros(3), {}


q0 = vs.hover_q(height=HOVER)
hover_tip = np.array([vs.BASE_X, 0, vs.HOLE_TOP_Z + HOVER])
SNAP = dict(lookat=[vs.BASE_X, 0, vs.HOLE_TOP_Z + 0.04], distance=0.40, azimuth=180,
            elevation=-12)

# H1 + H3 + H4: base still at y = 0.10 (arm hovers at y = 0, so the marker is off-centre)
log = vh.run_vfal(hold_outer(hover_tip), 2.0, q0, vh.base_still(0.10), latency=LAT)
dt_out = np.diff(log['outer_t'])
t0 = np.array([m['t0'] for m in log['msgs']])
tr = np.array([m['t_release'] for m in log['msgs']])
first_seen = np.array([log['outer_t'][np.searchsorted(log['outer_t'], x - 1e-12)] for x in tr])
ok1 = (np.allclose(dt_out, 0.008) and np.allclose(np.diff(t0), 0.05) and np.allclose(tr - t0, LAT)
       and np.all(first_seen >= tr - 1e-12) and np.all(first_seen - tr < 0.008 + 1e-12))
report('H1', ok1, f"outer calls {log['n_calls']} in 2 s (exp 250), camera frames "
                  f"{len(t0) + len(log['pending'])} (exp 40), release - capture = "
                  f"{(tr - t0).min():.3f}..{(tr - t0).max():.3f} s (exp {LAT}), delivered within "
                  f"{(first_seen - tr).max()*1e3:.1f} ms of release (exp < 8)")
ft_rest = np.abs(log['outer_ft'][10:]).max()
report('H3', ft_rest < 1e-3, f"max |contact wrench| at rest {ft_rest:.2e} (exp < 1e-3)")
err_still = np.array([np.linalg.norm(m['p'] - m['true']) for m in log['msgs']])
report('H4', err_still.max() < 3e-3, f"static estimate error {err_still.mean()*1e3:.2f} mm mean, "
                                     f"{err_still.max()*1e3:.2f} mm max (exp < 3)")

# H2: base profiles (arm holding)
profiles = {
    'still': vh.base_still(0.05),
    'constant 50 mm/s': vh.base_const_velocity(SPEED, -0.10, t_start=0.5),
    'back-and-forth 50 mm/s': vh.base_back_and_forth(0.08, SPEED, t_start=0.5),
    'sine 60 mm, 0.4 Hz': vh.base_sine(0.06, 0.4, t_start=0.5),
    'shift +50 -> -80 mm/s': vh.base_shift(SPEED, 2.0, -0.08, y0=-0.05, t_start=0.5),
}
prof_logs = {}
worst = 0.0
for name, f in profiles.items():
    lg = vh.run_vfal(hold_outer(hover_tip), 5.0, q0, f, latency=LAT)
    prof_logs[name] = lg
    m = lg['t'] > 1.0
    d = lg['base'][m] - np.interp(lg['t'][m] - 0.0447, lg['t'], lg['base_cmd'])
    worst = max(worst, np.abs(d).max())
report('H2', worst < 2e-3, f"5 profiles; max |base - command delayed by 2 zeta/w_n| = "
                           f"{worst*1e3:.2f} mm (exp < 2)")

# H5 + H6 + H7: back-and-forth at 50 mm/s
traj = vh.base_back_and_forth(0.08, SPEED, t_start=0.5)
T_MOVE = 8.0
cheat = vh.run_vfal(cheat_outer, T_MOVE, q0, traj, latency=LAT,
                    snap_times=(1.5, 3.0, 4.5, 6.0), snap_cam=SNAP,
                    cam_frames_at=(1.5, 3.0))
naive = vh.run_vfal(NaiveVision(hover_tip - [0, 0, HOVER]), T_MOVE, q0, traj, latency=LAT,
                    snap_times=(1.5, 3.0, 4.5, 6.0), snap_cam=SNAP)

msgs = [m for m in cheat['msgs'] if m['t0'] > 1.0 and m['p'] is not None]
e_t0 = np.array([np.linalg.norm(m['p'][:2] - m['true'][:2]) for m in msgs])
hole_at_rel = np.array([np.interp(m['t_release'], cheat['t'], cheat['hole'][:, 1]) for m in msgs])
e_rel = np.abs(np.array([m['p'][1] for m in msgs]) - hole_at_rel)
report('H5', e_t0.mean() < 3e-3 and abs(np.median(e_rel) - SPEED*LAT) < 0.3*SPEED*LAT,
       f"moving base: error vs pose at capture {e_t0.mean()*1e3:.2f} mm mean; vs pose at release "
       f"{np.median(e_rel)*1e3:.2f} mm median (exp v*L = {SPEED*LAT*1e3:.1f} mm)")

def lateral_err(lg, t_from=1.5):
    m = lg['t'] > t_from
    return np.linalg.norm(lg['tip'][m, :2] - lg['hole'][m, :2], axis=1)

W_IN = 20.0                        # inner loop: Kp = 400 -> w = 20 rad/s, critically damped
ec = lateral_err(cheat)
peak_exp = 2*SPEED/(np.e*W_IN)     # velocity step dv = 2v at a reversal: peak error dv/(e w)
report('H6', ec.mean() < 0.2e-3 and ec.max() < 1.15*peak_exp,
       f"cheat tracking: lateral tip-hole error {ec.mean()*1e3:.3f} mm mean, {ec.max()*1e3:.2f} mm "
       f"max at the reversals (exp dv/(e w) = {peak_exp*1e3:.2f} mm for dv = {2*SPEED*1e3:.0f} mm/s)")
en = lateral_err(naive)
m_mid = (naive['t'] > 1.5)
# lag budget on a ramp: latency + half a camera period (staircase) + half an outer period (ZOH)
# + the inner loop's ramp-following error with zero velocity feedforward, 2 zeta / w
lag_budget = LAT + 0.05/2 + 0.008/2 + 2/W_IN
exp_naive = SPEED*lag_budget
tol_mouth = (vs.HOLE_HALF + vs.CHAMFER - vs.PEG_HALF)
report('H7', abs(en.mean() - exp_naive) < 0.15*exp_naive,
       f"naive vision: lateral error {en.mean()*1e3:.2f} mm mean, {en.max()*1e3:.2f} mm max "
       f"(exp v*(L + cam/2 + Ts/2 + 2/w) = {exp_naive*1e3:.1f} mm); chamfer capture range is "
       f"+-{tol_mouth*1e3:.0f} mm, so naive vision would miss the hole")
rate = cheat['wall_time']/T_MOVE
report('H8', rate < 30, f"{rate:.2f} s wall per simulated second (incl. 20 Hz rendering)")

# ----------------------------------------------------------------------------------- figures
# 1) clocks and vision timing
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
a = ax[0]
seg = (log['t'] >= 0.0) & (log['t'] <= 0.4)
a.vlines(log['outer_t'][log['outer_t'] <= 0.4], 0, 1, color='C0', lw=0.6, label='outer 125 Hz')
a.vlines(t0[t0 <= 0.4], 1.2, 2.2, color='C1', lw=2, label='capture t0 (20 Hz)')
a.vlines(tr[tr <= 0.4], 2.4, 3.4, color='C2', lw=2, label=f't0 + L (L = {LAT*1e3:.0f} ms)')
for a0, r0 in zip(t0, tr):
    if r0 <= 0.4:
        a.annotate('', xy=(r0, 2.4), xytext=(a0, 2.2), arrowprops=dict(arrowstyle='->', lw=0.8))
a.set(title='H1 clocks: outer loop, camera capture and release', xlabel='t [s]', yticks=[])
a.legend(loc='upper right', fontsize=8)
a = ax[1]
tt = cheat['t']
a.plot(tt, cheat['hole'][:, 1]*1e3, 'k', lw=1.5, label='true hole y')
a.step([m['t_release'] for m in cheat['msgs'] if m['p'] is not None],
       [m['p'][1]*1e3 for m in cheat['msgs'] if m['p'] is not None], where='post', color='C3',
       lw=1.2, label='released estimate (step at t0 + L)')
a.plot([m['t0'] for m in cheat['msgs'] if m['p'] is not None],
       [m['p'][1]*1e3 for m in cheat['msgs'] if m['p'] is not None], '.', color='C0', ms=4,
       label='estimate plotted at capture t0')
a.set(xlim=(1.0, 5.0), title='H5 vision on a moving base: accurate at t0, late by L',
      xlabel='t [s]', ylabel='y [mm]')
a.legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(OUT, 'vfal_harness_timing.png'), dpi=110)
plt.close(fig)

# 2) base profiles
fig, ax = plt.subplots(1, 1, figsize=(9, 4))
for name, lg in prof_logs.items():
    ax.plot(lg['t'], lg['base']*1e3, lw=1.5, label=name)
    ax.plot(lg['t'], lg['base_cmd']*1e3, 'k:', lw=0.7)
ax.set(title='H2 base trajectories (dotted: command)', xlabel='t [s]', ylabel='base y [mm]')
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(OUT, 'vfal_harness_base_profiles.png'), dpi=110)
plt.close(fig)

# 3) cheat vs naive tracking
fig, ax = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True)
for lg, name, c in ((cheat, 'cheat (true pose + velocity)', 'C2'), (naive, 'naive vision', 'C3')):
    ax[0].plot(lg['t'], lg['tip'][:, 1]*1e3, color=c, lw=1.4, label=f'tip y, {name}')
    m = lg['t'] > 0
    ax[1].plot(lg['t'], np.linalg.norm(lg['tip'][:, :2] - lg['hole'][:, :2], axis=1)*1e3, color=c,
               lw=1.2, label=name)
ax[0].plot(cheat['t'], cheat['hole'][:, 1]*1e3, 'k--', lw=1, label='hole y')
ax[0].set(ylabel='y [mm]', title='H6/H7 hovering over a hole moving back and forth at 50 mm/s')
ax[0].legend(fontsize=8)
tol = (vs.HOLE_HALF + vs.CHAMFER - vs.PEG_HALF)*1e3
ax[1].axhline(tol, color='k', ls=':', lw=1, label=f'chamfer capture range {tol:.0f} mm')
ax[1].set(xlabel='t [s]', ylabel='|tip - hole| xy [mm]')
ax[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(OUT, 'vfal_harness_tracking.png'), dpi=110)
plt.close(fig)

# 4) camera frames with the detection drawn in
fig, ax = plt.subplots(1, len(cheat['cam_frames']), figsize=(13, 5))
for a, fr in zip(np.atleast_1d(ax), cheat['cam_frames']):
    a.imshow(fr['rgb'])
    if fr['uv'] is not None:
        a.plot(*fr['uv'], 'c+', ms=18, mew=2)
    err = np.linalg.norm(fr['p'] - fr['true'])*1e3 if fr['p'] is not None else np.nan
    a.set(title=f"peg_cam t0 = {fr['t']:.2f} s: marker centroid (+), estimate error {err:.1f} mm")
    a.axis('off')
fig.tight_layout()
fig.savefig(os.path.join(OUT, 'vfal_harness_camera.png'), dpi=110)
plt.close(fig)

# 5) filmstrips (free camera)
for lg, name in ((cheat, 'cheat'), (naive, 'naive')):
    imgs = [s['rgb'] for s in lg['snaps']]
    fig, ax = plt.subplots(1, len(imgs), figsize=(4*len(imgs), 3.4))
    for a, s in zip(ax, lg['snaps']):
        k = int(round(s['t']/lg['sim_dt']))
        e = np.linalg.norm(lg['tip'][k, :2] - lg['hole'][k, :2])*1e3
        a.imshow(s['rgb'])
        a.set_title(f"t = {s['t']:.1f} s, |tip - hole| = {e:.1f} mm", fontsize=10)
        a.axis('off')
    fig.suptitle(f'{name}: hovering {HOVER*1e3:.0f} mm above the moving hole', fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f'vfal_harness_filmstrip_{name}.png'), dpi=100)
    plt.close(fig)

for f in ('timing', 'base_profiles', 'tracking', 'camera', 'filmstrip_cheat', 'filmstrip_naive'):
    print(f"      wrote assets/vfal/vfal_harness_{f}.png")
n_ok = sum(ok is True for _, ok in results)
n_chk = sum(ok is not None for _, ok in results)
print(f"\n{n_ok}/{n_chk} checks passed")
