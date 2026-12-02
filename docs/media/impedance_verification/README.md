# Media: impedance-controller verification scenarios

These videos, stills and plots come from the verification suites:
- [`test11_impedance_verification.py`](../../../scripts/test_control_planning/test11_impedance_verification.py): the original controller, which shapes the task with the full Λ.
- [`test12_decoupled_verification.py`](../../../scripts/test_control_planning/test12_decoupled_verification.py): the decoupled controller, `CS_Impedance_Controller(..., decoupled=True)`, which shapes the task with a block-diagonal Λ.

Every push scenario uses an applied force of **50 N**.

**Settings:**
- Franka Panda from MuJoCo Menagerie, MuJoCo 3.13.0.
- Sim dt is 1 ms. The controller updates every 10 ms (Ts = 10 ms) and holds its torque in between. The exception is D300-1ms, which updates every 1 ms.
- Kp = 100, Dp = 20 (critical damping) unless a scenario says otherwise, null-space Kn = 10.
- Kr = 200 for full Λ and Kr = 1000 for decoupled Λ.
- Torque is clipped to the Panda limits.

## Regenerate

```bash
conda activate ~/miniconda3/envs/roboai     # the env that matches requirements.txt
MUJOCO_GL=egl python docs/media/impedance_verification/make_media.py .
```

This takes about 2 minutes with EGL. It deletes and rewrites every `.mp4`, `.gif` and `.png` in this folder, plus the `.run_log_*.txt` files. Those files hold the suite's own prediction-vs-result table for each controller at 50 N.

**How the media is produced.** This follows the same method as [`../impedance_pick_place/`](../impedance_pick_place/README.md). The generator calls the suite functions without editing them (`scenario_a`, `scenario_b`, `high_damping`, `scenario_push`, `unit_checks`, `torque_limits`). It changes only the following, in memory:
- **Force:** `F_EXT`, `F_SIDE` and `F_FRONT` are set to 50 N (down, +y and +x). The suite defaults are 10 N and 40 N.
- **Joint-angle recording:** `mujoco.mj_step1` is wrapped to record `qpos` at every physics step. The step itself is unchanged.
- **Controller choice:** `DECOUPLED` and `KR` are switched for the decoupled runs, as test12 does.

Frames are rendered afterwards from the recorded `qpos`, at 50 Hz, on a separate model with a larger offscreen buffer. Rendering therefore never touches the simulation. Numbers in captions and plots come from the run logs and the suite's own prediction rows. Caption, video-encoding and plot-style helpers are reused from [`../impedance_pick_place/make_media.py`](../impedance_pick_place/make_media.py).

**What the overlays mean:**
- **Green sphere and trail:** where the flange is commanded to be.
- **Blue trail:** where the flange actually went.
- **Yellow arrow:** the applied force, or the wall's push in B.
- **Grey slab:** the virtual wall in B.
- **Axes at the flange:** white is the commanded orientation and coloured is the actual hand (x red, y green, z blue). The angle between them is the tilt, `|e_r|`.
- **Bottom-left chart:** `|p − p_d|` over time, with a moving time cursor.

## Videos

| File | Length | Size | What it shows |
|---|---|---|---|
| `scenario_A.mp4` | 6.0 s, 1280×720, 50 fps | 0.39 MB | A 50 N downward push from 1 s, with light damping (Dp = 5, ζ = 0.25). The hand drops to 147.7 mm (z) at 1.31 s, bounces, and settles at 103.7 mm (z), or 106.8 mm in total. The hand tilts 140 mrad. |
| `scenario_B.mp4` | 13.0 s, 1280×720, 50 fps | 0.94 MB | The target moves 2 cm past a 1000 N/m virtual wall. The arm stops 6.016 mm in, at 6.016 N (6.018 predicted), backs out, then tracks a 4 cm circle at 3.656 mm RMSE (3.679 predicted). B has no applied force. |
| `scenario_S.mp4` | 9.0 s, 1280×720, 50 fps | 0.42 MB | A 50 N sideways push (+y) from 1 s to 5 s. The hand moves 114 mm and tilts 141 mrad, then returns to target after release (0.000 mm). |
| `scenario_F.mp4` | 9.0 s, 1280×720, 50 fps | 0.41 MB | A 50 N forward pull (+x) from 1 s to 5 s. The hand moves about 63 mm and tilts 126 mrad, then returns to target after release (0.000 mm). |
| `scenario_D300-10ms.mp4` | 6.0 s, 1280×720, 50 fps | 0.65 MB | Dp = 300 at Ts = 10 ms, predicted unstable (Ts·D ≈ 3). The arm starts shaking at about 0.4 s, before the push, saturates torque in 93.2% of samples and drifts to 219 mm. |
| `scenario_D300-1ms.mp4` | 20.0 s, 1280×720, 50 fps | 1.00 MB | Same gains at Ts = 1 ms, predicted stable (Ts·D ≈ 0.3). A smooth, slow approach with a time constant of about D/K = 3 s, reaching 106.6 mm at 20 s, with no saturation. |
| `compare_orientation_A.mp4` | 6.0 s, 1280×720, 50 fps | 0.72 MB | A side by side, full Λ on the left and decoupled Λ on the right. Settled tilt: 140 mrad against 0.017 mrad. |
| `compare_orientation_S.mp4` | 9.0 s, 1280×720, 50 fps | 0.80 MB | S side by side. Settled tilt: 141 mrad against 0.003 mrad. The decoupled peak is 12 mrad, reached only while the force is changing. |
| `compare_orientation_F.mp4` | 9.0 s, 1280×720, 50 fps | 0.72 MB | F side by side. Settled tilt: 126 mrad against 0.012 mrad. The decoupled peak is 12.5 mrad. |
| `compare_sample_rate_D300.mp4` | 6.0 s, 1280×720, 50 fps | 0.84 MB | Dp = 300 with Ts = 10 ms on the left and 1 ms on the right. The gains are identical; only the controller period differs. |
| `scenario_A.gif` | 3.4 s, 600 px, 12 fps | 0.57 MB | The push and the bounce, trimmed from `scenario_A.mp4`. |
| `scenario_B.gif` | 9.0 s, 600 px, 12 fps | 1.29 MB | Wall contact, retreat, and the start of the circle. |
| `scenario_S.gif` | 6.0 s, 600 px, 12 fps | 0.68 MB | Push, hold and release. |
| `scenario_F.gif` | 6.0 s, 600 px, 12 fps | 0.71 MB | Pull, hold and release. |
| `compare_sample_rate_D300.gif` | 6.0 s, 600 px, 12 fps | 1.75 MB | The whole 10 ms vs 1 ms comparison. |
| `compare_orientation_S.gif` | 6.0 s, 600 px, 12 fps | 1.35 MB | The orientation comparison for S. |

## Stills

| File | What it shows |
|---|---|
| `hero_sideways_push.png` | 1920×1080. Scenario S at t = 4.00 s with the 50 N push held: the hand is 114 mm from its target. |
| `filmstrip_scenarios.png` | Six tiles, one per scenario, with the same view: A at the peak of the bounce (1.32 s), B pressed into the wall (4.00 s), S with the push held (4.00 s), F with the pull held (4.00 s), D300-10ms unstable at 6.00 s, and D300-1ms settled at 20.00 s. |
| `orientation_full_vs_decoupled.png` | A close-up of the hand in S at t = 4 s. Full Λ: the white commanded axes split from the coloured actual axes (tilt 140.5 mrad). Decoupled Λ: they coincide (0.0 mrad). The hand is 114.0 and 115.1 mm off target respectively. |

## Plots

| File | Key numbers |
|---|---|
| `plot_A_push_down.png` | MuJoCo against the linear model and the home-pose prediction. Peak −147.7 mm at 1.31 s, settled at −103.7 mm (z), 42% overshoot. The linear model predicted 40.4% overshoot and a 0.323 s peak time; MuJoCo gave 42.5% and 0.315 s. The home-pose steady-state prediction is −109.2 mm: see anomaly 1. |
| `plot_B_wall_contact.png` | Top: penetration and wall force, which lie on top of each other because 1 mm = 1 N. 6.02 mm and 6.02 N, predicted 6.018. Bottom: tracking error, a 14 mm plateau while the wall blocks the arm, then the circle at 3.66 mm RMSE (3.68 predicted). |
| `plot_S_sideways_push.png` | Top: x, y and z displacement (y 113 mm, x −14 mm, z +3 mm while held). Bottom: tilt for both controllers (full Λ 141 mrad; decoupled peaks at 12 mrad and settles at about 0). |
| `plot_F_forward_pull.png` | The same layout for the forward pull: x 61 mm, z 17.5 mm while held. Full Λ tilts 126 mrad; decoupled peaks at 12.5 mrad and settles at about 0. |
| `plot_D300_sample_rate.png` | Ts = 10 ms diverges to 219 mm with torque saturated 93% of the time. Ts = 1 ms rises smoothly to 106.6 mm with no saturation. Both have the same gains. |
| `plot_orientation_full_vs_decoupled.png` | Tilt for A, S and F with both controllers. Full Λ settles at 126–141 mrad; decoupled Λ settles at ≤ 0.02 mrad, with a peak of 26 mrad during A's bounce. |
| `plot_torque_headroom.png` | Peak torque per joint as a percentage of its limit. The worst is 67%, joint 4 in A. S stays at 38% or less (joint 5), F at 26% or less, and B at 31% or less. D300-10ms is left out because it saturates. |

## Suite results at 50 N

The run logs are `.run_log_full_lambda.txt` and `.run_log_decoupled.txt`.
- **Full Λ:** 22 of 25 pass/fail checks pass, plus 5 rows reported for information only.
- **Decoupled Λ:** 21 of 22 pass, plus 5 information rows.

Every failed row is the same kind of check: a home-pose prediction with a 3% tolerance (anomaly 1). Every exact check, evaluated where the arm settles, passes at 0.0043–0.0434%. At the suites' default forces (10–40 N), test11 passes 26/26 and test12 passes 30/30.

## Anomalies found while rendering

These are reported as found. Nothing was re-tuned.

1. **Four checks fail at 50 N, all of them home-pose predictions.**
   - A steady state is 9.8% off (full Λ) and 9.7% off (decoupled). The prediction is −109.2 mm in z; the measured values are −103.7 and −110.1 mm.
   - A's settled tilt under full Λ is 139 mrad against 161 mrad predicted.
   - D300-1ms deflection is 9.8% off.

   These checks predict the steady state once, at the home pose, with a 3% tolerance sized for the suites' 10–40 N forces. At 50 N the arm moves about 105–115 mm, so the arm's effective inertia Λ changes along the way. The same law evaluated at the configuration the arm actually settles in agrees to 0.006% (full Λ) and 0.035% (decoupled). The controller does what its law says; only the one-pose prediction drifts.
2. **The forward pull settles at different displacements for the two controllers, even though the home-pose prediction is identical (64.0 mm in x).** Full Λ settles at 60.8 mm and decoupled Λ at 67.1 mm. Each matches its own law where it settles (0.006% and 0.043%). The arms end in different poses, one tilted 126 mrad and the other level, and Λ differs between those poses.
3. **D300-10ms goes unstable on its own.** The error starts growing at about 0.4 s, before the push at 1 s. The controller alone is unstable at this period (Ts·λ = 3.0, discrete spectral radius 1.99); the push only adds to it.
4. **D300-1ms hasn't fully settled at 20 s.** It is still 0.25% short of its equilibrium. The slow mode has a time constant of about D/K = 3 s, so the last fraction of a millimetre takes a long time.
5. **The decoupled controller's tilt is largest in A (26 mrad).** In S and F it peaks at 12–12.5 mrad. A is lightly damped (Dp = 5), and its bounce keeps changing the arm's acceleration, which is what tilts the hand during a transient. The settled tilt is ≤ 0.02 mrad in every case.
6. **The decoupled controller moves A's heaviest load to the wrist.** The worst joint in decoupled A is joint 6, at 67% of its 12 N·m limit. With full Λ it's joint 4, at 67% of 87 N·m. Holding the orientation fixed makes the wrist resist the moment that full Λ lets the hand tilt away from.
7. **The two controllers use different `Kr`.** The comparisons use the two configurations the suites verify: full Λ with Kr = 200 and decoupled Λ with Kr = 1000. The difference in *settled* tilt comes from decoupling and would remain at equal Kr. The size of the *transient* tilt depends on Kr.
8. **Scenario B has no 50 N force.** Its force comes from contact and is set by geometry: the target is 20 mm past a 1000 N/m wall. So it is identical to the suite default.
9. **The wall pushes only on the flange point.** In the video, the gripper fingers visibly pass through the grey slab. That's a limit of the visual, not the physics.
10. **With EGL, MuJoCo prints `EGLError ... eglDestroyContext` tracebacks when the interpreter exits.** They're harmless, and every output file is written.

## Embed snippets

These paths are relative to the top-level `README.md`.

```markdown
![50 N sideways push under Cartesian impedance control](docs/media/impedance_verification/scenario_S.gif)

![Orientation held: full Λ vs decoupled Λ](docs/media/impedance_verification/compare_orientation_S.gif)

![Controller period decides stability](docs/media/impedance_verification/compare_sample_rate_D300.gif)

![Scenarios at their key moments](docs/media/impedance_verification/filmstrip_scenarios.png)

![Hand tilt: full Λ vs decoupled Λ](docs/media/impedance_verification/plot_orientation_full_vs_decoupled.png)
```

Link the videos rather than embedding them, because GitHub READMEs don't play `<video>` tags pointing at repo-relative MP4s:

```markdown
[Wall contact and circle tracking (MP4, 13 s)](docs/media/impedance_verification/scenario_B.mp4)
```
