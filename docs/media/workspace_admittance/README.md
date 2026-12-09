# Media: workspace and admittance control

These videos and stills show the end-effector controllers on the simulated Franka Panda:
- [`control/workspace_controller.py`](../../../control/workspace_controller.py): workspace computed-torque control, verified by [`test13_workspace_verification.py`](../../../scripts/test_control_planning/test13_workspace_verification.py).
- [`control/admittance_controller.py`](../../../control/admittance_controller.py): admittance control with the workspace controller as the inner loop, verified by [`test14_admittance_verification.py`](../../../scripts/test_control_planning/test14_admittance_verification.py).

The scenarios are the ones in the live viewer, [`test15_interaction_viewer.py`](../../../scripts/test_control_planning/test15_interaction_viewer.py).

**Settings:**
- Franka Panda from MuJoCo Menagerie, MuJoCo 3.13.0, torque controlled (the position servos are disabled).
- Sim dt is 1 ms. The controller updates every 10 ms (Ts = 10 ms) and holds its torque in between. Torques are clipped to the Panda limits.
- **Workspace controller:** Kp = 100, Kd = 20 (ζ = 1, ω = 10 rad/s) for position and orientation, null-space posture Kn = 10, Dn = 2√Kn.
- **Admittance:** Md = 1, Dd = 20, Kd = 100 (ω = 10 rad/s, ζ = 1), integrated exactly with the acceleration held over Ts. The inner workspace loop uses Kp = 400, Kd = 40, and the measured force is cancelled unless a scenario says otherwise.
- **Forces:** some are larger than the test defaults, so the motion is visible on screen. W1 uses a 5 cm step (test13: 1 cm). SA and SA-nc use a 10 N push (test14: 2 N). NS uses 30 N (viewer default: 10 N). Everything scales linearly, so the numbers below are the test numbers multiplied by the same factor.

## Regenerate

```bash
conda activate ~/miniconda3/envs/roboai     # the env that matches requirements.txt
MUJOCO_GL=egl python docs/media/workspace_admittance/make_media.py .
```

This takes about 70 s with EGL. It deletes and rewrites every `.mp4`, `.gif` and `.png` in this folder. On exit, the EGL backend may print a context-cleanup traceback. It is harmless, because the files are already written.

**How the media is produced:**
- **Scenarios:** the generator calls `test15_interaction_viewer.build()` without changes. It returns the same controller callbacks the tests use.
- **Simulation:** it runs the same closed loop as `envs/interaction_scene.run`, logging every physics step.
- **Rendering:** frames are rendered afterwards from the logged `qpos`, at 50 Hz, on a separate model with a larger offscreen buffer. Rendering therefore never touches the simulation.
- **Shared helpers:** caption, encoding and strip-chart helpers are reused from [`../impedance_pick_place/make_media.py`](../impedance_pick_place/make_media.py) and [`../impedance_verification/make_media.py`](../impedance_verification/make_media.py).

**What the overlays mean:**
- **Green sphere and trail:** the desired position `p_d`.
- **Orange sphere and trail:** the admittance reference `p_c`, shown in the admittance scenarios only.
- **Blue sphere and trail:** where the hand actually went.
- **Purple trail:** the elbow (`link4`), in NS.
- **Red arrow:** the applied force, or the wall's push in SB. It points the way the force pushes.
- **Grey slab:** the wall in SB.
- **Offset:** the controlled point is the flange, which sits inside the hand. So the green, orange and blue markers are drawn a fixed 12 cm below the flange (22 cm in the W2 and SB views), joined to the flange by a thin white line. The offset is the same at every instant, so the shapes and distances are unchanged.
- **Bottom-left chart:** the scenario's key quantity over time, with a moving time cursor.

## Videos

| File | Length | Size | What it shows |
|---|---|---|---|
| `W1.mp4` | 3 s, 1280×720, 50 fps | 0.18 MB | A 5 cm step along +x. The motion is critically damped, with no overshoot, and the hand is on target (0.000 mm) at 3 s. The hand tilts 0.3 mrad at most. |
| `W2.mp4` | 10 s | 1.12 MB | The 5 cm circle, period 5 s, two laps, starting at rest on the circle. The start-up lag peaks at 2.14 mm, set by the 63 mm/s velocity mismatch at t = 0. The RMSE over 5–10 s is 0.043 mm. |
| `NS.mp4` | 9 s | 0.45 MB | The hand is held while the elbow is pushed with 30 N (+y), from 1 s to 5 s. The elbow swings 85 mm, resisted only by the null-space posture term. The hand moves 8.2 mm and tilts 91 mrad, matching $K_P^{-1}JM^{-1}J_e^\top f$, the part of the push the task sees. Both return to target after release. |
| `SA.mp4` | 10 s | 0.35 MB | Admittance, a 10 N push down from 2 s to 6 s, with force cancellation. The hand sags exactly 100.00 mm (F/Kd), stays on `p_c`, keeps tilt at 0.00 mrad once settled, and returns after release. |
| `SA-nc.mp4` | 10 s | 0.35 MB | The same push without force cancellation. The inner loop leaks the force, so the hand sags 105.45 mm, 5.45 mm below `p_c`, and tilts 15.5 mrad. That is five times test14's 2 N leak (1.096 mm, 3.18 mrad). |
| `SB.mp4` | 10 s | 1.41 MB | Admittance on the circle, with a 1000 N/m wall placed so the desired path goes 20 mm into it. The hand slides along the wall face. Peak penetration is 1.893 mm at 1.893 N, against 1.890 predicted by the quasi-steady formula that includes `Dd·u̇`. The hand rings briefly on entry and leaves the wall early because of the damping. The wall force is drawn at least 6 cm long so it stays visible. |

GIFs (600 px wide, 12 fps), cut from the videos for the main README:
- `W2.gif`: one lap.
- `NS.gif`: 0.5–7 s.
- `SA.gif`: 1.5–8 s.
- `SB.gif`: the first lap, with one wall contact.

## Stills

- `hero_wall.png` (1920×1080): SB at 1.2 s, the hand in contact with the wall.
- `filmstrip_scenarios.png`: all six scenarios at their key moments.

None of the runs saturated torque. The most heavily loaded joint reached 59% of its limit (joint 4, SA-nc at 10 N).

## Anomalies the renders revealed

- **The NS hand error is real.** In this view the elbow swings much more than the hand, but the hand is not fixed. The elbow push has a task-space part, which feedback alone has to reject. The physical task stiffness is Λ·Kp, and Λ is small for rotations of the light wrist, so most of the hand's error is a yaw (91 mrad at 30 N). This is the predicted behaviour, not a bug: the viewer prints the prediction before each force run.
- **The admittance "error" is intended.** In SA the hand is 100 mm from `p_d` by design. The tracking error that matters is |p − p_c|, which the captions show instead.
