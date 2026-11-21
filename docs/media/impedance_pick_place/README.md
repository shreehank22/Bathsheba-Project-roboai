# Media: camera-guided pick-and-place with Cartesian impedance control

These videos, stills and plots come from the unmodified [`scripts/run_impedance.py`](../../../scripts/run_impedance.py) running on its default settings: Kp = 1000 N/m, Kr = 100 N·m/rad, critical damping, null-space Kn = 20, passive-torque compensation, the scene from `assets/scene_pick.xml` and `envs/pick_scene.py`, and MuJoCo 3.13.0 with dt = 2 ms. The A/B plot also uses the unmodified [`scripts/run_pick_place.py`](../../../scripts/run_pick_place.py), the joint position-servo pipeline.

## Regenerate

```bash
conda activate roboai          # the env that matches requirements.txt
MUJOCO_GL=egl python docs/media/impedance_pick_place/make_media.py .
```

This takes about 70 s on a 16-core machine with EGL. It deletes and rewrites every `.mp4`, `.gif` and `.png` in this folder, plus the `.run_log_*.txt` files, which hold the scripts' own stdout.

**How the media is produced.** The generator runs the pipelines with `runpy` and doesn't edit them. It changes only the following:
- **Viewer:** `mujoco.viewer.launch_passive` is swapped for a headless stub that logs `qpos` at 50 Hz.
- **Camera windows:** the cv2 camera-window functions become no-ops.
- **Controller:** `compute_Torque` is wrapped to log its reference and errors. Its return value is unchanged.
- **Framebuffer:** the compiled model's offscreen buffer is enlarged. This affects rendering only, not physics.
- **Yaw-30 run only:** the cube's initial yaw is set to 30° in memory, through `model.qpos0`.

Frames are rendered afterwards from the logged states. Numbers in the captions come from the live controller object, the script's globals and the script's own printed log.

## Videos

| File | Length | Size | What it shows |
|---|---|---|---|
| `impedance_pick_place_full.mp4` | 18.0 s, 1280×720, 50 fps | 1.4 MB | The whole default-scene task: pre-grasp, wrist detection, descend, grasp, lift, carry, place, release, retreat. It has a wrist-camera inset and a live time and phase readout. Place error 0.23 mm. |
| `impedance_pick_place_yaw30.mp4` | 18.0 s, 1280×720, 50 fps | 1.5 MB | The same pipeline with the cube turned 30°. The wrist camera estimates the yaw as 30.0°, and the gripper turns to match it during the descent. Place error 1.36 mm. |
| `impedance_pick_place_grasp_carry.gif` | 5.8 s, 600 px, 12 fps | 0.95 MB | Trimmed from the full video: close, lift and carry to the patch. |
| `impedance_pick_place_yaw30_grasp.gif` | 4.6 s, 600 px, 12 fps | 0.63 MB | Trimmed from the yaw-30 video: wrist detection, the turning descent, close and the start of the lift. |

## Stills

| File | What it shows |
|---|---|
| `hero_impedance_pick_place.png` | 1920×1080. The arm carrying the cube toward the green patch, at t = 10.92 s. |
| `filmstrip_pick_place_phases.png` | Five tiles with the same crop: pre-grasp (3.50 s), grasp (7.42 s), lifted (9.52 s), descend to place (13.02 s), released (16.22 s). |
| `perception_fixed_and_wrist_cam.png` | Left: the `fixed_cam` startup frame with the script's red and green centroids. Right: the `wrist_cam` frame at the detection step (4.01 s), with the cube mask's minimum-area rectangle. Patch error 1.42 mm, wrist cube error 1.55 mm, yaw 0.0°. |
| `perception_wrist_cam_yaw30.png` | The same view for the 30° cube. The rectangle follows the rotated cube, and the estimated yaw is 30.0°. |

## Plots

| File | Key numbers |
|---|---|
| `plot_ee_tracking_error.png` | End-effector position error ‖e_p‖ for both runs, which lie on top of each other. It is about 0.1–0.2 mm during free moves, near 0 at rest, and peaks at 0.55 mm at 8.01 s (lift with the cube). |
| `plot_ee_height_commanded_vs_actual.png` | Commanded and actual end-effector height, and cube height, for the default scene. The commanded and actual curves can't be told apart at this scale. Sag is 0.05 mm at the grasp pose and 0.31 mm at the place pose. The cube is lifted 0.20 m and rests at 0.425 m after release. |
| `plot_sag_impedance_vs_position_servo.png` | Sag at the grasp and place-down poses. Impedance: 0.05 and 0.31 mm. Position servo: 4.56 and 6.82 mm. Place error: impedance 0.23 mm, servo 1.61 mm. |
| `plot_phase_timeline.png` | The phase sequence, with the task complete at 17.02 s. Phase durations are fixed in the script, so the yaw-30 run has identical timing. |

## Anomalies found while rendering

These are reported as found. Nothing was re-tuned.

1. **Patch-detection error differs from the docs.** This run gives 1.42 mm: the detected patch is at (0.54858, 0.14999) against the true (0.55, 0.15), a bias of −1.42 mm in x. The top-level README and `docs/error_budget.md` give 1.56 mm, or (−1.558, −0.007) mm, and describe it as a constant bias. Wrist-camera error (1.55 mm) and the sags (0.05 and 0.31 mm) match the docs exactly.
2. **Place errors are slightly off the documented values.** Impedance: 0.23 mm here, 0.22 mm in the docs. Position servo: 1.61 mm here, 1.53 mm in the docs.
3. **Position-servo sag is 4.56 mm and 6.82 mm here, against 5.0 mm and 5.5 mm in `docs/error_budget.md`.** The methods differ. Here, sag is `fk(q)` against the commanded z at the step the servo pipeline enters its `grasp` or `place` phase. The docs read the values from the script's 1 Hz log, which is rounded and taken at a different moment. The conclusion is the same: the servo sags millimetres, impedance a fraction of a millimetre.
4. **Closing the gripper disturbs the end effector.** At 6.51 s the tracking error jumps from about 0 to 0.25 mm (default) or 0.31 mm (yaw 30°). It then holds at about 0.15 mm, not returning to zero, until the lift starts. This looks like the grip force acting against the impedance spring. It doesn't affect the grasp: the cube is lifted 199.8 mm.
5. **The cube drops about 4 mm on release.** The place pose leaves a 3 mm clearance (`PLACE_CLEARANCE`). When the gripper opens at 14.02 s, the cube height dips briefly and settles at 0.425 m. You can see this as a small kink in the height plot.
6. **The yaw-30 place error is 1.36 mm, against 0.23 mm at yaw 0.** This is consistent with the yaw trend in `docs/error_budget.md` (15–30° bucket: mean 1.14 mm, max 1.42 mm). The cube also lands on the patch still turned 30°, because the pipeline doesn't straighten it before placing. This is expected behaviour, not a bug.
7. **Side effects of running the scripts headless.**
   - `run_pick_place.py` writes `/tmp/wrist_detect_live.png` as part of its normal behaviour.
   - With EGL, MuJoCo prints `EGLError ... eglDestroyContext` tracebacks when the interpreter exits. They're harmless and every output file is written.

## Embed snippets

These paths are relative to the top-level `README.md`.

```markdown
![Camera-guided pick-and-place under Cartesian impedance control](docs/media/impedance_pick_place/impedance_pick_place_grasp_carry.gif)

![Cube turned 30°: the wrist camera estimates the yaw and the gripper turns to match](docs/media/impedance_pick_place/impedance_pick_place_yaw30_grasp.gif)

![Pick-and-place phases](docs/media/impedance_pick_place/filmstrip_pick_place_phases.png)

![What the perception pipeline sees](docs/media/impedance_pick_place/perception_fixed_and_wrist_cam.png)

![End-effector tracking error](docs/media/impedance_pick_place/plot_ee_tracking_error.png)

![Sag: impedance vs position servo](docs/media/impedance_pick_place/plot_sag_impedance_vs_position_servo.png)
```

The full video is linked rather than embedded, because GitHub READMEs don't play `<video>` tags pointing at repo-relative MP4s:

```markdown
[Full run (MP4, 18 s)](docs/media/impedance_pick_place/impedance_pick_place_full.mp4)
```
