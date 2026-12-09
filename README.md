# Bathsheba Project RoboAI

A robotics project focused on 7-DOF manipulator control, planning, and perception for compliant robotic manipulation. The repository includes custom kinematic and trajectory tooling, impedance controllers, environment setups, and perception utilities for robot interaction tasks.

![Camera-guided pick-and-place under Cartesian impedance control](docs/media/impedance_pick_place/impedance_pick_place_grasp_carry.gif)

*Camera-guided pick-and-place on a simulated Franka Panda under Cartesian impedance control (`scripts/run_impedance.py`). See [Pick-and-place demo](#pick-and-place-demo) for more.*

## Overview

- Custom kinematic stack for 7-DOF manipulators
- Verified inverse kinematics (IK) solvers
- Impedance control architectures for compliant manipulation
- Workspace (task-space computed-torque) control and admittance control, with prediction-based verification
- Perception pipeline for pose estimation and camera-based object detection
- Simulation and trajectory planning support for robotic tasks

## Repository structure

```text
Bathsheba-Project-roboai/
├── README.md
├── requirements.txt
├── assets/
│   ├── menagerie/
│   ├── mujoco_api_reference.txt
│   └── scene_pick.xml
├── control/
│   ├── __init__.py
│   ├── admittance_controller.py
│   ├── CS_impedance_controller.py
│   ├── grasp_check.py
│   ├── JS_impedance_controller.py
│   └── workspace_controller.py
├── docs/
│   ├── error_budget.md
│   └── media/
│       ├── impedance_pick_place/
│       ├── impedance_verification/
│       └── workspace_admittance/
├── envs/
│   ├── __init__.py
│   ├── interaction_scene.py
│   └── reach_env.py
├── perception/
│   ├── __init__.py
│   ├── camera_stream.py
│   ├── detector.py
│   └── pose_estimator.py
├── planning/
│   ├── __init__.py
│   ├── cartesian_trajectory.py
│   ├── circle_trajectory.py
│   ├── fk.py
│   ├── ik.py
│   └── trajectory.py
├── scripts/
│   ├── run_impedance.py
│   ├── run_pick_place.py
│   ├── test_control_planning/
│   │   ├── test_cartesian_trajectory.py
│   │   ├── test_circle.py
│   │   ├── test_trajectory.py
│   │   ├── test1_setpointtracking.py
│   │   ├── test2_dampingandsweep.py
│   │   ├── test3_orientationtracking.py
│   │   ├── test4_JSImpedance.py
│   │   ├── test7_nullspace_drift.py
│   │   ├── test8_pose_tracking.py
│   │   ├── test9_grasp_hold.py
│   │   ├── test11_impedance_verification.py
│   │   ├── test11_viewer.py
│   │   ├── test12_decoupled_verification.py
│   │   ├── test13_workspace_verification.py
│   │   ├── test14_admittance_verification.py
│   │   └── test15_interaction_viewer.py
│   └── test_perception/
│       └── test_pose_estimator.py
└── utils/
    ├── __init__.py
    └── transform.py
```

## Folder breakdown

### control/
Contains robot control logic, including compliant impedance controllers and grasp checks.

`CS_Impedance_Controller` optionally adds null-space posture regulation for the 7-DOF arm. Pass `Kn`, `Dn` (7×7 gain matrices) and `q_null` (7-vector target posture) to the constructor; omitting them gives the original task-space-only behaviour. If `q_null` is given without `Kn` and `Dn`, it raises a `ValueError`. The posture torque is a joint-space PD law, `tau_null = Kn (q_null - q) - Dn dq`, projected as `tau += N^T tau_null`. The projector is `N = I - J_bar J`, with `J_bar = M^-1 J^T Λ` (the dynamically consistent generalised inverse) and `Λ` the damped task-space inertia already used for the impedance wrench. The projection keeps the posture torque from disturbing the end-effector impedance behaviour.

Pass `decoupled=True` to shape the impedance wrench with a block-diagonal Λ (separate translational and rotational inertia) instead of the full Λ. With the full Λ, a pure force at the end effector also tilts it, because Λ couples translation and rotation. With `decoupled=True` the settled orientation error under a pure force is zero, while translation follows the same law as before. The null-space projector keeps the full Λ either way. The default, `False`, is the original behaviour.

`WorkspaceController` (`workspace_controller.py`) is task-space computed-torque control of the hand pose: `τ = Jᵀ[Λ(a − J̇q̇) − f_ext] + h + Nᵀτ₀`, with `a = ẍ_d + K_D ė + K_P e`. The pose error is `e = [p_d − p; log(R_d Rᵀ)]`, `Λ = (J M⁻¹ Jᵀ)⁻¹`, and `h` holds the Coriolis, gravity and (optionally) passive terms. `J̇q̇` comes from the analytic `jacobian_dot` in `planning/ik.py`. The closed loop is `ë + K_D ė + K_P e = 0`. The optional posture term `τ₀ = Kn (q_null − q) − Dn q̇` is projected through `Nᵀ`, as in the impedance controller. Passing `f_ext` cancels a measured hand force.

`AdmittanceController` (`admittance_controller.py`) wraps a `WorkspaceController`. Its outer model `Md(p̈_c − p̈_d) + Dd(ṗ_c − ṗ_d) + Kd(p_c − p_d) = f_ext` turns the measured force into a compliant reference `p_c`. The inner loop then tracks `p_c`, cancelling the force unless `cancel_force=False`. The model is integrated exactly over each sample, with the acceleration held, so `p_c` moves exactly where the inner loop's feedforward takes the hand. The model state `(p_c, ṗ_c)` is passed in and returned on every call, with no hidden state.

### envs/
Defines simulation and task environments used for robot interaction experiments.

`interaction_scene.py` is the closed-loop harness for the workspace and admittance tests. It turns the Panda's servos into pure torque inputs and runs any controller callback under a zero-order hold (Ts = 10 ms over 1 ms physics). It applies external pushes and a one-sided spring wall to the hand at every physics step, and logs every step.

### perception/
Camera utilities for the pick-and-place pipeline:
- `detector.py`: colour segmentation of the red cube and the green place patch, camera intrinsics, and pixel-to-world conversion (with depth, or by intersecting the pixel's ray with a known plane).
- `camera_stream.py`: live fixed- and wrist-camera windows.
- `pose_estimator.py`: experimental cube pose estimation from detected corners.

### planning/
Contains forward and inverse kinematics, trajectory generation, and Cartesian planning logic.

### scripts/
Houses runnable scripts and test cases for control, trajectory planning, and evaluation.

### utils/
General helper functions, such as transforms and geometric utilities.

### assets/
Static assets, scene descriptions, and supporting reference files for simulation or experiments.

## Setup

Install dependencies:

```bash
pip install -r requirements.txt
```

## Results

Values below are read off the plots in [assets/](assets/) and are approximate, except the null-space final values, which are the exact numbers printed by the script. Experiments were run in MuJoCo on the Franka Emika Panda.

### Cartesian-space (CS) impedance control

**Stiffness sweep** (`test2_stiffness_v4.png`): the measured deflection under a fixed force falls from about 94 mm at Kp = 50 N/m to about 6 mm at Kp = 800 N/m. The naive prediction F/(λ·k) underestimates deflection, especially at low stiffness. The corrected prediction A_yy·F/k, which uses the task-space inertia term, tracks the measurements closely across the whole range.

![Stiffness sweep](assets/test2_stiffness_v4.png)

**Damping sweep** (`test3_damping_sweep.png`, K = 200 N/m): all three damping ratios converge to zero error and reach the 1 mm threshold within about 0.8 s.

| Damping | Peak error | Behaviour |
|---|---|---|
| Underdamped (0.5×) | ~34 mm | Oscillates and overshoots, settles at ~0.3 s |
| Critical (1.0×) | ~22 mm | No overshoot, settles at ~0.45 s |
| Overdamped (2.0×) | ~13 mm | Lowest peak, slowest, settles at ~0.8 s |

![Damping sweep](assets/test3_damping_sweep.png)

**Compliance test** (`test4_compliance.png`): a force is applied from t = 3 s to t = 5 s.
- Position error rises to a steady ~36 mm and orientation error to ~107 mrad. The end effector yields instead of fighting the load.
- Both errors return to below the 1 mm threshold within about 0.5 s of release, so there is no permanent offset.

![Compliance test](assets/test4_compliance.png)

**Manual disturbance** (`test4_manual_disturbance.png`): the end effector was dragged by hand in the viewer. Position error peaked at about 77 mm and orientation error at about 330 mrad. After each drag the arm returned to the setpoint.

**Orientation tracking** (`test5_orientation_tracking.png`): ±30° step commands about x, y and z all behave the same way.
- Orientation error starts at about 524 mrad (30°) and drops below 1 mrad in roughly 0.85–0.95 s.
- Position error shows a transient of about 22–24 mm, peaking at about 0.07 s, and settles within 1 mm in about 0.4–0.6 s.

![Orientation tracking](assets/test5_orientation_tracking.png)

### Null-space posture control

**Elbow push** (`test7_nullspace_drift.py`): a 20 N Y-axis force on link4 from t = 1.0 s to t = 1.5 s while the end effector holds its home pose (Kp = 1000, Kr = 100, ζ = 1). With posture control the gains are Kn = 20, Dn = 2√20 per joint and `q_null` is the home configuration. Drift is measured relative to the joint angles just before the push.

| | Without posture control | With posture control |
|---|---|---|
| Peak end-effector position error | ~0.5 mm | ~0.55 mm |
| Peak orientation error | ~93 mrad | ~47 mrad |
| Peak joint drift | q1 ≈ −1.06 rad, q3 ≈ +0.58 rad, q5 ≈ +0.51 rad | q1 ≈ −0.075 rad, q3 ≈ +0.06 rad |
| Final (t = 4 s) ‖e_p‖ | 0.0002 mm | 0.0001 mm |
| Final (t = 4 s) ‖e_r‖ | 1.12e-4 rad | 5.9e-5 rad |
| Final (t = 4 s) joint drift | q1 = −1.060 rad (stays at the plateau) | max 3.1e-4 rad |

- Without posture control the push shoves the arm into a different elbow configuration. The end effector recovers, but the joints stay where the push left them, up to about 1 rad.
- With posture control the joints settle back to the home posture within about 2 s of release, and the end-effector error is still driven to zero.
- Steady-state task-space accuracy is unchanged. During posture recovery (1.6–3.0 s) the joints return to `q_null` with no measurable end-effector disturbance, consistent with the dynamically consistent projection. Peak end-effector position error is comparable (~0.5 vs ~0.56 mm), and peak orientation error roughly halves.
- The gains are fixed values, not tuned. The posture stiffness trades speed of return against how strongly the posture torque competes with the push.
- The "without" run uses the same script with the controller built without `Kn`, `Dn` and `q_null`. Its plot is `assets/test7_nullspace_drift.png`.

![Null-space drift, without posture control](assets/test7_nullspace_drift.png)

![Null-space drift, with posture control](assets/test7_nullspace_drift_after.png)

### Grasp-hold stability

**Cube slipping out of the grasp** (`test9_grasp_hold.py`): the arm picks the cube with CS impedance control, lifts it 0.20 m and holds it for 30 s. The script logs the cube's height relative to the end effector, which shows creep, and the cube's tilt from vertical, which shows rotation about the grasp axis. Each row changes only the contact settings.

| Variant | noslip | Friction cone | Cube condim / friction | Creep, first 10 s | Tilt: start → 10 s (→ 30 s) | Outcome |
|---|---|---|---|---|---|---|
| baseline | 0 | pyramidal | 3 / 1 0.005 0.0001 | 8.91 mm | 0.75° → 2.67° | fell after 22.4 s |
| noslip4 | 4 | pyramidal | 3 / 1 0.005 0.0001 | 0.17 mm | 0.56° → 1.40° (→ 2.84°) | held, still tilting |
| torsion | 0 | pyramidal | 4 / 1 0.02 0.0001 | 13.20 mm | 0.52° → 1.03° | fell after 14.6 s |
| noslip4 + torsion | 4 | pyramidal | 4 / 1 0.02 0.0001 | 13.20 mm | 0.47° → 0.47° | fell after 14.0 s |
| noslip4 + torsion 0.005 | 4 | pyramidal | 4 / 1 0.005 0.0001 | 13.22 mm | 0.46° → 0.47° | fell after 14.0 s |
| noslip10 (overlaps noslip4) | 10 | pyramidal | 3 / 1 0.005 0.0001 | 0.17 mm | 0.56° → 1.41° (→ 2.84°) | held, still tilting |
| **noslip4 + torsion + elliptic (final)** | 4 | elliptic | 4 / 1 0.02 0.0001 | **0.02 mm** | **0.47° → 0.49° (→ 0.54°)** | **held** |

- The slip has two causes: contact creep and rotation about the grasp axis.
- noslip removes most of the creep but not the slow rotation. Going from 4 to 10 iterations changes nothing: the two runs match to within 0.001 mm and 0.006°, so in the plot noslip10 is dashed over noslip4.
- Torsional friction (`condim="4"`) stops the rotation. With MuJoCo's default pyramidal friction cone it also makes the cube slide faster, even with noslip on, so the cube falls sooner than in the baseline.
- With the elliptic cone, noslip and torsional friction together hold the cube with essentially no creep or tilt.
- The final row is what the scene now uses. The cube's `condim` and `friction` are set in `assets/scene_pick.xml`. `noslip_iterations` and `cone` are set in `envs/pick_scene.py`, because `MjSpec.attach()` drops `<option>` from the attached task XML.
- `run_pick_place.py` (position servo) still completes the task with the new settings; its place error moved from 1.02 mm to 1.53 mm.

![Grasp hold](assets/test9_grasp_hold.png)

### Pick-and-place demo

`run_impedance.py` runs the full task on the Cartesian impedance controller (Kp = 1000 N/m, Kr = 100 N·m/rad, critical damping, null-space Kn = 20). The fixed camera finds the cube and the green patch. The arm moves above the cube, the wrist camera refines the cube's position and yaw, and the arm grasps, lifts 0.20 m, carries, places and retreats. In the default scene the task completes at 17.02 s with a place error of 0.23 mm.

![Pick-and-place phases](docs/media/impedance_pick_place/filmstrip_pick_place_phases.png)

**Cube turned 30°.** The wrist camera estimates the yaw as 30.0°, and the gripper turns to match it during the descent. The cube is placed with a 1.36 mm error and keeps its 30° yaw, because the pipeline doesn't straighten it before placing.

![Cube turned 30°: the wrist camera estimates the yaw and the gripper turns to match](docs/media/impedance_pick_place/impedance_pick_place_yaw30_grasp.gif)

**Tracking.** End-effector position error stays below 0.6 mm through the whole task, peaking at 0.55 mm at the start of the lift with the cube in hand. Closing the gripper causes a small disturbance: the error jumps to about 0.25 mm and holds at about 0.15 mm until the lift. The 30° run tracks almost identically.

![End-effector tracking error](docs/media/impedance_pick_place/plot_ee_tracking_error.png)

**Impedance vs position servo.** At the grasp and place-down poses, the impedance controller sags 0.05 mm and 0.31 mm below the commanded height. The joint position servo (`run_pick_place.py`) sags 4.56 mm and 6.82 mm, measured the same way on the same scene.

![Sag: impedance vs position servo](docs/media/impedance_pick_place/plot_sag_impedance_vs_position_servo.png)

Full videos: [default scene (MP4, 18 s)](docs/media/impedance_pick_place/impedance_pick_place_full.mp4) and [cube turned 30° (MP4, 18 s)](docs/media/impedance_pick_place/impedance_pick_place_yaw30.mp4). [docs/media/impedance_pick_place/](docs/media/impedance_pick_place/README.md) lists every media file, the command to regenerate them (`make_media.py`), and the anomalies the renders revealed.

### Pick-and-place error budget

Over 20 randomized cube start poses (x, y and yaw up to ±45°), the impedance pick-and-place pipeline (`run_impedance.py`) succeeded in all 20 trials. Mean place error was 1.08 mm (max 2.30 mm) and grew with the cube's yaw. [docs/error_budget.md](docs/error_budget.md) breaks the error into five measured terms (patch-detection bias, end-effector tracking, in-hand offset, carry drift, release shift) and covers the self-centering and fingertip-pad findings and the open questions.

### Impedance-controller verification

`test11_impedance_verification.py` checks `CS_Impedance_Controller` against predictions made before each run:
- gravity compensation, and the Jacobian and Λ against MuJoCo's own;
- the steady state under a force, `K e = −Λ⁻¹ w`;
- overshoot under light damping;
- contact with a virtual wall, and circle tracking;
- stability against the controller's update period;
- torque limits.

`test12_decoupled_verification.py` runs the same tests with `decoupled=True`. At the suites' default forces (10–40 N), test11 passes 26/26 checks and test12 passes 30/30. To watch any scenario live, run `test11_viewer.py --scenario S` (add `--decoupled` for the decoupled controller). The clips below use a 50 N force, Kp = 100, and a 10 ms controller period.

**Sideways push.** A 50 N push is held from 1 s to 5 s. The hand moves 114 mm and returns exactly to its target when released.

![50 N sideways push under Cartesian impedance control](docs/media/impedance_verification/scenario_S.gif)

**Orientation: full Λ vs decoupled Λ.** With the full Λ, the same push also tilts the hand by 141 mrad. With `decoupled=True` the hand settles at 0.003 mrad of tilt, reaching 12 mrad only while the force is changing. White axes show the commanded orientation and coloured axes the actual hand.

![Orientation held: full Λ vs decoupled Λ](docs/media/impedance_verification/compare_orientation_S.gif)

**The controller's update period decides stability.** Both sides use the same gains (Dp = 300); the left updates every 10 ms and the right every 1 ms. Stability needs roughly Ts·D < 2. At 10 ms (Ts·D ≈ 3) the arm goes unstable before the push even starts and hits its torque limits in 93% of updates. At 1 ms (Ts·D ≈ 0.3) it settles smoothly.

![Controller period decides stability](docs/media/impedance_verification/compare_sample_rate_D300.gif)

**Every scenario.**
- **A:** a 50 N downward push with light damping. The hand sags 104 mm with a 42% overshoot.
- **B:** pressed into a 1000 N/m virtual wall. It stops 6.02 mm in, at 6.02 N (6.018 predicted), then tracks a circle at 3.66 mm RMSE (3.68 predicted).
- **S:** the 50 N sideways push above.
- **F:** a 50 N forward pull. The hand moves about 63 mm.
- **D300:** the same gains with 10 ms and 1 ms update periods.

Across the stable scenarios, the most heavily loaded joint reaches 67% of its torque limit.

![Scenarios at their key moments](docs/media/impedance_verification/filmstrip_scenarios.png)

![Hand tilt: full Λ vs decoupled Λ](docs/media/impedance_verification/plot_orientation_full_vs_decoupled.png)

Full videos: [A, downward push (6 s)](docs/media/impedance_verification/scenario_A.mp4), [B, wall and circle (13 s)](docs/media/impedance_verification/scenario_B.mp4), [S, sideways push (9 s)](docs/media/impedance_verification/scenario_S.mp4), [F, forward pull (9 s)](docs/media/impedance_verification/scenario_F.mp4), [D300 at 10 ms (6 s)](docs/media/impedance_verification/scenario_D300-10ms.mp4), [D300 at 1 ms (20 s)](docs/media/impedance_verification/scenario_D300-1ms.mp4). Orientation comparisons for [A](docs/media/impedance_verification/compare_orientation_A.mp4), [S](docs/media/impedance_verification/compare_orientation_S.mp4) and [F](docs/media/impedance_verification/compare_orientation_F.mp4).

[docs/media/impedance_verification/](docs/media/impedance_verification/README.md) lists every media file, the command to regenerate them (`make_media.py`), and the anomalies the renders revealed. One to know: at 50 N, four predictions made once at the home pose miss their 3% tolerance. The arm moves about 110 mm, far enough for Λ to change along the way. The same law evaluated where the arm actually settles still agrees to within 0.04%.

### Workspace and admittance control

Both controllers are verified against predictions made before each run:
- `test13_workspace_verification.py` passes 25/25 checks.
- `test14_admittance_verification.py` passes 29/29 checks.

Each suite starts with exact unit identities, checked against MuJoCo's own Jacobian, `J̇`, mass matrix and `mj_applyFT`. It then runs closed-loop scenarios in `envs/interaction_scene.py`. Where the 10 ms hold matters, the predictions use a sampled-data model of the ideal loop. To watch any scenario live, run `test15_interaction_viewer.py --scenario SB`. The NS scenario also takes `--mode mouse`, so you can push the arm yourself. The clips below use larger forces than the tests, so the motion is visible. Everything scales linearly.

**Circle tracking (workspace control).** The 5 cm circle, two laps. The start-up lag peaks at 2.14 mm (2.16 mm predicted), and tracking settles at 0.043 mm RMSE. Without `ẍ_d` or `J̇q̇` it would be about 0.8 mm.

![Workspace control: circle tracking](docs/media/workspace_admittance/W2.gif)

**Elbow pushed, hand held (null space).** The 7-DOF arm has one redundant degree of freedom, the elbow swinging about the shoulder–wrist line. A 30 N push on the elbow swings it 85 mm, resisted only by the posture term (Kn = 10). The push is not purely in the null space, though. The hand settles 8.2 mm off target, tilted 91 mrad, matching `K_P⁻¹ J M⁻¹ J_eᵀ f` to within 2%.

![Elbow pushed, hand held](docs/media/workspace_admittance/NS.gif)

**Admittance under a push.** A 10 N push down gives exactly the commanded compliance, F/Kd = 100.00 mm. The hand stays on the admittance reference `p_c` and does not tilt. With force cancellation off, the inner loop leaks the force: the hand sinks 5.45 mm further and tilts 15.5 mrad. Both match `K_P⁻¹ Λ⁻¹ [f; 0]` at the settled pose.

![Admittance push](docs/media/workspace_admittance/SA.gif)

**Admittance against a wall.** The desired circle goes 20 mm into a 1000 N/m wall, and the hand slides along its face instead. Peak penetration is 1.893 mm at 1.893 N. The quasi-steady formula that includes the damping term `Dd·u̇` predicts 1.890 mm. The stiffness-only estimate, `Kd·d / (Kd + k_e)`, gives 1.818 mm. The damping also pulls the hand off the wall early, at 1.82 s rather than 1.99 s.

![Admittance against a wall](docs/media/workspace_admittance/SB.gif)

| Check | Prediction | Measured |
|---|---|---|
| W1, 1 cm step: error at 0.1 / 0.3 / 0.5 s (sampled-data) | 72.0 / 18.8 / 3.9 % of e₀ | 71.9 / 18.7 / 3.8 % |
| W2, circle: RMSE over 5–10 s | < 0.1 mm | 0.043 mm |
| SA, 2 N push: settled `p − p_d` | Kd⁻¹ f = −20.000 mm | −20.000 mm (error < 0.01 µm) |
| SA, inner-loop tracking at the sample instants | ≈ 0 (sampled-data model) | 0.026 mm |
| SA, no cancellation: leak `p − p_c` | (−0.184, 0.023, −1.096) mm | identical (0.00%) |
| SB, wall: peak penetration | 1.890 mm ± 5% | 1.893 mm |
| SB, wall: contact interval, lap 1 | 0.51 – 1.80 s | 0.516 – 1.817 s |

None of the runs saturated torque.

The admittance model's discretization showed up in testing. With semi-implicit Euler, `p_c` moved `T_s² p̈_c` per sample, while the inner loop's feedforward only accounts for `½ T_s² p̈_c`. The reference therefore led its own feedforward and left 0.26 mm of tracking error after each push edge. Integrating exactly cut this to 0.026 mm.

![Scenarios at their key moments](docs/media/workspace_admittance/filmstrip_scenarios.png)

Verification plots: [workspace](assets/test13_workspace_verification.png), [admittance push](assets/test14_admittance_verification.png), [admittance wall](assets/test14b_admittance_wall.png). Full videos: [W1, step](docs/media/workspace_admittance/W1.mp4), [W2, circle](docs/media/workspace_admittance/W2.mp4), [NS, elbow push](docs/media/workspace_admittance/NS.mp4), [SA, push](docs/media/workspace_admittance/SA.mp4), [SA-nc, no cancellation](docs/media/workspace_admittance/SA-nc.mp4), [SB, wall](docs/media/workspace_admittance/SB.mp4). [docs/media/workspace_admittance/](docs/media/workspace_admittance/README.md) lists every media file and the command to regenerate them (`make_media.py`).

### Joint-space (JS) impedance control

**Disturbance rejection** (`test6_js_per_joint.png`): a 60 N disturbance applied for about 0.2 s gives a peak joint error of about 0.056 rad and an end-effector Y deflection of about 29 mm. Both return to zero within about 0.5 s.

![JS impedance](assets/test6_js_per_joint.png)

**CS vs JS comparison** (`test6_cs_vs_js.png`): a 30 N Y-axis force is applied from t = 3 s to t = 5 s.
- CS impedance gives a bounded, predictable deflection of about 36 mm. The end effector returns fully to the setpoint after release.
- The JS curve in this plot (end-effector Y swinging from roughly +470 mm to −630 mm, about 165 mm from the setpoint and about 6.5 rad joint error at the end) is **under review**. The script that produced it is not in this repository. A headless rerun of the JS controller with K = 500, ζ = 1 and the same 30 N load gave a peak joint error of about 0.02 rad and full recovery, which also agrees with the 60 N disturbance test above. The JS result in this plot is therefore not reproducible from the committed code and should not be read as a general property of joint-space impedance control.
- Until the comparison is rerun with a committed script, no conclusion is drawn here about which controller is better for compliant interaction.

![CS vs JS](assets/test6_cs_vs_js.png)

**Gain tuning under a 120 N load** (`controller_tuning.png`): force applied from t = 1 s to t = 3 s, with a 5 mm settling threshold.

| Config | Behaviour |
|---|---|
| A: k = 200, ζ = 1.0 | Largest deflection, peaking at about 370 mm |
| B: k = 800, ζ = 1.0 | Peaks of about 230 mm, then about 40 mm |
| C: k = 800, ζ = 2.0 | Smoothest, holding at about 145 mm then dropping to about 40 mm |
| D: k = 800, ζ = 0.5 | Spiky, with peaks of about 300 mm |

All four return to the low-millimetre range after the force is removed. A small noise floor of a few mm remains in each case.

![Controller tuning](assets/controller_tuning.png)

### Perception

Perception uses two simulated cameras, both 640×480. Intrinsics come from each camera's vertical field of view.
- **`fixed_cam`:** looks at the table from the side.
- **`wrist_cam`:** mounted on the hand.

**Fixed camera, at startup.** One frame is rendered with the arm at its home pose.
- **Cube:** red is segmented in HSV (two hue bands, because red wraps around 0°), cleaned up with morphological open/close, and the largest contour's centroid is taken. Depth at that pixel is back-projected to world coordinates, and half the cube size is subtracted to get the centre. This estimate is coarse: at the default pose it is (0.4495, −0.1692) against a true (0.45, −0.15), about 19 mm off in y. It is used only to place the arm above the cube.
- **Green patch:** green is segmented in HSV. Contours outside 300–700 px² are rejected, and the centroid is kept at sub-pixel precision. The patch is flat, so its pixel ray is intersected with the patch plane (z = 0.4015 m) instead of reading depth. The error is 1.56 mm in x–y at the default scene. Because the patch never moves, this is a constant bias, (−1.56, −0.01) mm in every trial.

**Wrist camera, at pre-grasp.** The arm holds 0.25 m above the coarse estimate, and the wrist camera re-detects the cube.
- **Position:** the same red segmentation plus depth back-projection, giving 1.55 mm error at the default pose. Over the 20 randomized trials the error was mean 1.22 mm, max 1.75 mm.
- **Yaw:** taken from the minimum-area rectangle around the cube's mask and wrapped to ±45°, since a cube looks the same every 90°. Error was mean 0.12°, max 1.38°. The grasp orientation is built from this yaw.

**Pose estimator (experimental, not used by the pipeline).** `test_pose_estimator.py` estimates the cube pose from detected corners. In the default scene it reports 5 correspondences, 2.15 px reprojection error, 30.48 mm translation error and 14.04° rotation error.

How these perception errors feed into the final placement error is broken down in [docs/error_budget.md](docs/error_budget.md).

![Cube detection](assets/detection_debug.png)

What the pipeline sees in the default scene: the fixed-camera startup frame with the cube and patch centroids, and the wrist-camera frame at the detection step with the minimum-area rectangle used for yaw.

![Fixed and wrist camera detections](docs/media/impedance_pick_place/perception_fixed_and_wrist_cam.png)

## Notes

- Initial validation was performed on a Franka Emika Panda 7-DOF robotic arm.
- The repository is actively evolving, especially around perception and vision stack integration.
- **Start pose:** both run scripts start the arm at `Q_HOME` (defined once in `envs/pick_scene.py`). Don't start from MuJoCo's default `qpos0` (all joints at 0). There the Panda stands straight up and fully extended, which is a singular configuration, and joint 4 sits just outside its limit. The joint-space pipeline (`run_pick_place.py`) handles that fine, but the Cartesian impedance pipeline (`run_impedance.py`) can't push the end-effector along the locked arm. In testing, it lagged the first trajectory by about 100 mm for the first second before catching up (normal tracking error is under 1 mm). If you change the start pose, also build the controller's initial hold target from the pose the arm is actually in (`fk(q_start)`). Otherwise the first-step error turns into a large torque spike and the arm shakes violently.
- Contributions are welcome.

