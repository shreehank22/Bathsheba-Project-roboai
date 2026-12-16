"""
Peg-in-movable-hole scene for the VFAL reimplementation (Chen et al., RA-L 2026).

Built from scratch on top of the menagerie Panda: everything task-specific is added here with
MjSpec, so every dimension is a parameter in one place.

    table      box, top at z = TABLE_TOP
    hole_base  block on a slide joint along world y (1D moving base), driven by a position
               actuator 'base_act' (kp sets how stiff the base is, kv gives critical damping).
               A square through-opening with a 45 deg chamfer at the rim and a floor below.
               Sites: hole_top (centre of the opening at the top face), hole_bottom (floor).
               A magenta marker on the top face, on the far side of the hole from the robot,
               is what the camera detects. It does not collide.
    peg        square peg welded to the hand between the fingertips (no joint), with sites
               ft_site (peg root, where the wrist F/T sensor sits) and peg_tip.
    sensors    'ft_force' and 'ft_torque' on ft_site, in the site (= hand) frame.
    peg_cam    fixed RGB-D camera on the far side of the table, looking back at the base.

Control: the 7 arm servos are disabled; the controller writes joint torques into
data.qfrc_applied[:7]. The gripper servo stays on and holds the fingers at the peg width.
"""
import os
import numpy as np
import mujoco

MENAGERIE_PATH = os.environ.get('MUJOCO_MENAGERIE', os.path.expanduser('~/mujoco_menagerie'))
PANDA_SCENE_PATH = os.path.join(MENAGERIE_PATH, 'franka_emika_panda', 'scene.xml')
N_ARM = 7

# table
TABLE_POS = np.array([0.5, 0.0, 0.2])
TABLE_HALF = np.array([0.3, 0.3, 0.2])
TABLE_TOP = TABLE_POS[2] + TABLE_HALF[2]          # 0.40

# peg (in the hand frame: z points out of the hand, between the fingers)
PEG_HALF = 0.010                                  # 20 mm square
PEG_ROOT = 0.080                                  # top of the peg, inside the finger pads
PEG_LEN = 0.080                                   # tip at 0.160, about 49 mm past the pads
PEG_MASS = 0.05
PEG_FRICTION = 0.3                                # must be < tan(45 deg) = 1 or the chamfer jams

# base and hole (in the base frame: origin at the bottom centre of the block)
BASE_X = 0.50                                     # rail position in world x
BASE_GAP = 0.002                                  # air gap above the table
BASE_HALF = 0.060                                 # 120 x 120 mm block
BASE_H = 0.040                                    # block height
FLOOR_T = 0.010                                   # floor thickness -> 30 mm deep hole
CLEARANCE = 0.001                                 # per side
HOLE_HALF = PEG_HALF + CLEARANCE                  # 22 mm opening
CHAMFER = 0.004                                   # 45 deg, mouth 30 mm wide
BASE_MASS = 1.0
BASE_RANGE = 0.15                                 # slide stroke +-0.15 m in y
BASE_KP = 2000.0                                  # stiff (motorised slider); ~200 = compliant
MARKER_X = 0.040                                  # marker centre, far side (+x) of the hole
MARKER_HALF = 0.012

# camera
CAM_POS = np.array([1.05, 0.0, 0.85])
CAM_TARGET = np.array([0.52, 0.0, 0.44])
CAM_FOVY = 60.0

HOLE_TOP_Z = TABLE_TOP + BASE_GAP + BASE_H        # 0.442
HOLE_BOTTOM_Z = TABLE_TOP + BASE_GAP + FLOOR_T    # 0.412

# hand orientation for insertion: hand z down, hand x along world x, so the peg faces line up
# with the hole walls
R_DOWN = np.array([[1.0, 0.0, 0.0],
                   [0.0, -1.0, 0.0],
                   [0.0, 0.0, -1.0]])
PEG_TIP_IN_HAND = np.array([0.0, 0.0, PEG_ROOT + PEG_LEN])


def _quat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, dtype=float).flatten())
    return q


def _box(body, name, pos, half, rgba, quat=None, collide=True, friction=None):
    g = body.add_geom()
    g.name = name
    g.type = mujoco.mjtGeom.mjGEOM_BOX
    g.pos = pos
    g.size = half
    g.rgba = rgba
    if quat is not None:
        g.quat = quat
    if friction is not None:
        g.friction = friction
    if not collide:
        g.contype = 0
        g.conaffinity = 0
    return g


def _add_table(spec):
    table = spec.worldbody.add_body()
    table.name = 'table'
    table.pos = TABLE_POS
    _box(table, 'table_top', [0, 0, 0], TABLE_HALF, [0.8, 0.6, 0.4, 1])
    # visual rail the base slides along
    _box(spec.worldbody, 'rail', [BASE_X, 0, TABLE_TOP + 0.0005],
         [0.03, BASE_RANGE + BASE_HALF, 0.0005], [0.3, 0.3, 0.3, 1], collide=False)


def _add_base(spec):
    base = spec.worldbody.add_body()
    base.name = 'hole_base'
    base.pos = [BASE_X, 0, TABLE_TOP + BASE_GAP]
    base.explicitinertial = True
    base.mass = BASE_MASS
    base.ipos = [0, 0, BASE_H/2]
    base.inertia = [BASE_MASS/12*(4*BASE_HALF**2 + BASE_H**2)]*2 + [BASE_MASS/12*8*BASE_HALF**2]

    j = base.add_joint()
    j.name = 'base_y'
    j.type = mujoco.mjtJoint.mjJNT_SLIDE
    j.axis = [0, 1, 0]
    j.range = [-BASE_RANGE, BASE_RANGE]
    j.limited = mujoco.mjtLimited.mjLIMITED_TRUE

    col = [0.95, 0.65, 0.15, 1]
    fr = [PEG_FRICTION, 0.005, 0.0001]
    a, B, H, c = HOLE_HALF, BASE_HALF, BASE_H, CHAMFER

    _box(base, 'hole_floor', [0, 0, FLOOR_T/2], [B, B, FLOOR_T/2], col, friction=fr)

    # four sides; side k has outward direction d (unit, in x or y) and tangent direction t
    for k, (d, t) in enumerate([((1, 0), (0, 1)), ((-1, 0), (0, 1)),
                                ((0, 1), (1, 0)), ((0, -1), (1, 0))]):
        d3 = np.array([d[0], d[1], 0.0])
        t3 = np.array([t[0], t[1], 0.0])
        # lower wall: inner face at a, from the floor to the start of the chamfer
        lo_c = (a + B)/2*d3 + np.array([0, 0, (FLOOR_T + H - c)/2])
        # x-sides span the full block in y; y-sides only fill between them, so no two walls share
        # a top face (coplanar overlaps z-fight in renders)
        span_lo = B if d[0] != 0 else a
        span_up = B if d[0] != 0 else a + c
        lo_h = (B - a)/2*np.abs(d3) + span_lo*np.abs(t3) + np.array([0, 0, (H - c - FLOOR_T)/2])
        _box(base, f'wall_lo{k}', lo_c, lo_h, col, friction=fr)
        # upper wall: inner face set back by the chamfer width
        up_c = (a + c + B)/2*d3 + np.array([0, 0, H - c/2])
        up_h = (B - a - c)/2*np.abs(d3) + span_up*np.abs(t3) + np.array([0, 0, c/2])
        _box(base, f'wall_up{k}', up_c, up_h, col, friction=fr)
        # chamfer: thin box whose inner face is the 45 deg plane through (a, H-c) and (a+c, H)
        s = (d3 + np.array([0, 0, 1]))/np.sqrt(2)          # up the slope
        n = (-d3 + np.array([0, 0, 1]))/np.sqrt(2)         # face normal, into the hole and up
        th = 0.003
        mid = (a + c/2)*d3 + np.array([0, 0, H - c/2])
        R = np.column_stack([s, np.cross(n, s), n])
        _box(base, f'chamfer{k}', mid - th*n, [c/np.sqrt(2), a + c, th], col, quat=_quat(R), friction=fr)

    _box(base, 'marker', [MARKER_X, 0, H + 0.0005], [MARKER_HALF, MARKER_HALF, 0.0005],
         [1, 0, 1, 1], collide=False)

    for name, z in (('hole_top', H), ('hole_bottom', FLOOR_T)):
        site = base.add_site()
        site.name = name
        site.pos = [0, 0, z]
        site.size = [0.002, 0, 0]
        site.rgba = [0, 1, 0, 0]
    site = base.add_site()
    site.name = 'marker_site'
    site.pos = [MARKER_X, 0, H + 0.001]
    site.size = [0.002, 0, 0]
    site.rgba = [0, 0, 0, 0]

    act = spec.add_actuator()
    act.name = 'base_act'
    act.target = 'base_y'
    act.trntype = mujoco.mjtTrn.mjTRN_JOINT
    act.set_to_position(kp=BASE_KP, kv=2*np.sqrt(BASE_KP*BASE_MASS))
    act.ctrlrange = [-BASE_RANGE, BASE_RANGE]
    act.ctrllimited = mujoco.mjtLimited.mjLIMITED_TRUE

    spec.add_exclude(bodyname1='hole_base', bodyname2='table')


def _add_peg(spec):
    hand = spec.body('hand')
    peg = hand.add_body()
    peg.name = 'peg'
    g = _box(peg, 'peg_geom', [0, 0, PEG_ROOT + PEG_LEN/2], [PEG_HALF, PEG_HALF, PEG_LEN/2],
             [0.2, 0.4, 0.9, 1])
    g.mass = PEG_MASS
    g.friction = [PEG_FRICTION, 0.005, 0.0001]   # contact uses the max of the two geoms' values
    for name, z in (('ft_site', PEG_ROOT), ('peg_tip', PEG_ROOT + PEG_LEN)):
        site = peg.add_site()
        site.name = name
        site.pos = [0, 0, z]
        site.size = [0.003, 0, 0]
        site.rgba = [1, 1, 0, 0]
    for finger in ('left_finger', 'right_finger'):
        spec.add_exclude(bodyname1='peg', bodyname2=finger)

    for kind, name in ((mujoco.mjtSensor.mjSENS_FORCE, 'ft_force'),
                       (mujoco.mjtSensor.mjSENS_TORQUE, 'ft_torque')):
        sen = spec.add_sensor()
        sen.name = name
        sen.type = kind
        sen.objtype = mujoco.mjtObj.mjOBJ_SITE
        sen.objname = 'ft_site'


def _add_camera(spec):
    f = CAM_TARGET - CAM_POS
    f /= np.linalg.norm(f)
    x = np.cross(f, [0, 0, 1])
    x /= np.linalg.norm(x)
    z = -f
    y = np.cross(z, x)
    cam = spec.worldbody.add_camera()
    cam.name = 'peg_cam'
    cam.pos = CAM_POS
    cam.quat = _quat(np.column_stack([x, y, z]))
    cam.fovy = CAM_FOVY


def load_vfal_scene(sim_dt=0.001):
    spec = mujoco.MjSpec.from_file(PANDA_SCENE_PATH)
    spec.option.timestep = sim_dt
    spec.visual.global_.offwidth = 1920       # offscreen framebuffer for documentation renders
    spec.visual.global_.offheight = 1080
    _add_table(spec)
    _add_base(spec)
    _add_peg(spec)
    _add_camera(spec)
    return spec.compile()


def gripper_ctrl_for_peg():
    """Gripper command that holds each finger pad against the peg face (no contact: excluded)."""
    # menagerie actuator8: equilibrium finger opening q = ctrl * 0.04 / 255
    return (PEG_HALF + 0.0)*255/0.04


def make_vfal_sim(q0, sim_dt=0.001, base_y0=0.0):
    """Scene with the arm in torque mode, at rest at q0, base at base_y0."""
    model = load_vfal_scene(sim_dt)
    for i in range(N_ARM):
        model.actuator_gainprm[i, 0] = 0.0
        model.actuator_biasprm[i, 1] = 0.0
        model.actuator_biasprm[i, 2] = 0.0
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    data.qpos[:N_ARM] = q0
    finger_q = gripper_ctrl_for_peg()*0.04/255
    data.qpos[N_ARM:N_ARM + 2] = finger_q
    data.ctrl[N_ARM] = gripper_ctrl_for_peg()
    jb = model.joint('base_y')
    data.qpos[jb.qposadr[0]] = base_y0
    data.ctrl[model.actuator('base_act').id] = base_y0
    mujoco.mj_forward(model, data)
    return model, data


def hover_q(base_y=0.0, height=0.08, q_init=None):
    """Joint configuration with the peg tip `height` above hole_top (base at base_y), peg down."""
    from planning.ik import dls_ik
    if q_init is None:
        q_init = np.array([0, -np.pi/4, 0, -3*np.pi/4, 0, np.pi/2, np.pi/4])
    tip = np.array([BASE_X, base_y, HOLE_TOP_Z + height])
    r = dls_ik(q_init, hand_target_for_tip(tip), R_DOWN)
    if not r['converged']:
        raise RuntimeError(f"hover IK did not converge: {r['pos_err']:.2e} m")
    return r['q']


def hand_target_for_tip(p_tip, R=R_DOWN):
    """Hand (fk) position that puts the peg tip at p_tip with hand orientation R."""
    return np.asarray(p_tip, dtype=float) - R @ PEG_TIP_IN_HAND


def ft_world(model, data, bias=None):
    """Wrist F/T reading rotated into the world frame, minus an optional (6,) world-frame bias."""
    R = data.site('ft_site').xmat.reshape(3, 3)
    w = np.concatenate([R @ data.sensor('ft_force').data, R @ data.sensor('ft_torque').data])
    return w if bias is None else w - bias
