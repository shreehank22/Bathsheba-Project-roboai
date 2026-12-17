"""Build report/figures/ from the documentation media, without title banners.

Most images keep their banner (title, subtitle, footer) in a strip above or below the content,
so those are cropped. The scene image has its banner drawn over the render, so it is
re-rendered from a fresh run of scripts/run_impedance.py with the banner switched off.

Run from anywhere:  python report/make_figures.py
"""
import importlib.util
import os
import shutil
import sys

from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
FIG = os.path.join(ROOT, 'report', 'figures')
MEDIA = os.path.join(ROOT, 'docs', 'media')

# source, output, crop box (left, top, right, bottom); None = full width / height
CROPS = [
    ('impedance_pick_place/filmstrip_pick_place_phases.png', 'pick_place_phases.png', (0, 100, None, None)),
    ('impedance_pick_place/perception_fixed_and_wrist_cam.png', 'perception.png', (0, 98, None, None)),
    ('workspace_admittance/filmstrip_scenarios.png', 'ws_adm_filmstrip.png', (0, 90, None, 924)),
    ('impedance_verification/plot_orientation_full_vs_decoupled.png', 'decoupled_tilt.png', (0, 60, None, 625)),
    ('impedance_verification/plot_D300_sample_rate.png', 'sample_rate.png', (0, 60, None, 645)),
    ('../../assets/test14b_admittance_wall.png', 'admittance_wall.png', (0, 62, None, None)),
]

# copied unchanged: plots whose only titles are ordinary axis titles
COPIES = [
    ('../../assets/test2_stiffness_v4.png', 'stiffness_sweep.png'),
    ('../../assets/test3_damping_sweep.png', 'damping_sweep.png'),
    ('../../assets/test10_error_budget.png', 'error_budget.png'),
]


def crop_all():
    for src, dst, (l, t, r, b) in CROPS:
        im = Image.open(os.path.join(MEDIA, src))
        box = (l, t, im.width if r is None else r, im.height if b is None else b)
        im.crop(box).save(os.path.join(FIG, dst), optimize=True)
        print(f'cropped {dst}: {im.size} -> {box}')
    for src, dst in COPIES:
        shutil.copy(os.path.join(MEDIA, src), os.path.join(FIG, dst))
        print(f'copied  {dst}')


def render_scene():
    path = os.path.join(MEDIA, 'impedance_pick_place', 'make_media.py')
    spec = importlib.util.spec_from_file_location('pp_media', path)
    mm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mm)
    mm.label = lambda img, *a, **k: img          # no banner, no corner tag
    sys.path.insert(0, ROOT)
    os.chdir(ROOT)
    os.environ.setdefault('MUJOCO_GL', 'egl')
    print('running run_impedance.py for the scene render ...', flush=True)
    log = mm.run_pipeline(ROOT, 'scripts/run_impedance.py')
    mm.make_hero(log, os.path.join(FIG, 'scene.png'), '', '')
    print('rendered scene.png')


if __name__ == '__main__':
    os.makedirs(FIG, exist_ok=True)
    crop_all()
    render_scene()
