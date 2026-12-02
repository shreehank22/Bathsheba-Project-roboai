"""
Verification of CS_Impedance_Controller with decoupled=True: same tests and
scenarios as test11_impedance_verification.py, plus orientation-hold checks.

Why the orientation changes in test11: the controller commands the wrench
Lambda (K e + D e_v) with the full 6x6 Lambda. Lambda^-1 = J M^-1 J^T has
translation-rotation cross terms, so a pure force w = [f; 0] settles at
K e = -Lambda^-1 w, whose rotational part Kr^-1 (Lambda^-1)_rp f is not zero.

The decoupled law uses blockdiag(Lambda_p, Lambda_r) for the task wrench, with
Lambda_p = (Lambda^-1)_pp^-1 and Lambda_r = (Lambda^-1)_rr^-1. At steady state
blockdiag(Lambda_p, Lambda_r) K e = -w, so a pure force gives e_r = 0 and the
same translation as before: p - p_d = Kp^-1 (Lambda^-1)_pp f. The null-space
projector keeps the full Lambda, so posture control still does not disturb the
end effector. Rotation is still possible during a transient (nothing measures
the force), so Kr is raised to 1000 (Dr = 2 sqrt(Kr)) to keep it to a few mrad,
which leaves Ts * max eig(M^-1 B) at ~0.75 for Ts = 0.01 s.

Run:  python scripts/test_control_planning/test12_decoupled_verification.py [--show]
"""
import os
import sys
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test11_impedance_verification as tv   # shared checks, predictions and plots

tv.DECOUPLED = True
tv.KR = 1000.0
tv.OUT_NAME = "test12_decoupled_verification.png"
tv.TITLE = "CS impedance controller, decoupled (block-diagonal Lambda)"

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", action="store_true", help="show the plot window")
    sys.exit(1 if tv.main(ap.parse_args().show) else 0)
