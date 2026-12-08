import numpy as np
import mujoco
from planning.fk import fk
from planning.ik  import geometric_jacobian, jacobian_dot, log_SO3


class WorkspaceController:

    def __init__(self,Kp,Kr, Dp, Dr, Kn=None,Dn = None, q_null=None, compensation_passive=False):
        sel