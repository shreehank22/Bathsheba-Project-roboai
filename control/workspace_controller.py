import numpy as np
import mujoco
from scipy.linalg import block_diag
from planning.fk import fk
from planning.ik  import geometric_jacobian, jacobian_dot, log_SO3


class WorkspaceController:

    def __init__(self,Kp,Kr, Dp, Dr, Kn=None,Dn = None, q_null=None, compensation_passive=False):

        self.Kp = Kp
        self.Kr = Kr
        self.Dp = Dp
        self.Dr = Dr

        # storing Kp and Kd as diagonal matrices for later use
        self.K_P = block_diag(Kp, Kr)
        self.K_D = block_diag(Dp, Dr)

        self.Kn = Kn
        self.Dn = Dn
        self.compensation_passive = compensation_passive

        if q_null is not None:
            if Kn is None or Dn is None:
                raise ValueError("If q_null is provided, Kn and Dn must also be provided.")
            
            q_null = np.asarray(q_null,dtype=float)

            if q_null.shape != (7,):
                raise ValueError("q_null must be a 7-dimensional vector.")
            
        self.q_null = q_null

    def compute_torque(self,q,dq,p_des,R_des,v_des,a_des,model,data,f_ext=None):

        if v_des is None:
            v_des = np.zeros(6)
        if a_des is None:
            a_des = np.zeros(6)

        n = len(q)

        # joint inertia 
        M_full = np.zeros((model.nv, model.nv))
        mujoco.mj_fullM(model, data, M_full)

        M_full = M_full[:n,:n]

        # forward kinematics and Jacobian 

        T = fk(q)
        p_curr = T[:3,3]
        R_curr = T[:3,:3]

        J = geometric_jacobian(q)
        Jdot_dq = jacobian_dot(q,dq)@dq

        # task-space inertia

        MinvJt = np.linalg.solve(M_full,J.T)
        Lambda = np.linalg.inv(J @ MinvJt)

        # error shaping 

        e_p = p_des - p_curr
        e_r = log_SO3(R_des@R_curr.T)

        e = np.concatenate((e_p,e_r))
        e_dot = v_des - J@dq

        # desired task-space acceleration
        a = a_des + self.K_D@e_dot + self.K_P@e

        # task force
        F = Lambda@(a - Jdot_dq)

        if f_ext is not None:
            F -= np.concatenate([f_ext,np.zeros(3)])

        # bias forces and torque computation
        h = data.qfrc_bias[:n].copy()

        if self.compensation_passive:
            h -= data.qfrc_passive[:n]

        tau = J.T@F + h

        # null-space control
        if self.q_null is not None:
            J_bar = np.linalg.solve(M_full,J.T)@Lambda
            N = np.eye(n) - J_bar@J
            tau_null = self.Kn@(self.q_null - q) - self.Dn@dq
            tau += N.T@tau_null

        return tau, e_p, e_r
    















  