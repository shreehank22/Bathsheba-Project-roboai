import numpy as np
from control.workspace_controller import WorkspaceController

class AdmittanceController:

    def __init__(self,Md,Dd,Kd,Ts,inner_controller: WorkspaceController):

        self.Md = Md
        self.Dd = Dd
        self.Kd = Kd
        self.Ts = Ts

        self.inner_controller = inner_controller

        if Ts <= 0:
            raise ValueError("Sampling time Ts must be positive.")

        self.Md_inv = np.linalg.inv(Md)

    def initial_state(self,p0):
        pc = np.array(p0, dtype=float)
        vc = np.zeros(3)

        return pc, vc

    def step(self,state,p_d,v_d,a_d,f_ext):

        if f_ext is None:
            f_ext = np.zeros(3)

        # deviation of the compliant reference from the desired trajectory
        pc, vc = state
        x = pc - p_d
        dx = vc - v_d

        pddot_ck = a_d + self.Md_inv@(f_ext-self.Dd@(dx) - self.Kd@(x))

        vc_next = vc + pddot_ck*self.Ts
        pc_next = pc + vc*self.Ts + 0.5*pddot_ck*self.Ts**2


        return (pc_next, vc_next), pc, vc, pddot_ck


    def compute_torque(self,q,dq,state,p_d,R_d,v_d,a_d,model,data,f_ext=None,cancel_force=True):

        state_next,pc,vc,pddot_ck = self.step(state,p_d,v_d[:3],a_d[:3],f_ext)

        xdot_c = np.concatenate([vc,np.zeros(3)])
        xddot_c = np.concatenate([pddot_ck,np.zeros(3)])


        if cancel_force:
            f_inner = f_ext
        else:
            f_inner = None

        tau, e_p, e_r = self.inner_controller.compute_torque(q,dq,pc,R_d,xdot_c,xddot_c,model,data,f_ext=f_inner)


        return tau, state_next, pc, e_p, e_r

        