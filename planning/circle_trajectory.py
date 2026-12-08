import numpy as np

class CircleTrajectory:
    def __init__(self,center,radius, period, Rotation_direction, Total_time, R_d):
        self.center = center
        self.radius = radius
        self.period = period
        self.Rotation_direction = Rotation_direction
        self.Total_time = Total_time
        self.R_d = R_d
        self.omega = 2*np.pi/self.period
        if self.Rotation_direction == "clockwise":
            self.omega = -self.omega

    def evaluate(self,t):
        
        t = np.clip(t,0,self.Total_time)

        p_d = self.center + self.radius*np.array([np.cos(self.omega*t), np.sin(self.omega*t), 0])

        p_ddot = self.radius*self.omega*np.array([-np.sin(self.omega*t), np.cos(self.omega*t), 0])
        
        p_dddot = -self.radius*self.omega**2*np.array([np.cos(self.omega*t), np.sin(self.omega*t), 0])


        v_d = np.concatenate((p_ddot,np.zeros(3)))
        a_d = np.concatenate((p_dddot,np.zeros(3)))

        R_d = self.R_d

        return p_d, v_d, a_d, R_d

    def is_done(self,t):
        if t >= self.Total_time:
            return True
        else:
            return False
        