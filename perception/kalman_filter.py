import numpy as np

class KalmanFilter:

    def __init__(self, sigma_z,sigma_a,sigma_v0,gate=11.34,T_lost=0.3):
        
        self.sigma_z = sigma_z
        self.sigma_a = sigma_a
        self.sigma_v0 = sigma_v0
        self.gate = gate
        self.T_lost = T_lost
        self.last_d2 = None
        self.last_accepted = None

        self.H = np.hstack([np.eye(3), np.zeros((3, 3))])
        self.R = sigma_z**2 * np.eye(3)
        self.x = None
        self.P = None
        self.t_f = None

    @property

    def initialized(self):
        return self.x is not None and self.P is not None

    def _F(self,dt):
        F = np.block([
            [np.eye(3), dt*np.eye(3)],
            [np.zeros((3, 3)), np.eye(3)]
        ])
        return F

    def _Q(self,dt):
        Q = np.block([
            [(dt**3)/3*np.eye(3), (dt**2)/2*np.eye(3)],
            [(dt**2)/2*np.eye(3), dt*np.eye(3)]
        ])
        return self.sigma_a**2 * Q

    def update(self,z,t0):

        if not self.initialized:

            self.x = np.concatenate([z, np.zeros(3)])
            self.P = np.diag([self.sigma_z**2]*3 + [self.sigma_v0**2]*3)
            self.t_f = t0
            self.last_accepted = True
            return

        if t0 <= self.t_f:
            return

        delta = t0 - self.t_f
        x_pred = self._F(delta) @ self.x
        P_pred = self._F(delta) @ self.P @ self._F(delta).T + self._Q(delta)

        # innovation 

        y = z - self.H @ x_pred
        S = self.H @ P_pred @ self.H.T + self.R

        self.last_d2 = y.T @ np.linalg.inv(S) @ y
        if self.gate is not None and self.last_d2 > self.gate:
            self.last_accepted = False
            return
        self.last_accepted = True

        # Kalman gain

        K = P_pred @ self.H.T @ np.linalg.inv(S)

        x_upd = x_pred + K @ y
        P_upd = (np.eye(6) - K @ self.H) @ P_pred

        self.x = x_upd
        self.P = P_upd
        self.t_f = t0

    def predict(self,t):

        if not self.initialized:
            raise ValueError("Kalman filter is not initialized.")

        dt = t - self.t_f

        x_pred = self._F(dt) @ self.x
        P_pred = self._F(dt) @ self.P @ self._F(dt).T + self._Q(dt)

        return x_pred, P_pred

    def is_lost(self,t):
        
        if not self.initialized:
            return True

        dt = t - self.t_f
        return dt > self.T_lost

    def reset(self):
        self.x = None
        self.P = None
        self.t_f = None
        self.last_d2 = None
        self.last_accepted = None