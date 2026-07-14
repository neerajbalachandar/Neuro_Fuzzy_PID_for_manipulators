# manipulator_dynamics_3R.py

import numpy as np

class TwoDOFManipulator:
    def __init__(self):
        # link lengths & masses (example values)
        self.l1 = 1.0
        self.l2 = 1.0
        self.m1 = 1.0
        self.m2 = 1.0
        self.g = 9.81

    def M(self, q):
        m11 = self.m1*self.l1**2 + self.m2*(self.l1**2 + self.l2**2 + 
              2*self.l1*self.l2*np.cos(q[1]))
        m12 = self.m2*(self.l2**2 + self.l1*self.l2*np.cos(q[1]))
        m22 = self.m2*self.l2**2
        return np.array([[m11, m12],
                         [m12, m22]])

    def C(self, q, qdot):
        c12 = -self.m2*self.l1*self.l2*np.sin(q[1])*qdot[1]
        c21 = self.m2*self.l1*self.l2*np.sin(q[1])*qdot[0]
        return np.array([[c12, -c12],
                         [c21, 0]])

    def G(self, q):
        g1 = (self.m1*self.l1 + self.m2*self.l1)*self.g*np.cos(q[0]) + self.m2*self.l2*self.g*np.cos(q[0]+q[1])
        g2 = self.m2*self.l2*self.g*np.cos(q[0]+q[1])
        return np.array([g1, g2])

    def forward_dynamics(self, q, qdot, tau):
        Mmat = self.M(q)
        Cmat = self.C(q, qdot)
        Gvec = self.G(q)
        qddot = np.linalg.inv(Mmat).dot(tau - Cmat.dot(qdot) - Gvec)
        return qddot
