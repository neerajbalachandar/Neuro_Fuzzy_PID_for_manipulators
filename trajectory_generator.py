# trajectory_generator.py
import numpy as np

def parabolic_traj(t, T, q0, qf):
    s = t / T
    q = q0 + (qf - q0) * s**2
    dq = 2 * (qf - q0) * s / T
    ddq = 2 * (qf - q0) / T**2
    return q, dq, ddq

def generate_trajectory(mode, t, T):
    if mode == "parabola":
        # q0 = 0, final values are joint-dependent
        q1, dq1, dd1 = parabolic_traj(t, T, 0, np.pi/2)
        q2, dq2, dd2 = parabolic_traj(t, T, 0, np.pi/3)
    else:
        raise ValueError("Unsupported trajectory mode: " + mode)

    return q1, dq1, dd1, q2, dq2, dd2
