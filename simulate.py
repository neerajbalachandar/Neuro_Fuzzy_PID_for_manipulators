# simulate.py
import numpy as np
import matplotlib.pyplot as plt

from manipulator_dynamics import TwoDOFManipulator
from neuro_fuzzy_pid import NeuroFuzzyPID
from trajectory_generator import generate_trajectory

# -------------------------------
# Simulation Parameters
# -------------------------------
dt = 0.0002
T = 8.0
N = int(T / dt)

TRAJ_MODE = "parabola"

robot = TwoDOFManipulator()
controller = NeuroFuzzyPID()

# initial joint state
q = np.array([0.0, 0.0])
qdot = np.array([0.0, 0.0])

hist_q = []
hist_ref = []

# -------------------------------
# Simulation Loop
# -------------------------------
for i in range(N):
    t = i * dt

    # reference trajectory
    qd1, dq1, dd1, qd2, dq2, dd2 = generate_trajectory(TRAJ_MODE, t, T)

    # errors
    e1, ed1 = qd1 - q[0], dq1 - qdot[0]
    e2, ed2 = qd2 - q[1], dq2 - qdot[1]

    # neuro-fuzzy PID torques
    tau1 = controller.compute(e1, ed1, dt, 1)
    tau2 = controller.compute(e2, ed2, dt, 2)

    # gravity compensation
    tau = np.array([tau1, tau2]) + robot.G(q)

    # dynamics integration
    qddot = robot.forward_dynamics(q, qdot, tau)
    qdot += qddot * dt
    q += qdot * dt

    hist_q.append(q.copy())
    hist_ref.append([qd1, qd2])

# Convert history to arrays
hist_q = np.array(hist_q)
hist_ref = np.array(hist_ref)

# -------------------------------
# Plot Results
# -------------------------------
plt.figure(figsize=(8,5))
plt.plot(hist_q[:,0], label="q1")
plt.plot(hist_ref[:,0], '--', label="q1_ref")
plt.plot(hist_q[:,1], label="q2")
plt.plot(hist_ref[:,1], '--', label="q2_ref")

plt.title("Parabolic Trajectory Tracking")
plt.xlabel("Time step")
plt.ylabel("Joint angle (rad)")
plt.grid(True)
plt.legend()
plt.show()
