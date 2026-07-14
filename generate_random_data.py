# generate_random_data.py
import numpy as np
from manipulator_dynamics import TwoDOFManipulator

def generate_random_dataset(N=5000):
    """
    Generate random training samples using 2-DOF manipulator dynamics.
    Returns:
        q_data      : joint positions (N x 2)
        qdot_data   : velocities (N x 2)
        tau_data    : torque inputs (N x 2)
        qddot_data  : joint accelerations (N x 2)
    """
    robot = TwoDOFManipulator()

    q_data = []
    qdot_data = []
    tau_data = []
    qddot_data = []

    for _ in range(N):
        # Random joint angles in [-pi, pi]
        q = np.random.uniform(-np.pi, np.pi, size=2)

        # Random joint velocities in [-2 rad/s, 2 rad/s]
        qdot = np.random.uniform(-2.0, 2.0, size=2)

        # Random torques in [-5 Nm, 5 Nm]
        tau = np.random.uniform(-5.0, 5.0, size=2)

        # Forward dynamics
        qddot = robot.forward_dynamics(q, qdot, tau)

        q_data.append(q)
        qdot_data.append(qdot)
        tau_data.append(tau)
        qddot_data.append(qddot)

    return (np.array(q_data),
            np.array(qdot_data),
            np.array(tau_data),
            np.array(qddot_data))


if __name__ == "__main__":
    q, qdot, tau, qddot = generate_random_dataset(N=10)
    print("q samples:\n", q)
    print("qdot samples:\n", qdot)
    print("tau samples:\n", tau)
    print("qddot samples:\n", qddot)
