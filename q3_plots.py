import numpy as np
import control as ctrl
import matplotlib.pyplot as plt

# System parameters
wn = 2 * np.pi * 36
zeta = 0.03

# Transfer function
num = [wn**2]
den = [1, 2*zeta*wn, wn**2]
G = ctrl.TransferFunction(num, den)

# Feedback controller gain
K = -0.998
Gc = ctrl.TransferFunction([K], [1])

# Closed loop transfer function
sys_cl = ctrl.feedback(Gc * G, 1)

# Bode Plot
plt.figure()
ctrl.bode(sys_cl, dB=True)
plt.suptitle("Bode Plot of Closed Loop System", y=1.05)
plt.savefig("bode_plot.png", dpi=300)
plt.show()
