import numpy as np
import control as ctrl
import matplotlib.pyplot as plt

# System parameters
wn = 2 * np.pi * 36   # natural frequency
zeta = 0.03           # damping ratio

# Transfer function (open loop)
num = [wn**2]
den = [1, 2*zeta*wn, wn**2]
G = ctrl.TransferFunction(num, den)

# Root locus
plt.figure()
ctrl.root_locus(G, kvect=np.linspace(-2, 2, 6000))
plt.title("Root Locus of the Open-Loop System")
plt.xlabel("Real Axis")
plt.ylabel("Imaginary Axis")
plt.grid(True)
plt.savefig("root_locus.png", dpi=300)
plt.show()
