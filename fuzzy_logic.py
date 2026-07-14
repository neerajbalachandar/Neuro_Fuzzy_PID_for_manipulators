# fuzzy_logic.py
import numpy as np

class FuzzyLogicPID:

    def __init__(self):
        # membership centers
        self.e_centers = np.array([-1.0, 0.0, 1.0])
        self.de_centers = np.array([-1.0, 0.0, 1.0])

        # trainable rule weights (Sugeno consequents)
        self.rule_Kp = np.random.randn(3, 3) * 0.05
        self.rule_Ki = np.random.randn(3, 3) * 0.01
        self.rule_Kd = np.random.randn(3, 3) * 0.02

    def gauss(self, x, c, sigma=0.5):
        return np.exp(-((x - c)**2) / (2 * sigma**2))

    def membership(self, x, centers):
        mu = np.array([self.gauss(x, c) for c in centers])
        mu = mu / (np.sum(mu) + 1e-6)
        return mu

    def infer(self, e, de):
        mu_e = self.membership(e, self.e_centers)
        mu_de = self.membership(de, self.de_centers)

        rules = np.outer(mu_e, mu_de)

        dKp = np.sum(rules * self.rule_Kp)
        dKi = np.sum(rules * self.rule_Ki)
        dKd = np.sum(rules * self.rule_Kd)

        return dKp, dKi, dKd
