# neural_network.py
import numpy as np

class NFNN:
    def __init__(self, lr=0.0005):
        self.lr = lr

    def train_rules(self, fuzzy, e, de):
        # membership activations
        mu_e = fuzzy.membership(e, fuzzy.e_centers)
        mu_de = fuzzy.membership(de, fuzzy.de_centers)
        rules = np.outer(mu_e, mu_de)

        # loss derivative
        dL = 2 * e    # gradient of e^2 w.r.t e

        # update rule consequents
        fuzzy.rule_Kp -= self.lr * dL * rules
        fuzzy.rule_Ki -= self.lr * 0.1 * dL * rules
        fuzzy.rule_Kd -= self.lr * 0.2 * dL * rules
