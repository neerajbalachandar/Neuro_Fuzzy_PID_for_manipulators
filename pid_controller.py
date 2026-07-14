# pid_controller.py
import numpy as np

class PID:
    def __init__(self, Kp, Ki, Kd):
        self.Kp, self.Ki, self.Kd = Kp, Ki, Kd
        self.integral = 0
        self.prev_error = 0

    def update_gains(self, dKp, dKi, dKd):
        self.Kp += dKp
        self.Ki += dKi
        self.Kd += dKd

    def compute(self, error, error_dot, dt):
        self.integral += error * dt
        derivative = (error - self.prev_error) / dt
        self.prev_error = error

        u = (self.Kp * error +
             self.Ki * self.integral +
             self.Kd * derivative)
        return u
