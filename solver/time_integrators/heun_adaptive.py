import numpy as np
from solver.time_integrators.base import TimeIntegrator


class HeunAdaptiveIntegrator(TimeIntegrator):
    """
    Adaptive Heun (RK2) integrator using step doubling.

    Method:
        Predictor:
            y_pred = y + h f(y)

        Corrector:
            y_new = y + (h/2)*(f(y) + f(y_pred))

    Order:
        2

    Richardson extrapolation:
        y_rich = (4*y_half2 - y_full) / 3
    """

    integrator_type = "heun_adaptive"

    def __init__(self, problem, tol=1e-4, h0=1e-2, safety=0.9):
        self.problem = problem
        self.tol = tol
        self.h = h0
        self.safety = safety

    # Single Heun step
    def _heun_step(self, x, t, h):
        f = self.problem.f

        f0 = f(x, t)
        x_pred = x + h * f0
        f1 = f(x_pred, t + h)

        return x + 0.5 * h * (f0 + f1)

    # Step doubling
    def _single_step(self, x, t, h):

        # One full step
        x_full = self._heun_step(x, t, h)

        # Two half steps
        x_mid = self._heun_step(x, t, h / 2.0)
        x_half2 = self._heun_step(x_mid, t + h / 2.0, h / 2.0)

        # Error (∞-norm)
        err = np.max(np.abs(x_half2 - x_full))

        # Richardson extrapolation (order = 2)
        x_rich = (4.0 * x_half2 - x_full) / 3.0

        return err, x_rich

    # Solve loop (same as your EF)
    def solve(self):
        f = self.problem.f

        x = self.problem.x0.copy()
        t = self.problem.t0
        tf = self.problem.tf

        h = self.h
        tol = self.tol
        safety = self.safety

        t_hist = [t]
        x_hist = [x.copy()]

        while t < tf:

            h = min(h, tf - t)

            err, x_new = self._single_step(x, t, h)

            if err < tol:
                t = t + h
                x = x_new.copy()

                t_hist.append(t)
                x_hist.append(x.copy())

                # step update (order = 2 → exponent = 1/2)
                if err < 1e-14:
                    h = 2.0 * h
                else:
                    h = safety * h * (tol / err) ** 0.5

            else:
                h *= 0.5

        return np.array(t_hist), np.array(x_hist)